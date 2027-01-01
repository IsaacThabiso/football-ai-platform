"""Next-to-Score model: P(home next), P(away next), P(nobody).

Features come from live_scores + match_stats + matches. No 'momentum'
column exists, so we derive it from SOT-diff and red-card-diff over a
decaying window (simple proxy; refine once goal-event timestamps are stored).
"""
import math

PRIOR = {
    (0, 15):  (0.28, 0.24, 0.48),
    (16, 30): (0.30, 0.26, 0.44),
    (31, 45): (0.30, 0.27, 0.43),
    (46, 60): (0.31, 0.28, 0.41),
    (61, 75): (0.32, 0.30, 0.38),
    (76, 90): (0.33, 0.33, 0.34),
}

def _prior(minute):
    for (lo, hi), p in PRIOR.items():
        if lo <= minute <= hi:
            return p
    return PRIOR[(76, 90)]

def _softmax(xs):
    m = max(xs); e = [math.exp(x - m) for x in xs]; s = sum(e)
    return [x / s for x in e]

def predict(f: dict) -> dict:
    """f keys: minute, home_score, away_score, shots_home, shots_away,
    shots_on_target_home, shots_on_target_away, red_cards_home, red_cards_away,
    possession_home, expected_goals_home, expected_goals_away."""
    minute = int(f.get("minute") or 45)
    ph, pa, pn = _prior(minute)

    sot_h = f.get("shots_on_target_home") or 0
    sot_a = f.get("shots_on_target_away") or 0
    sh_h  = f.get("shots_home") or 0
    sh_a  = f.get("shots_away") or 0
    red_h = f.get("red_cards_home") or 0
    red_a = f.get("red_cards_away") or 0
    xg_h  = f.get("expected_goals_home") or 0.0
    xg_a  = f.get("expected_goals_away") or 0.0
    poss  = f.get("possession_home") or 50

    sot_diff = sot_h - sot_a
    sh_diff  = sh_h - sh_a
    red_diff = red_a - red_h          # + helps home
    xg_diff  = (xg_h or 0) - (xg_a or 0)
    poss_c   = (poss - 50) / 50.0     # -1..+1

    # Momentum proxy: weighted blend, clipped to -1..+1
    mom = 0.35 * max(-3, min(3, sot_diff)) / 3 \
        + 0.20 * max(-5, min(5, sh_diff)) / 5 \
        + 0.15 * poss_c \
        + 0.30 * max(-2, min(2, xg_diff)) / 2
    mom = max(-1.0, min(1.0, mom))

    lh = math.log(ph) + 0.9*mom + 0.18*sot_diff + 0.55*red_diff + 0.15*xg_diff
    la = math.log(pa) - 0.9*mom - 0.18*sot_diff - 0.55*red_diff - 0.15*xg_diff
    ln = math.log(pn) - 0.12*abs(sot_diff) - 0.25*abs(red_diff)

    a, b, c = _softmax([lh, la, ln])
    call = max((("home", a), ("away", b), ("nobody", c)), key=lambda t: t[1])[0]
    return {"call": call,
            "probs": {"home": round(a, 4), "away": round(b, 4), "nobody": round(c, 4)},
            "momentum": round(mom, 3)}


def settle_pending(db_path="football.db"):
    """Grade pending calls by comparing live score to score-at-call.

    Returns {"graded": n, "skipped": n}. Runs inside the scheduler.
    """
    import sqlite3, datetime
    con = sqlite3.connect(db_path, timeout=30.0); con.row_factory = sqlite3.Row
    pending = con.execute(
        "SELECT id, event_id, call, home_score_at_call, away_score_at_call "
        "FROM next_goal_calls "
        "WHERE settled='pending' "
        "AND home_score_at_call IS NOT NULL"
    ).fetchall()
    graded = 0; skipped = 0
    now = datetime.datetime.utcnow().isoformat(timespec="seconds")
    for row in pending:
        live = con.execute(
            "SELECT home_score, away_score, status FROM live_scores WHERE match_id=?",
            (row["event_id"],)
        ).fetchone()
        if not live:
            skipped += 1; continue
        dh = (live["home_score"] or 0) - (row["home_score_at_call"] or 0)
        da = (live["away_score"] or 0) - (row["away_score_at_call"] or 0)
        result = None
        if dh > 0 and da == 0:
            result = "home"
        elif da > 0 and dh == 0:
            result = "away"
        elif dh > 0 and da > 0:
            result = "home" if dh >= da else "away"
        elif (live["status"] or "").upper() in ("FINISHED", "FT", "ENDED", "FINAL"):
            result = "nobody"
        else:
            skipped += 1; continue

        grade = "hit" if row["call"] == result else "miss"
        con.execute(
            "UPDATE next_goal_calls SET settled=?, actual_next=?, settled_at=? WHERE id=?",
            (grade, result, now, row["id"])
        )
        graded += 1
    con.commit()
    return {"graded": graded, "skipped": skipped}


def predict_prematch(home_prob=0.40, away_prob=0.35):
    """Pre-match Next to Score. Uses 1X2 probabilities if available."""
    # Normalize if they come in as percentages
    if home_prob > 1.0: home_prob /= 100.0
    if away_prob > 1.0: away_prob /= 100.0
    
    # For pre-match, a draw implies 'nobody' scores next (or 0-0).
    draw_prob = max(0.0, 1.0 - (home_prob + away_prob))
    
    # Adjust for "nobody" (0-0 at HT/FT) being more likely than a pure draw
    pn = draw_prob * 0.8 + 0.1
    ph = home_prob * 0.9
    pa = away_prob * 0.9
    
    total = ph + pa + pn
    ph, pa, pn = ph/total, pa/total, pn/total
    
    call = max((("home", ph), ("away", pa), ("nobody", pn)), key=lambda t: t[1])[0]
    return {"call": call, "probs": {"home": round(ph, 4), "away": round(pa, 4), "nobody": round(pn, 4)}}

def agent_predict(features: dict, model_probs: dict, is_prematch=False) -> dict:
    """Simulated AI Agent: provides a pick and human-readable reasoning."""
    if is_prematch:
        hp = features.get("home_prob", 0.4)
        ap = features.get("away_prob", 0.35)
        
        # Smarter Agent thresholds: 5% gap and 35% confidence
        if hp >= 0.35 and (hp - ap) >= 0.05:
            return {"agent_call": "home", "agent_reasoning": f"Agent: Home team is heavily favored (H: {hp:.0%} vs A: {ap:.0%}). Expecting early dominance."}
        elif ap >= 0.35 and (ap - hp) >= 0.05:
            return {"agent_call": "away", "agent_reasoning": f"Agent: Away team shows significantly stronger metrics (A: {ap:.0%} vs H: {hp:.0%}). High probability of an away goal."}
        else:
            return {"agent_call": "nobody", "agent_reasoning": f"Agent: Teams are evenly matched (H: {hp:.0%}, A: {ap:.0%}). High likelihood of a tight, low-scoring affair."}

    # Live reasoning based on momentum / xG
    mom = features.get("momentum", 0.0)
    xg_diff = (features.get("expected_goals_home") or 0) - (features.get("expected_goals_away") or 0)
    red_diff = (features.get("red_cards_away") or 0) - (features.get("red_cards_home") or 0)

    if mom > 0.4 or xg_diff > 1.0:
        return {"agent_call": "home", "agent_reasoning": "Agent: Home side is dominating momentum and accumulating dangerous xG. Next goal highly likely for Home."}
    elif mom < -0.4 or xg_diff < -1.0:
        return {"agent_call": "away", "agent_reasoning": "Agent: Away team is surging with superior shot quality and momentum. Expecting an away goal."}
    elif red_diff != 0:
        return {"agent_call": "home" if red_diff > 0 else "away", "agent_reasoning": "Agent: Red card detected. The team with the man advantage will likely capitalize next."}
    else:
        return {"agent_call": model_probs["call"], "agent_reasoning": "Agent: Stats are neutral. Deferring to the base probability model which sees a slight edge."}
