"""Next-to-Score endpoints (Flask Blueprint). Joins live_scores + match_stats + matches."""
import sqlite3
from flask import Blueprint, jsonify, request
from models.next_goal import predict, predict_prematch, agent_predict

bp = Blueprint("next_goal", __name__, url_prefix="/api/next-goal")
DB = "football.db"

def _con():
    c = sqlite3.connect(DB); c.row_factory = sqlite3.Row; return c

LIVE_SQL = """
SELECT m.id AS event_id,
       COALESCE(ls.minute, 45) AS minute,
       COALESCE(ls.home_score, 0) AS home_score,
       COALESCE(ls.away_score, 0) AS away_score,
       COALESCE(ms.shots_home, 0) AS shots_home,
       COALESCE(ms.shots_away, 0) AS shots_away,
       COALESCE(ms.shots_on_target_home, 0) AS shots_on_target_home,
       COALESCE(ms.shots_on_target_away, 0) AS shots_on_target_away,
       COALESCE(ms.red_cards_home, 0) AS red_cards_home,
       COALESCE(ms.red_cards_away, 0) AS red_cards_away,
       COALESCE(ms.possession_home, 50) AS possession_home,
       COALESCE(ms.expected_goals_home, 0) AS expected_goals_home,
       COALESCE(ms.expected_goals_away, 0) AS expected_goals_away
FROM live_scores ls
JOIN matches m ON m.id = ls.match_id
LEFT JOIN match_stats ms ON ms.match_id = m.id
WHERE UPPER(ls.status) = 'LIVE'
"""

@bp.get("")
@bp.get("/")
def all_live():
    con = _con()
    rows = con.execute(LIVE_SQL).fetchall()
    out = []
    for r in rows:
        f = dict(r); p = predict(f)
        out.append({
            "event_id": f["event_id"], "minute": f["minute"],
            "score": f"{f['home_score']}-{f['away_score']}",
            "call": p["call"], "probs": p["probs"],
            "evidence": {
                "shots": f"{f['shots_home']}-{f['shots_away']}",
                "shots_on_target": f"{f['shots_on_target_home']}-{f['shots_on_target_away']}",
                "red_cards": f"{f['red_cards_home']}-{f['red_cards_away']}",
                "xg": f"{round(f['expected_goals_home'],2)}-{round(f['expected_goals_away'],2)}",
                "momentum": p["momentum"],
            },
        })
    return jsonify({"count": len(out), "matches": out})

@bp.get("/upcoming/")
def upcoming():
    con = _con()
    sql = """
    SELECT m.id AS event_id, m.match_date, 
           ht.name AS home_name, at.name AS away_name
    FROM matches m
    JOIN teams ht ON ht.id = m.home_team_id
    JOIN teams at ON at.id = m.away_team_id
    WHERE UPPER(m.status) NOT IN ('FINISHED', 'FT', 'AET', 'PEN', 'ENDED', 'CANCELLED', 'POSTPONED')
      AND datetime(m.match_date) > datetime('now')
      AND datetime(m.match_date) < datetime('now', '+7 days')
    ORDER BY m.match_date ASC
    LIMIT 50
    """
    rows = con.execute(sql).fetchall()
    out = []
    for r in rows:
        f = dict(r)
        hp, ap = 0.40, 0.35
        
        preds = con.execute("SELECT * FROM predictions WHERE match_id=?", (f["event_id"],)).fetchall()
        for p in preds:
            row_vals = [str(v).lower() for v in p if v is not None]
            if 'home_win' in row_vals:
                for v in p:
                    if isinstance(v, float): hp = v; break
            elif 'away_win' in row_vals:
                for v in p:
                    if isinstance(v, float): ap = v; break
                    
        if hp > 1.0: hp /= 100.0
        if ap > 1.0: ap /= 100.0

        p_model = predict_prematch(home_prob=hp, away_prob=ap)
        agent = agent_predict({"home_prob": hp, "away_prob": ap}, p_model["probs"], is_prematch=True)
        
        out.append({
            "event_id": f["event_id"], 
            "date": f["match_date"],
            "fixture": f"{f['home_name']} vs {f['away_name']}",
            "call": p_model["call"], 
            "probs": p_model["probs"],
            "agent_call": agent["agent_call"],
            "agent_reasoning": agent["agent_reasoning"]
        })
    return jsonify({"count": len(out), "matches": out})

@bp.get("/calls/")
def calls():
    limit = int(request.args.get("limit", 200))
    con = _con()
    rows = con.execute("SELECT * FROM next_goal_calls ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    graded = [r for r in rows if r["settled"] in ("hit", "miss")]
    hits = sum(1 for r in graded if r["settled"] == "hit")
    rate = (hits / len(graded)) if graded else None
    return jsonify({"hit_rate": rate, "graded": len(graded), "calls": [dict(r) for r in rows]})

@bp.get("/<int:event_id>/")
def one(event_id):
    con = _con()
    r = con.execute(
        "SELECT * FROM next_goal_calls WHERE event_id=? ORDER BY id DESC LIMIT 1",
        (event_id,)
    ).fetchone()
    if not r:
        return jsonify({"error": "no call for that event yet"}), 404
    return jsonify(dict(r))
