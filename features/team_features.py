"""Team-level feature engineering. Ported semantics from the legacy
FeatureEngineer (rolling 5/10-match form, H2H, rest days, league-average
cold-start fallback) plus new features for the team-level goal-spike markets
(peak/variance of goals, largest margin, H2H max) and standings-based rank
features once a league has standings data.

All rolling windows are computed strictly BEFORE the target match's date, to
avoid look-ahead leakage during training.
"""

import re
import sqlite3
import statistics
from datetime import datetime

from models import odds_math


def _get_team_matches(conn: sqlite3.Connection, team_id: int, before_date: str, limit: int = 10) -> list:
    # UNION ALL of two single-column-indexed lookups instead of an OR across
    # home_team_id/away_team_id - the OR form makes SQLite pick idx_matches_status_date
    # and scan every match before `before_date` rather than seeking this team's
    # rows directly, which gets progressively slower as history accumulates.
    # home_score_ht/away_score_ht ride along on the query that was already being
    # run. 176,353 finished matches carry them and no feature read them, so
    # fh_over_05/fh_over_15/sh_over_05/sh_over_15 were trained AND served on
    # full-time form alone - the same defect as corners being predicted from
    # goals form, left in place for the half-time markets.
    return conn.execute(
        """
        SELECT id, match_date, home_team_id, away_team_id, home_score, away_score,
               home_score_ht, away_score_ht FROM (
            SELECT id, match_date, home_team_id, away_team_id, home_score, away_score,
                   home_score_ht, away_score_ht
            FROM matches WHERE home_team_id=? AND status='FINISHED' AND match_date < ?
            ORDER BY match_date DESC LIMIT ?
        )
        UNION ALL
        SELECT id, match_date, home_team_id, away_team_id, home_score, away_score,
               home_score_ht, away_score_ht FROM (
            SELECT id, match_date, home_team_id, away_team_id, home_score, away_score,
                   home_score_ht, away_score_ht
            FROM matches WHERE away_team_id=? AND status='FINISHED' AND match_date < ?
            ORDER BY match_date DESC LIMIT ?
        )
        ORDER BY match_date DESC LIMIT ?
        """,
        (team_id, before_date, limit, team_id, before_date, limit, limit),
    ).fetchall()


def _team_stat_rates(conn: sqlite3.Connection, team_id: int, recent_matches: list) -> dict:
    """A team's recent corner and card rates, for and against.

    These exist because the corners models had NO corner inputs at all. Every
    market trained on the same goals-only feature set, so a corners model was
    asked to predict corner counts from goals form - a large part of why all
    five sat at roughly coin-flip discrimination, alongside their small training
    sets.

    Takes the matches `_get_team_matches` has ALREADY fetched rather than
    querying for them again. The first version of this filtered with
    `WHERE (home_team_id = ? OR away_team_id = ?)`, which is precisely the form
    the comment on _get_team_matches warns about: SQLite abandons the per-team
    index and scans, and feature building went from 38ms to 508ms per match -
    eight hours for a full retrain. Keying on match_id hits a primary key on
    match_stats and a unique index on corners instead.
    """
    empty = {"corners_for": None, "corners_against": None, "corner_matches": 0,
             "cards_for": None, "fouls_for": None, "card_matches": 0,
             "shots_for": None, "sot_for": None, "sot_ratio": None, "reds_for": None,
             "sot_against": None, "saves": None, "save_rate": None}
    ids = [r["id"] for r in recent_matches]
    if not ids:
        return empty
    marks = ",".join("?" for _ in ids)
    was_home = {r["id"]: r["home_team_id"] == team_id for r in recent_matches}
    # Goals this team conceded per match, taken from rows _get_team_matches has
    # already fetched. Needed to turn shots on target faced into saves, and
    # reusing them avoids the extra per-match query this module has twice been
    # burned by.
    conceded_by_match = {
        r["id"]: (r["away_score"] if r["home_team_id"] == team_id else r["home_score"])
        for r in recent_matches
        if r["home_score"] is not None and r["away_score"] is not None
    }

    corners_for, corners_against = [], []
    for row in conn.execute(
        f"SELECT match_id, home_corners, away_corners FROM corners "
        f"WHERE match_id IN ({marks}) AND is_validated = 1", ids
    ):
        home = was_home.get(row["match_id"], True)
        corners_for.append(row["home_corners"] if home else row["away_corners"])
        corners_against.append(row["away_corners"] if home else row["home_corners"])

    # Shots and red cards come off the SAME row this query already reads.
    # match_stats has carried shots/shots_on_target for 117,234 matches and
    # possession for more, and not one feature touched them - the trainer even
    # selected the columns into every card-market training row and then threw
    # them away. Shots on target are the best available proxy for chance
    # creation, which is upstream of every goals market here.
    cards_for, fouls_for, reds_for, shots_for, sot_for = [], [], [], [], []
    # Goalkeeping, derived rather than fetched. There is no per-match keeper
    # data anywhere here - player_match_stats is empty and only 78 players are
    # even known to be goalkeepers - but a save is simply a shot on target that
    # did not become a goal, and both halves of that are on file for 116,335
    # matches. It measures the keeper and the defence together, which is what a
    # team-level model wants anyway.
    sot_against, saves = [], []
    for row in conn.execute(
        f"SELECT match_id, yellow_cards_home, yellow_cards_away, fouls_home, fouls_away, "
        f"red_cards_home, red_cards_away, shots_home, shots_away, "
        f"shots_on_target_home, shots_on_target_away "
        f"FROM match_stats WHERE match_id IN ({marks})", ids
    ):
        home = was_home.get(row["match_id"], True)
        pick = lambda h, a: row[h] if home else row[a]  # noqa: E731
        yellow, fouls = pick("yellow_cards_home", "yellow_cards_away"), pick("fouls_home", "fouls_away")
        red = pick("red_cards_home", "red_cards_away")
        shots, sot = pick("shots_home", "shots_away"), pick("shots_on_target_home", "shots_on_target_away")
        if yellow is not None:
            cards_for.append(yellow)
        if fouls is not None:
            fouls_for.append(fouls)
        if red is not None:
            reds_for.append(red)
        if shots is not None:
            shots_for.append(shots)
        if sot is not None:
            sot_for.append(sot)
        faced = pick("shots_on_target_away", "shots_on_target_home")
        if faced is not None:
            sot_against.append(faced)
            conceded = conceded_by_match.get(row["match_id"])
            if conceded is not None:
                # Clamped at zero: an own goal or a data disagreement can put
                # goals above shots on target, and a negative save count is not
                # a thing that happened.
                saves.append(max(faced - conceded, 0))

    mean = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731
    return {
        "corners_for": mean(corners_for),
        "corners_against": mean(corners_against),
        "corner_matches": len(corners_for),
        "cards_for": mean(cards_for),
        "fouls_for": mean(fouls_for),
        "card_matches": len(cards_for),
        "shots_for": mean(shots_for),
        "sot_for": mean(sot_for),
        # Accuracy, not volume: two sides can take 14 shots each and be nowhere
        # near the same threat. Guarded against a zero denominator rather than
        # assumed non-zero - a side can genuinely register no shots in a match.
        "sot_ratio": (sum(sot_for) / sum(shots_for)) if shots_for and sum(shots_for) else None,
        "reds_for": mean(reds_for),
        "sot_against": mean(sot_against),
        "saves": mean(saves),
        # The keeper's actual job: of the shots that were on target, how many
        # were kept out. A side facing 3 on target and conceding 1 is defending
        # very differently from one facing 9 and conceding 3, though both
        # concede at the same rate per match.
        "save_rate": (sum(saves) / sum(sot_against)) if sot_against and sum(sot_against) else None,
    }


# Provider dialects for the same two markets, folded onto one vocabulary.
#
# This read `market IN ('1x2','totals')` and therefore saw NOTHING from
# odds_api_io, which writes the provider's own labels: 'ML' with Home/Draw/Away
# where the canonical form is '1x2' with 1/X/2. So Bundesliga 2, the English
# Championship, Brazil Serie B and Coppa Italia all showed as unpriced while
# holding 900+ odds rows each - the prices were ingested, stored, and then
# invisible to the one thing that needed them.
#
# config/odds_market_map.yaml already knew ML and 1x2 were the same market,
# which is why /value-bets found these prices and the model did not: two
# consumers of the same table, one using the map and one hardcoding a
# vocabulary. This is the second consumer catching up.
_MARKET_ALIASES = {
    "1x2": "1x2", "ml": "1x2", "moneyline": "1x2", "match winner": "1x2",
    "totals": "totals", "goals over/under": "totals", "over/under": "totals",
}

_SELECTION_ALIASES = {
    "1x2": {"1": "1", "x": "X", "2": "2",
            "home": "1", "draw": "X", "away": "2"},
}


def _canonical_market(market: str | None, selection: str | None) -> str | None:
    """'market:selection' in one vocabulary, or None if this row is not one of
    the two markets the model reads.

    Totals selections carry their line ("Over 2.5"), so they need no aliasing -
    but a bare "over"/"under"/"hdp" does NOT say which line it belongs to and
    must be dropped rather than guessed at. Those rows exist: odds_api_io ships
    2,107 of them, and treating an unknown line as 2.5 would feed the model a
    price for a market it is not modelling.
    """
    canonical = _MARKET_ALIASES.get((market or "").strip().lower())
    if canonical is None:
        return None
    sel = (selection or "").strip()
    if canonical == "1x2":
        mapped = _SELECTION_ALIASES["1x2"].get(sel.lower())
        return f"1x2:{mapped}" if mapped else None
    # totals: keep only selections that name their line.
    if re.match(r"^(over|under)\s+\d", sel, re.I):
        return f"totals:{sel.title().replace('Over', 'Over').replace('Under', 'Under')}"
    return None


def _market_implied(conn: sqlite3.Connection, match_id: int) -> dict:
    """The bookmakers' own probabilities for this match, house margin removed.

    Every other feature here is derived from past results, so they all restate
    the same information in different ways. A closing price is set by people
    outside this system using information the match history does not contain -
    injuries, team news, money actually staked - which is what makes it worth
    having rather than a seventh form average.

    Two honest caveats:

    - These are CLOSING prices in the training data (football-data.co.uk's Avg*
      columns), taken before kickoff, so this is not leakage. But at prediction
      time we serve current prices, not closing ones, so train and serve differ
      slightly in distribution. The alternative - dropping the strongest public
      predictor in football - is worse.
    - Coverage is 78% of finished matches, so `has_market_odds` matters: without
      it the model would read a missing price as a confident 0.33/0.33/0.33.
    """
    rows = conn.execute(
        "SELECT market, selection, odds_value FROM odds WHERE match_id=?", (match_id,)
    ).fetchall()
    if not rows:
        return {"implied_home": None, "implied_draw": None, "implied_away": None,
                "implied_over_25": None, "has_market_odds": 0}

    by_selection: dict[str, list[float]] = {}
    for row in rows:
        canonical = _canonical_market(row["market"], row["selection"])
        if canonical is None:
            continue
        if row["odds_value"] and row["odds_value"] > 1.0:
            by_selection.setdefault(canonical, []).append(float(row["odds_value"]))

    one_x_two = {k.split(":", 1)[1]: v for k, v in by_selection.items() if k.startswith("1x2:")}
    totals = {k.split(":", 1)[1]: v for k, v in by_selection.items() if k.startswith("totals:")}

    home = odds_math.devigged_probability(one_x_two, "1", ("X", "2"))
    draw = odds_math.devigged_probability(one_x_two, "X", ("1", "2"))
    away = odds_math.devigged_probability(one_x_two, "2", ("1", "X"))
    over = odds_math.devigged_probability(totals, "Over 2.5", ("Under 2.5",))
    return {
        "implied_home": home, "implied_draw": draw, "implied_away": away,
        "implied_over_25": over,
        "has_market_odds": 1 if home is not None else 0,
    }


def _team_perspective(rows: list, team_id: int) -> list[dict]:
    out = []
    for r in rows:
        is_home = r["home_team_id"] == team_id
        scored = r["home_score"] if is_home else r["away_score"]
        conceded = r["away_score"] if is_home else r["home_score"]
        if scored is None or conceded is None:
            continue
        points = 3 if scored > conceded else (1 if scored == conceded else 0)
        # Half-time is carried as None where the source did not supply it, and
        # stays None rather than becoming 0 - a match with no recorded half-time
        # score is not a match that was goalless at the break.
        ht_home, ht_away = r["home_score_ht"], r["away_score_ht"]
        if ht_home is None or ht_away is None:
            ht_scored = ht_conceded = None
        else:
            ht_scored = ht_home if is_home else ht_away
            ht_conceded = ht_away if is_home else ht_home
        out.append({"scored": scored, "conceded": conceded, "points": points, "date": r["match_date"],
                    "ht_scored": ht_scored, "ht_conceded": ht_conceded})
    return out


def _rolling_stats(perspective_rows: list[dict], n: int) -> dict | None:
    subset = perspective_rows[:n]
    if not subset:
        return None
    scored = [r["scored"] for r in subset]
    conceded = [r["conceded"] for r in subset]
    totals = [s + c for s, c in zip(scored, conceded)]
    points = [r["points"] for r in subset]
    count = len(subset)
    # Half-time form, over whichever of the subset actually carries it. A team
    # whose recent matches have no half-time data reports None and the caller
    # substitutes the league environment, exactly as it does for corners.
    ht_rows = [r for r in subset if r["ht_scored"] is not None]
    ht_totals = [r["ht_scored"] + r["ht_conceded"] for r in ht_rows]
    full_of_ht = [r["scored"] + r["conceded"] for r in ht_rows]
    return {
        "goals_scored_avg": sum(scored) / count,
        "goals_scored_max": max(scored),
        "goals_scored_std": statistics.pstdev(scored) if count > 1 else 0.0,
        "goals_conceded_avg": sum(conceded) / count,
        "goals_conceded_max": max(conceded),
        "total_goals_avg": sum(totals) / count,
        "points_per_game": sum(points) / count,
        "goal_difference_avg": (sum(scored) - sum(conceded)) / count,
        "largest_margin": max(abs(s - c) for s, c in zip(scored, conceded)),
        "over_25_streak": sum(1 for t in totals if t >= 3) / count,
        "btts_streak": sum(1 for r in subset if r["scored"] >= 1 and r["conceded"] >= 1) / count,
        # First-half goals in this team's matches, how often the first half was
        # scored in at all, and what share of the match total arrives before the
        # break - a side that plays cagey first halves is a different fh_over_05
        # proposition from one with the same full-time average that starts fast.
        "ht_goals_avg": sum(ht_totals) / len(ht_totals) if ht_totals else None,
        "ht_over_05_streak": (sum(1 for t in ht_totals if t >= 1) / len(ht_totals)) if ht_totals else None,
        "ht_goal_share": (sum(ht_totals) / sum(full_of_ht)) if sum(full_of_ht) else None,
        "sh_goals_avg": ((sum(full_of_ht) - sum(ht_totals)) / len(ht_totals)) if ht_totals else None,
        "ht_matches": len(ht_rows),
    }


def _form_trend(perspective_rows: list[dict]) -> float:
    """Recent-3 points-per-game minus prior-4..10 points-per-game - positive = improving form."""
    recent = perspective_rows[:3]
    prior = perspective_rows[3:10]
    if not recent:
        return 0.0
    recent_ppg = sum(r["points"] for r in recent) / len(recent)
    prior_ppg = sum(r["points"] for r in prior) / len(prior) if prior else recent_ppg
    return recent_ppg - prior_ppg


def _rest_days(perspective_rows: list[dict], match_date: str) -> float:
    if not perspective_rows:
        return 7.0  # neutral default for a team's first known match
    try:
        last = datetime.fromisoformat(perspective_rows[0]["date"].replace("Z", "+00:00"))
        current = datetime.fromisoformat(match_date.replace("Z", "+00:00"))
        return max(0.0, (current - last).total_seconds() / 86400)
    except (ValueError, TypeError):
        return 7.0


_REFEREE_CACHE: dict[tuple, dict] = {}

# Below this many prior matches a referee's average is noise, and a confident
# wrong number is worse than an honest league default.
_MIN_REFEREE_MATCHES = 10


def _referee_tendency(conn: sqlite3.Connection, referee: str | None, before_date: str, env: dict) -> dict:
    """How card-happy this official is, over matches BEFORE this one.

    matches.referee is populated for 63,892 matches and no feature read it, even
    though agents/referee_agent.py had already measured a 3.9x spread in
    cards-per-match across 286 officials. That is a large, directly causal input
    to cards_25/35/45 and red_card, all four of which were being predicted with
    no referee signal whatsoever.

    Strictly date-bounded, like every other window in this module. A career
    average would be cheaper and would cache on the referee alone, but it would
    fold matches from AFTER the target fixture into its own features - textbook
    look-ahead leakage, and it would inflate the held-out AUC of exactly the
    markets this is meant to improve.

    Cached per (referee, month) on the same reasoning as _league_environment_rates:
    a referee's disciplinary tendency does not move measurably inside a month,
    and recomputing per match is the mistake this module has already documented
    twice - it took a full corpus build to nearly 13 hours. Needs
    idx_matches_referee to seek rather than scan 216k rows per miss.
    """
    unknown = {"referee_cards_avg": env["league_avg_cards_per_team"] * 2,
               "referee_reds_avg": 0.15, "referee_matches": 0, "has_referee": 0}
    if not referee:
        return unknown
    cache_key = (referee, before_date[:7])
    if cache_key in _REFEREE_CACHE:
        return _REFEREE_CACHE[cache_key]
    row = conn.execute(
        "SELECT AVG(s.yellow_cards_home + s.yellow_cards_away) AS cards, "
        "       AVG(s.red_cards_home + s.red_cards_away) AS reds, COUNT(*) AS n "
        "FROM matches m JOIN match_stats s ON s.match_id = m.id "
        "WHERE m.referee = ? AND m.match_date < ? AND s.yellow_cards_home IS NOT NULL",
        (referee, before_date),
    ).fetchone()
    if not row or not row["n"] or row["n"] < _MIN_REFEREE_MATCHES:
        _REFEREE_CACHE[cache_key] = unknown
        return unknown
    result = {"referee_cards_avg": row["cards"], "referee_reds_avg": row["reds"] or 0.0,
              "referee_matches": row["n"], "has_referee": 1}
    _REFEREE_CACHE[cache_key] = result
    return result


_ENV_CACHE: dict[tuple, dict] = {}


def _league_environment_rates(conn: sqlite3.Connection, league_id: int | None, before_date: str, limit: int = 300) -> dict:
    """League-wide baseline rates - legitimate signal for lower/youth divisions
    that are structurally higher-scoring, not just a cold-start fallback."""
    # Corner and card baselines measured across the whole corpus on 2026-08-02:
    # ~5.2 corners and ~1.7 yellows per team per match. Used when a league has
    # too little history of its own, and as the substitute for a team that has
    # none - zero would be a lie, since a team with no recorded corners has not
    # been observed taking none.
    defaults = {
        "league_pct_team_5plus": 0.08, "league_pct_team_7plus": 0.01,
        "league_pct_combined_7plus": 0.06, "league_avg_goals_conceded": 1.4,
        "league_avg_corners_per_team": 5.2, "league_avg_cards_per_team": 1.7,
        "league_avg_fouls_per_team": 12.0,
        # ~45% of a match's goals arrive before the break, league-independent
        # enough to be a reasonable default where half-time data is thin.
        "league_avg_ht_goals": 1.2, "league_avg_shots_per_team": 12.5,
        "league_avg_sot_per_team": 4.4,
    }
    if league_id is None:
        return defaults
    # Keyed to the month: a league's scoring/card/corner environment does not
    # move measurably inside one, and recomputing it per match is what makes a
    # full retrain hours rather than minutes.
    cache_key = (league_id, before_date[:7], limit)
    if cache_key in _ENV_CACHE:
        return _ENV_CACHE[cache_key]
    rows = conn.execute(
        "SELECT home_score, away_score, home_score_ht, away_score_ht FROM matches "
        "WHERE league_id=? AND status='FINISHED' "
        "AND match_date < ? AND home_score IS NOT NULL ORDER BY match_date DESC LIMIT ?",
        (league_id, before_date, limit),
    ).fetchall()
    if len(rows) < 20:
        _ENV_CACHE[cache_key] = defaults
        return defaults
    n = len(rows)
    team5, team7, combined7, conceded_sum = 0, 0, 0, 0
    ht_totals = []
    for r in rows:
        h, a = r["home_score"], r["away_score"]
        if max(h, a) >= 5:
            team5 += 1
        if max(h, a) >= 7:
            team7 += 1
        if h + a >= 7:
            combined7 += 1
        conceded_sum += h + a
        # Rides along on the query already being run, same as everything else
        # in this loop.
        if r["home_score_ht"] is not None and r["away_score_ht"] is not None:
            ht_totals.append(r["home_score_ht"] + r["away_score_ht"])
    # Corner and card environments come from their own query: they cover far
    # fewer matches than goals do, so folding them into the loop above would
    # mean either dropping goal rows that lack stats or reporting a rate over a
    # denominator that is mostly missing.
    # LIMIT-bounded like the goals query above. Without it these aggregate a
    # league's ENTIRE corner history on every single match, which took feature
    # building to 214ms and a full-corpus build to nearly 13 hours.
    stat_env = conn.execute(
        """
        SELECT AVG(corners) / 2.0 AS corners_per_team, COUNT(*) AS n FROM (
            SELECT c.home_corners + c.away_corners AS corners
            FROM matches m JOIN corners c ON c.match_id = m.id AND c.is_validated = 1
            WHERE m.league_id = ? AND m.match_date < ?
            ORDER BY m.match_date DESC LIMIT ?
        )
        """,
        (league_id, before_date, limit),
    ).fetchone()
    card_env = conn.execute(
        """
        SELECT AVG(cards) / 2.0 AS cards_per_team, AVG(fouls) / 2.0 AS fouls_per_team,
               AVG(shots) / 2.0 AS shots_per_team, AVG(sot) / 2.0 AS sot_per_team,
               COUNT(*) AS n FROM (
            SELECT s.yellow_cards_home + s.yellow_cards_away AS cards,
                   s.fouls_home + s.fouls_away AS fouls,
                   s.shots_home + s.shots_away AS shots,
                   s.shots_on_target_home + s.shots_on_target_away AS sot
            FROM matches m JOIN match_stats s ON s.match_id = m.id
            WHERE m.league_id = ? AND m.match_date < ? AND s.yellow_cards_home IS NOT NULL
            ORDER BY m.match_date DESC LIMIT ?
        )
        """,
        (league_id, before_date, limit),
    ).fetchone()
    result = {
        "league_pct_team_5plus": team5 / n, "league_pct_team_7plus": team7 / n,
        "league_pct_combined_7plus": combined7 / n, "league_avg_goals_conceded": conceded_sum / n / 2,
        "league_avg_corners_per_team": (
            stat_env["corners_per_team"] if stat_env and stat_env["n"] >= 20
            else defaults["league_avg_corners_per_team"]),
        "league_avg_cards_per_team": (
            card_env["cards_per_team"] if card_env and card_env["n"] >= 20
            else defaults["league_avg_cards_per_team"]),
        "league_avg_fouls_per_team": (
            card_env["fouls_per_team"] if card_env and card_env["n"] >= 20
            else defaults["league_avg_fouls_per_team"]),
        "league_avg_ht_goals": (
            sum(ht_totals) / len(ht_totals) if len(ht_totals) >= 20
            else defaults["league_avg_ht_goals"]),
        "league_avg_shots_per_team": (
            card_env["shots_per_team"] if card_env and card_env["n"] >= 20
            and card_env["shots_per_team"] is not None
            else defaults["league_avg_shots_per_team"]),
        "league_avg_sot_per_team": (
            card_env["sot_per_team"] if card_env and card_env["n"] >= 20
            and card_env["sot_per_team"] is not None
            else defaults["league_avg_sot_per_team"]),
    }
    _ENV_CACHE[cache_key] = result
    return result


def _h2h_features(conn: sqlite3.Connection, home_team_id: int, away_team_id: int, before_date: str) -> dict:
    # Same UNION-over-indexed-lookups fix as _get_team_matches, applied to the
    # two-sided (A-home-B-away) OR (B-home-A-away) fixture pattern.
    rows = conn.execute(
        """
        SELECT match_date, home_team_id, away_team_id, home_score, away_score FROM (
            SELECT match_date, home_team_id, away_team_id, home_score, away_score FROM matches
            WHERE home_team_id=? AND away_team_id=? AND status='FINISHED' AND match_date < ?
            ORDER BY match_date DESC LIMIT 3
        )
        UNION ALL
        SELECT match_date, home_team_id, away_team_id, home_score, away_score FROM (
            SELECT match_date, home_team_id, away_team_id, home_score, away_score FROM matches
            WHERE home_team_id=? AND away_team_id=? AND status='FINISHED' AND match_date < ?
            ORDER BY match_date DESC LIMIT 3
        )
        ORDER BY match_date DESC LIMIT 3
        """,
        (home_team_id, away_team_id, before_date, away_team_id, home_team_id, before_date),
    ).fetchall()
    if not rows:
        return {"h2h_goals_avg": 2.5, "h2h_home_wins": 0, "h2h_max_goals": 3}
    totals = [r["home_score"] + r["away_score"] for r in rows if r["home_score"] is not None]
    if not totals:
        return {"h2h_goals_avg": 2.5, "h2h_home_wins": 0, "h2h_max_goals": 3}
    home_wins = sum(
        1 for r in rows
        if r["home_team_id"] == home_team_id and r["home_score"] is not None and r["home_score"] > r["away_score"]
    )
    return {"h2h_goals_avg": sum(totals) / len(totals), "h2h_home_wins": home_wins, "h2h_max_goals": max(totals)}


def _standings_rank(conn: sqlite3.Connection, league_id: int | None, team_id: int, before_date: str) -> dict:
    if league_id is None:
        return {"rank": None, "table_size": None, "points_per_game_season": None}
    row = conn.execute(
        "SELECT rank, played, points, (SELECT COUNT(*) FROM standings s2 WHERE s2.league_id=s.league_id "
        "AND s2.snapshot_date=s.snapshot_date) AS table_size "
        "FROM standings s WHERE league_id=? AND team_id=? AND snapshot_date <= date(?) "
        "ORDER BY snapshot_date DESC LIMIT 1",
        (league_id, team_id, before_date),
    ).fetchone()
    if not row or not row["played"]:
        return {"rank": None, "table_size": None, "points_per_game_season": None}
    return {
        "rank": row["rank"], "table_size": row["table_size"],
        "points_per_game_season": row["points"] / row["played"] if row["played"] else None,
    }


def finished_match_counts(conn: sqlite3.Connection, team_ids: list[int] | None = None) -> dict[int, int]:
    """Finished-match count per team, in ONE query.

    The per-match version below issues two counts per fixture, which is fine for
    a single page but took 33 seconds across a 200-fixture dashboard. Batching
    fixed that and left a second problem behind: with no `team_ids`, this
    aggregates every one of 225,214 finished matches across all 4,472 teams, and
    measured at 23.9 seconds it became the single slowest thing on the
    dashboard - which the page then used for about 400 teams.

    Pass the teams actually on screen. Counting the whole corpus to answer a
    question about 400 of them is the same shape of waste as the N+1 it
    replaced, just in the opposite direction.
    """
    where = "status='FINISHED' AND home_score IS NOT NULL"
    params: list = []
    if team_ids:
        unique = sorted(set(team_ids))
        marks = ",".join("?" * len(unique))
        home_where = f"{where} AND home_team_id IN ({marks})"
        away_where = f"{where} AND away_team_id IN ({marks})"
        params = unique + unique
    else:
        home_where = away_where = where

    return {
        row["team_id"]: row["c"]
        for row in conn.execute(
            "SELECT team_id, COUNT(*) AS c FROM ("
            f"  SELECT home_team_id AS team_id FROM matches WHERE {home_where}"
            "  UNION ALL"
            f"  SELECT away_team_id FROM matches WHERE {away_where}"
            ") GROUP BY team_id", params
        )
    }


def match_history_depth(conn: sqlite3.Connection, match_id: int) -> dict:
    """How many finished matches sit behind each side's features.

    Every form feature is an average over a team's recent results, so with two
    or three prior matches those averages are noise and the model cannot
    discriminate. Measured across the fixture list, 77% of upcoming matches had
    at least one side under five matches - which is why AUC sat near 0.55
    whatever the algorithm.

    Surfaced so the UI can distinguish a number backed by real history from one
    that is barely better than the league average, instead of rendering both
    with identical confidence.
    """
    match = conn.execute(
        "SELECT home_team_id, away_team_id, match_date FROM matches WHERE id=?", (match_id,)
    ).fetchone()
    if match is None:
        return {"home": 0, "away": 0, "min": 0}

    counts = {}
    for side, team_id in (("home", match["home_team_id"]), ("away", match["away_team_id"])):
        row = conn.execute(
            "SELECT COUNT(*) AS c FROM matches WHERE (home_team_id=? OR away_team_id=?) "
            "AND status='FINISHED' AND home_score IS NOT NULL AND match_date < ?",
            (team_id, team_id, match["match_date"]),
        ).fetchone()
        counts[side] = row["c"] if row else 0
    counts["min"] = min(counts["home"], counts["away"])
    return counts


def build_match_features(conn: sqlite3.Connection, match_id: int) -> dict:
    match = conn.execute(
        "SELECT league_id, home_team_id, away_team_id, match_date, referee "
        "FROM matches WHERE id=?", (match_id,)
    ).fetchone()
    if match is None:
        raise ValueError(f"match {match_id} not found")

    league_id, home_id, away_id, match_date = match["league_id"], match["home_team_id"], match["away_team_id"], match["match_date"]
    env = _league_environment_rates(conn, league_id, match_date)

    features: dict = {}
    for side, team_id in (("home", home_id), ("away", away_id)):
        rows = _get_team_matches(conn, team_id, match_date, limit=10)
        persp = _team_perspective(rows, team_id)
        stats5 = _rolling_stats(persp, 5) or {
            "goals_scored_avg": env["league_pct_combined_7plus"] * 10, "goals_scored_max": 2, "goals_scored_std": 0.0,
            "goals_conceded_avg": env["league_avg_goals_conceded"] / 2, "goals_conceded_max": 2,
            "total_goals_avg": env["league_avg_goals_conceded"], "points_per_game": 1.2,
            "goal_difference_avg": 0.0, "largest_margin": 1, "over_25_streak": 0.5, "btts_streak": 0.5,
            "ht_goals_avg": None, "ht_over_05_streak": None, "ht_goal_share": None,
            "sh_goals_avg": None, "ht_matches": 0,
        }
        stats10 = _rolling_stats(persp, 10) or stats5

        features[f"{side}_goals_scored_avg_5"] = stats5["goals_scored_avg"]
        features[f"{side}_goals_scored_avg_10"] = stats10["goals_scored_avg"]
        features[f"{side}_goals_scored_max_5"] = stats5["goals_scored_max"]
        features[f"{side}_goals_scored_std_5"] = stats5["goals_scored_std"]
        features[f"{side}_goals_conceded_avg_5"] = stats5["goals_conceded_avg"]
        features[f"{side}_goals_conceded_avg_10"] = stats10["goals_conceded_avg"]
        features[f"{side}_goals_conceded_max_5"] = stats5["goals_conceded_max"]
        features[f"{side}_total_goals_avg_5"] = stats5["total_goals_avg"]
        features[f"{side}_total_goals_avg_10"] = stats10["total_goals_avg"]
        features[f"{side}_points_per_game_5"] = stats5["points_per_game"]
        features[f"{side}_points_per_game_10"] = stats10["points_per_game"]
        features[f"{side}_goal_difference_avg_5"] = stats5["goal_difference_avg"]
        features[f"{side}_largest_margin_10"] = stats10["largest_margin"]
        features[f"{side}_over_25_streak_5"] = stats5["over_25_streak"]
        features[f"{side}_btts_streak_5"] = stats5["btts_streak"]
        features[f"{side}_form_trend_points"] = _form_trend(persp)
        features[f"{side}_rest_days"] = _rest_days(persp, match_date)

        # Half-time form, league-average fallback on the same reasoning as
        # corners below: a team whose recent matches carry no half-time score
        # has not been observed playing goalless first halves.
        features[f"{side}_ht_goals_avg"] = (
            stats10["ht_goals_avg"] if stats10["ht_goals_avg"] is not None else env["league_avg_ht_goals"])
        features[f"{side}_ht_over_05_streak"] = (
            stats10["ht_over_05_streak"] if stats10["ht_over_05_streak"] is not None else 0.6)
        features[f"{side}_ht_goal_share"] = (
            stats10["ht_goal_share"] if stats10["ht_goal_share"] is not None else 0.45)
        features[f"{side}_sh_goals_avg"] = (
            stats10["sh_goals_avg"] if stats10["sh_goals_avg"] is not None
            else env["league_avg_goals_conceded"] - env["league_avg_ht_goals"] / 2)
        features[f"{side}_ht_matches"] = stats10["ht_matches"]

        # Rank and season points-per-game are kept in the internal namespace:
        # rank_gap and has_standings below are what reach the model, and the
        # per-side values were being computed on every match and then dropped
        # because they are not in FEATURE_COLUMNS.
        rank_info = _standings_rank(conn, league_id, team_id, match_date)
        features[f"_{side}_table_rank"] = rank_info["rank"]
        features[f"_{side}_table_size"] = rank_info["table_size"]

        # League-average fallbacks rather than zero: a team with no corner
        # history has not been recorded taking zero corners, and feeding 0.0
        # would teach the model that missing data predicts a low-corner match.
        rates = _team_stat_rates(conn, team_id, rows)
        features[f"{side}_corners_for_avg"] = (
            rates["corners_for"] if rates["corners_for"] is not None else env["league_avg_corners_per_team"])
        features[f"{side}_corners_against_avg"] = (
            rates["corners_against"] if rates["corners_against"] is not None else env["league_avg_corners_per_team"])
        features[f"{side}_corner_matches"] = rates["corner_matches"]
        features[f"{side}_cards_for_avg"] = (
            rates["cards_for"] if rates["cards_for"] is not None else env["league_avg_cards_per_team"])
        features[f"{side}_fouls_for_avg"] = (
            rates["fouls_for"] if rates["fouls_for"] is not None else env["league_avg_fouls_per_team"])
        features[f"{side}_card_matches"] = rates["card_matches"]
        features[f"{side}_shots_for_avg"] = (
            rates["shots_for"] if rates["shots_for"] is not None else env["league_avg_shots_per_team"])
        features[f"{side}_sot_for_avg"] = (
            rates["sot_for"] if rates["sot_for"] is not None else env["league_avg_sot_per_team"])
        features[f"{side}_sot_ratio"] = (
            rates["sot_ratio"] if rates["sot_ratio"] is not None
            else env["league_avg_sot_per_team"] / env["league_avg_shots_per_team"])
        features[f"{side}_reds_for_avg"] = (
            rates["reds_for"] if rates["reds_for"] is not None else 0.075)
        # Goalkeeping and defensive resistance.
        features[f"{side}_sot_against_avg"] = (
            rates["sot_against"] if rates["sot_against"] is not None else env["league_avg_sot_per_team"])
        features[f"{side}_saves_avg"] = (
            rates["saves"] if rates["saves"] is not None
            else max(env["league_avg_sot_per_team"] - env["league_avg_goals_conceded"] / 2, 0.0))
        # ~0.70 of shots on target are saved across the corpus, so a side with
        # no record is assumed ordinary rather than assumed leaky.
        features[f"{side}_save_rate"] = (
            rates["save_rate"] if rates["save_rate"] is not None else 0.70)

    # Market-implied probabilities. None where the match has no priced odds;
    # the neutral substitutes below are paired with has_market_odds so the model
    # can tell "the market says it is even" from "we have no market".
    implied = _market_implied(conn, match_id)
    features["implied_home"] = implied["implied_home"] if implied["implied_home"] is not None else 0.40
    features["implied_draw"] = implied["implied_draw"] if implied["implied_draw"] is not None else 0.27
    features["implied_away"] = implied["implied_away"] if implied["implied_away"] is not None else 0.33
    features["implied_over_25"] = implied["implied_over_25"] if implied["implied_over_25"] is not None else 0.52
    features["has_market_odds"] = implied["has_market_odds"]

    h2h = _h2h_features(conn, home_id, away_id, match_date)
    features.update(h2h)
    features["total_goals_avg_combined"] = (features["home_total_goals_avg_5"] + features["away_total_goals_avg_5"]) / 2
    features["form_differential"] = features["home_form_trend_points"] - features["away_form_trend_points"]

    if features["_home_table_rank"] is not None and features["_away_table_rank"] is not None:
        features["rank_gap"] = abs(features["_home_table_rank"] - features["_away_table_rank"])
        features["has_standings"] = 1
    else:
        # Neutral imputation (0, not None) so this is always a valid sklearn
        # input - has_standings tells the model whether rank_gap is real signal
        # or just a filled-in default for a league with no standings yet.
        features["rank_gap"] = 0
        features["has_standings"] = 0

    # The official, where one is appointed. Upcoming fixtures rarely carry a
    # referee (only football-data.co.uk supplies them, and only historically),
    # so has_referee tells the model whether the tendency below is measured or
    # a league default - the same shape as has_market_odds and has_standings.
    features.update(_referee_tendency(conn, match["referee"], match_date, env))

    features.update({f"league_{k}" if not k.startswith("league_") else k: v for k, v in env.items()})

    # Internal-only helper fields (leading underscore) aren't part of the model
    # feature vector - strip them before returning.
    return {k: v for k, v in features.items() if not k.startswith("_")}


FEATURE_COLUMNS = [
    "home_goals_scored_avg_5", "home_goals_scored_avg_10", "home_goals_scored_max_5", "home_goals_scored_std_5",
    "home_goals_conceded_avg_5", "home_goals_conceded_avg_10", "home_goals_conceded_max_5",
    "home_total_goals_avg_5", "home_total_goals_avg_10", "home_points_per_game_5", "home_points_per_game_10",
    "home_goal_difference_avg_5", "home_largest_margin_10", "home_over_25_streak_5", "home_btts_streak_5",
    "home_form_trend_points", "home_rest_days",
    "away_goals_scored_avg_5", "away_goals_scored_avg_10", "away_goals_scored_max_5", "away_goals_scored_std_5",
    "away_goals_conceded_avg_5", "away_goals_conceded_avg_10", "away_goals_conceded_max_5",
    "away_total_goals_avg_5", "away_total_goals_avg_10", "away_points_per_game_5", "away_points_per_game_10",
    "away_goal_difference_avg_5", "away_largest_margin_10", "away_over_25_streak_5", "away_btts_streak_5",
    "away_form_trend_points", "away_rest_days",
    "h2h_goals_avg", "h2h_home_wins", "h2h_max_goals",
    "total_goals_avg_combined", "form_differential", "rank_gap", "has_standings",
    "league_pct_team_5plus", "league_pct_team_7plus", "league_pct_combined_7plus", "league_avg_goals_conceded",
    # Corner and card inputs. Their absence is why the corners models were asked
    # to predict corner counts from goals form alone.
    "home_corners_for_avg", "home_corners_against_avg", "home_corner_matches",
    "away_corners_for_avg", "away_corners_against_avg", "away_corner_matches",
    "home_cards_for_avg", "home_fouls_for_avg", "home_card_matches",
    "away_cards_for_avg", "away_fouls_for_avg", "away_card_matches",
    "league_avg_corners_per_team", "league_avg_cards_per_team", "league_avg_fouls_per_team",
    # Shots and shots on target, from match_stats. 117,234 matches carried these
    # and nothing read them - the trainer even selected the columns into every
    # card-market training row and discarded them. Shot volume and accuracy are
    # the closest thing here to a chance-creation measure, which sits upstream of
    # every goals market.
    "home_shots_for_avg", "home_sot_for_avg", "home_sot_ratio", "home_reds_for_avg",
    "away_shots_for_avg", "away_sot_for_avg", "away_sot_ratio", "away_reds_for_avg",
    "league_avg_shots_per_team", "league_avg_sot_per_team",
    # Goalkeeping, derived: a save is a shot on target that did not become a
    # goal. There is no per-match keeper data here - player_match_stats is empty
    # and only 78 players are even flagged as goalkeepers - but both halves of
    # that subtraction are on file for 116,335 matches. save_rate separates a
    # side that faces little from one that resists well, which conceded-per-game
    # alone cannot.
    "home_sot_against_avg", "home_saves_avg", "home_save_rate",
    "away_sot_against_avg", "away_saves_avg", "away_save_rate",
    # Half-time form. 176,353 matches carry a half-time score, and until now
    # fh_over_05, fh_over_15, sh_over_05 and sh_over_15 were trained AND served
    # on full-time goals form alone - a side that plays cagey first halves was
    # indistinguishable from one with the same full-time average that starts fast.
    "home_ht_goals_avg", "home_ht_over_05_streak", "home_ht_goal_share", "home_sh_goals_avg",
    "home_ht_matches",
    "away_ht_goals_avg", "away_ht_over_05_streak", "away_ht_goal_share", "away_sh_goals_avg",
    "away_ht_matches",
    "league_avg_ht_goals",
    # The match official. A 3.9x spread in cards per match across 286 referees
    # was already measured by agents/referee_agent.py, and no model could see it.
    "referee_cards_avg", "referee_reds_avg", "referee_matches", "has_referee",
    # Market-implied, de-vigged. The only inputs here not derived from results
    # we already model.
    "implied_home", "implied_draw", "implied_away", "implied_over_25", "has_market_odds",
]
