"""Team-level feature engineering. Ported semantics from the legacy
FeatureEngineer (rolling 5/10-match form, H2H, rest days, league-average
cold-start fallback) plus new features for the team-level goal-spike markets
(peak/variance of goals, largest margin, H2H max) and standings-based rank
features once a league has standings data.

All rolling windows are computed strictly BEFORE the target match's date, to
avoid look-ahead leakage during training.
"""

import sqlite3
import statistics
from datetime import datetime

from models import odds_math


def _get_team_matches(conn: sqlite3.Connection, team_id: int, before_date: str, limit: int = 10) -> list:
    # UNION ALL of two single-column-indexed lookups instead of an OR across
    # home_team_id/away_team_id - the OR form makes SQLite pick idx_matches_status_date
    # and scan every match before `before_date` rather than seeking this team's
    # rows directly, which gets progressively slower as history accumulates.
    return conn.execute(
        """
        SELECT id, match_date, home_team_id, away_team_id, home_score, away_score FROM (
            SELECT id, match_date, home_team_id, away_team_id, home_score, away_score
            FROM matches WHERE home_team_id=? AND status='FINISHED' AND match_date < ?
            ORDER BY match_date DESC LIMIT ?
        )
        UNION ALL
        SELECT id, match_date, home_team_id, away_team_id, home_score, away_score FROM (
            SELECT id, match_date, home_team_id, away_team_id, home_score, away_score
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
             "cards_for": None, "fouls_for": None, "card_matches": 0}
    ids = [r["id"] for r in recent_matches]
    if not ids:
        return empty
    marks = ",".join("?" for _ in ids)
    was_home = {r["id"]: r["home_team_id"] == team_id for r in recent_matches}

    corners_for, corners_against = [], []
    for row in conn.execute(
        f"SELECT match_id, home_corners, away_corners FROM corners "
        f"WHERE match_id IN ({marks}) AND is_validated = 1", ids
    ):
        home = was_home.get(row["match_id"], True)
        corners_for.append(row["home_corners"] if home else row["away_corners"])
        corners_against.append(row["away_corners"] if home else row["home_corners"])

    cards_for, fouls_for = [], []
    for row in conn.execute(
        f"SELECT match_id, yellow_cards_home, yellow_cards_away, fouls_home, fouls_away "
        f"FROM match_stats WHERE match_id IN ({marks})", ids
    ):
        home = was_home.get(row["match_id"], True)
        yellow = row["yellow_cards_home"] if home else row["yellow_cards_away"]
        fouls = row["fouls_home"] if home else row["fouls_away"]
        if yellow is not None:
            cards_for.append(yellow)
        if fouls is not None:
            fouls_for.append(fouls)

    return {
        "corners_for": sum(corners_for) / len(corners_for) if corners_for else None,
        "corners_against": sum(corners_against) / len(corners_against) if corners_against else None,
        "corner_matches": len(corners_for),
        "cards_for": sum(cards_for) / len(cards_for) if cards_for else None,
        "fouls_for": sum(fouls_for) / len(fouls_for) if fouls_for else None,
        "card_matches": len(cards_for),
    }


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
        "SELECT market, selection, odds_value FROM odds "
        "WHERE match_id=? AND market IN ('1x2','totals')", (match_id,)
    ).fetchall()
    if not rows:
        return {"implied_home": None, "implied_draw": None, "implied_away": None,
                "implied_over_25": None, "has_market_odds": 0}

    by_selection: dict[str, list[float]] = {}
    for row in rows:
        key = f"{row['market']}:{row['selection']}"
        if row["odds_value"] and row["odds_value"] > 1.0:
            by_selection.setdefault(key, []).append(float(row["odds_value"]))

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
        out.append({"scored": scored, "conceded": conceded, "points": points, "date": r["match_date"]})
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
        "SELECT home_score, away_score FROM matches WHERE league_id=? AND status='FINISHED' "
        "AND match_date < ? AND home_score IS NOT NULL ORDER BY match_date DESC LIMIT ?",
        (league_id, before_date, limit),
    ).fetchall()
    if len(rows) < 20:
        _ENV_CACHE[cache_key] = defaults
        return defaults
    n = len(rows)
    team5, team7, combined7, conceded_sum = 0, 0, 0, 0
    for r in rows:
        h, a = r["home_score"], r["away_score"]
        if max(h, a) >= 5:
            team5 += 1
        if max(h, a) >= 7:
            team7 += 1
        if h + a >= 7:
            combined7 += 1
        conceded_sum += h + a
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
               COUNT(*) AS n FROM (
            SELECT s.yellow_cards_home + s.yellow_cards_away AS cards,
                   s.fouls_home + s.fouls_away AS fouls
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


def finished_match_counts(conn: sqlite3.Connection) -> dict[int, int]:
    """Finished-match count for every team, in ONE query.

    The per-match version below issues two counts per fixture, which is fine for
    a single page but took 33 seconds across a 200-fixture dashboard. This is
    the same batching already used in app/routes/value_bets.py, where the
    per-row version made that page hang for minutes.
    """
    return {
        row["team_id"]: row["c"]
        for row in conn.execute(
            "SELECT team_id, COUNT(*) AS c FROM ("
            "  SELECT home_team_id AS team_id FROM matches"
            "   WHERE status='FINISHED' AND home_score IS NOT NULL"
            "  UNION ALL"
            "  SELECT away_team_id FROM matches"
            "   WHERE status='FINISHED' AND home_score IS NOT NULL"
            ") GROUP BY team_id"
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
        "SELECT league_id, home_team_id, away_team_id, match_date FROM matches WHERE id=?", (match_id,)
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

        rank_info = _standings_rank(conn, league_id, team_id, match_date)
        features[f"{side}_table_rank"] = rank_info["rank"]
        features[f"{side}_points_per_game_season"] = rank_info["points_per_game_season"]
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

    if features["home_table_rank"] is not None and features["away_table_rank"] is not None:
        features["rank_gap"] = abs(features["home_table_rank"] - features["away_table_rank"])
        features["has_standings"] = 1
    else:
        # Neutral imputation (0, not None) so this is always a valid sklearn
        # input - has_standings tells the model whether rank_gap is real signal
        # or just a filled-in default for a league with no standings yet.
        features["rank_gap"] = 0
        features["has_standings"] = 0
    features["home_table_rank"] = features["home_table_rank"] or 0
    features["away_table_rank"] = features["away_table_rank"] or 0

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
    # Market-implied, de-vigged. The only inputs here not derived from results
    # we already model.
    "implied_home", "implied_draw", "implied_away", "implied_over_25", "has_market_odds",
]
