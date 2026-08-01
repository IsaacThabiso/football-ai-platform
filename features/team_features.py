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


def _get_team_matches(conn: sqlite3.Connection, team_id: int, before_date: str, limit: int = 10) -> list:
    # UNION ALL of two single-column-indexed lookups instead of an OR across
    # home_team_id/away_team_id - the OR form makes SQLite pick idx_matches_status_date
    # and scan every match before `before_date` rather than seeking this team's
    # rows directly, which gets progressively slower as history accumulates.
    return conn.execute(
        """
        SELECT match_date, home_team_id, away_team_id, home_score, away_score FROM (
            SELECT match_date, home_team_id, away_team_id, home_score, away_score
            FROM matches WHERE home_team_id=? AND status='FINISHED' AND match_date < ?
            ORDER BY match_date DESC LIMIT ?
        )
        UNION ALL
        SELECT match_date, home_team_id, away_team_id, home_score, away_score FROM (
            SELECT match_date, home_team_id, away_team_id, home_score, away_score
            FROM matches WHERE away_team_id=? AND status='FINISHED' AND match_date < ?
            ORDER BY match_date DESC LIMIT ?
        )
        ORDER BY match_date DESC LIMIT ?
        """,
        (team_id, before_date, limit, team_id, before_date, limit, limit),
    ).fetchall()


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


def _league_environment_rates(conn: sqlite3.Connection, league_id: int | None, before_date: str, limit: int = 300) -> dict:
    """League-wide baseline rates - legitimate signal for lower/youth divisions
    that are structurally higher-scoring, not just a cold-start fallback."""
    defaults = {
        "league_pct_team_5plus": 0.08, "league_pct_team_7plus": 0.01,
        "league_pct_combined_7plus": 0.06, "league_avg_goals_conceded": 1.4,
    }
    if league_id is None:
        return defaults
    rows = conn.execute(
        "SELECT home_score, away_score FROM matches WHERE league_id=? AND status='FINISHED' "
        "AND match_date < ? AND home_score IS NOT NULL ORDER BY match_date DESC LIMIT ?",
        (league_id, before_date, limit),
    ).fetchall()
    if len(rows) < 20:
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
    return {
        "league_pct_team_5plus": team5 / n, "league_pct_team_7plus": team7 / n,
        "league_pct_combined_7plus": combined7 / n, "league_avg_goals_conceded": conceded_sum / n / 2,
    }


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
]
