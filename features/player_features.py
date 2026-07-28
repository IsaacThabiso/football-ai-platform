"""Player-level features for the anytime-goalscorer Poisson model
(models/goalscorer_model.py). Everything here is strictly historical (before
the target match's date) to avoid leakage.
"""

import sqlite3

from features.team_features import _league_environment_rates

MIN_MINUTES_FOR_RATE = 90  # below this, goals_per_90 is too noisy to trust


def player_scoring_rate(conn: sqlite3.Connection, player_id: int, before_date: str, limit: int = 10) -> dict:
    rows = conn.execute(
        "SELECT pms.minutes_played, pms.goals, m.match_date FROM player_match_stats pms "
        "JOIN matches m ON m.id = pms.match_id "
        "WHERE pms.player_id=? AND m.match_date < ? AND pms.minutes_played IS NOT NULL "
        "ORDER BY m.match_date DESC LIMIT ?",
        (player_id, before_date, limit),
    ).fetchall()

    total_minutes = sum(r["minutes_played"] for r in rows)
    total_goals = sum(r["goals"] or 0 for r in rows)
    appearances = len(rows)

    if total_minutes < MIN_MINUTES_FOR_RATE:
        return {
            "goals_per_90": None, "avg_minutes_5": None, "appearance_rate": None,
            "sample_size": appearances, "confidence": "low",
        }

    avg_minutes_5 = sum(r["minutes_played"] for r in rows[:5]) / min(5, len(rows)) if rows else 0.0
    return {
        "goals_per_90": (total_goals / total_minutes) * 90,
        "avg_minutes_5": avg_minutes_5,
        "appearance_rate": appearances / limit,
        "sample_size": appearances,
        "confidence": "high" if appearances >= 5 else "medium",
    }


def opponent_adjustment_factor(conn: sqlite3.Connection, opponent_team_id: int, league_id: int | None,
                                before_date: str, limit: int = 10) -> float:
    """Opponent's goals-conceded rate relative to their league's average, capped
    to [0.5, 1.8] to avoid small-sample blowups against one unusually leaky/tight side."""
    rows = conn.execute(
        "SELECT home_team_id, away_team_id, home_score, away_score FROM matches "
        "WHERE (home_team_id=? OR away_team_id=?) AND status='FINISHED' AND match_date < ? "
        "ORDER BY match_date DESC LIMIT ?",
        (opponent_team_id, opponent_team_id, before_date, limit),
    ).fetchall()

    conceded = []
    for r in rows:
        is_home = r["home_team_id"] == opponent_team_id
        c = r["away_score"] if is_home else r["home_score"]
        if c is not None:
            conceded.append(c)
    if not conceded:
        return 1.0

    opponent_avg_conceded = sum(conceded) / len(conceded)
    league_avg = _league_environment_rates(conn, league_id, before_date)["league_avg_goals_conceded"]
    if not league_avg:
        return 1.0
    factor = opponent_avg_conceded / league_avg
    return max(0.5, min(1.8, factor))


DEFAULT_EXPECTED_MINUTES_BY_POSITION = {
    "F": 70, "Forward": 70, "Attacker": 70,
    "M": 65, "Midfielder": 65,
    "D": 60, "Defender": 60,
    "G": 90, "Goalkeeper": 90,
}


def expected_minutes(rate_info: dict, position: str | None) -> float:
    if rate_info.get("avg_minutes_5") is not None:
        return rate_info["avg_minutes_5"]
    return DEFAULT_EXPECTED_MINUTES_BY_POSITION.get(position or "", 60)
