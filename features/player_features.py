"""Player-level features for the anytime-goalscorer Poisson model
(models/goalscorer_model.py). Everything here is strictly historical (before
the target match's date) to avoid leakage.
"""

import sqlite3

from features.team_features import _league_environment_rates

MIN_MINUTES_FOR_RATE = 90  # below this, goals_per_90 is too noisy to trust


MIN_APPEARANCES_FOR_SEASON_RATE = 3


def _season_aggregate_rate(conn: sqlite3.Connection, player_id: int, appearances: int) -> dict:
    """Coarser fallback when per-match minutes aren't available.

    player_match_stats only comes from API-Football, which is capped at 100
    calls/day per key, so most players have no per-match history. Season
    aggregates (goals + appearances) come from football-data.org with no daily
    cap, and are enough for a usable rate.

    Minutes are unknown here, so this assumes a full 90 per appearance. That
    makes the resulting per-90 rate a LOWER bound - a substitute who scored 3
    in 10 appearances of 30 minutes really rates far higher - which is the
    right direction to err for a betting surface. Flagged as its own
    confidence level so the approximation is never mistaken for measured data.
    """
    row = conn.execute(
        "SELECT SUM(goals) AS goals, SUM(played_matches) AS played, "
        "       SUM(COALESCE(minutes_played, 0)) AS minutes FROM player_season_stats "
        "WHERE player_id=?",
        (player_id,),
    ).fetchone()
    if not row or not row["played"] or row["played"] < MIN_APPEARANCES_FOR_SEASON_RATE:
        return {
            "goals_per_90": None, "avg_minutes_5": None, "appearance_rate": None,
            "sample_size": appearances, "confidence": "low",
        }

    goals, played, minutes = row["goals"] or 0, row["played"], row["minutes"] or 0

    if minutes >= MIN_MINUTES_FOR_RATE:
        # Real minutes: an exact per-90 rate, no assumption required. Bzzoiro
        # reports actual minutes per appearance, so this is the preferred path.
        return {
            "goals_per_90": (goals / minutes) * 90,
            "avg_minutes_5": minutes / played if played else None,
            "appearance_rate": None,
            "sample_size": played,
            "confidence": "season_minutes",
        }

    # No minutes recorded (football-data.org's scorer tables give goals and
    # appearances only), so assume a full 90 each time. That understates a
    # substitute's true rate, which is the safe direction to be wrong in.
    return {
        # goals / (played * 90) * 90 reduces to goals / played.
        "goals_per_90": goals / played,
        "avg_minutes_5": None,
        "appearance_rate": None,
        "sample_size": played,
        "confidence": "season_aggregate",
    }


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
        return _season_aggregate_rate(conn, player_id, appearances)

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
