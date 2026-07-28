import sqlite3

import pytest

from tests.conftest import make_league, make_match, make_team

EXPECTED_TABLES = {
    "leagues", "league_provider_map", "team_provider_map", "league_refresh_state",
    "teams", "matches", "match_provider_map", "standings", "players", "player_match_stats",
    "odds", "corners", "match_stats", "live_scores",
    "predictions", "player_goal_predictions", "standings_mismatches",
    "api_usage_log", "model_registry",
}


def test_all_tables_exist(db_conn):
    tables = {r["name"] for r in db_conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    )}
    assert EXPECTED_TABLES.issubset(tables)


def test_wal_mode_enabled(db_conn):
    mode = db_conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode.lower() == "wal"


def test_foreign_keys_enabled(db_conn):
    assert db_conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1


def test_predictions_unique_constraint_prevents_duplicate_writes(db_conn):
    """The legacy table had no uniqueness constraint at all, which is exactly how
    it grew to 10,960 rows from repeated dashboard loads - this must not regress."""
    league_id = make_league(db_conn)
    home = make_team(db_conn, "Home FC", league_id)
    away = make_team(db_conn, "Away FC", league_id)
    match_id = make_match(db_conn, league_id, home, away, "2026-01-01T15:00:00Z", status="SCHEDULED")

    db_conn.execute(
        "INSERT INTO predictions (match_id, market, model_version, predicted_probability) VALUES (?,?,?,?)",
        (match_id, "btts", "v1", 0.55),
    )
    with pytest.raises(sqlite3.IntegrityError):
        db_conn.execute(
            "INSERT INTO predictions (match_id, market, model_version, predicted_probability) VALUES (?,?,?,?)",
            (match_id, "btts", "v1", 0.60),
        )


def test_corners_unique_per_match_and_source(db_conn):
    league_id = make_league(db_conn)
    home = make_team(db_conn, "Home FC", league_id)
    away = make_team(db_conn, "Away FC", league_id)
    match_id = make_match(db_conn, league_id, home, away, "2026-01-01T15:00:00Z")

    db_conn.execute(
        "INSERT INTO corners (match_id, home_corners, away_corners, source_provider, is_validated) VALUES (?,?,?,?,?)",
        (match_id, 5, 6, "provider_a", 1),
    )
    # A second provider's reading for the same match is allowed (cross-checking).
    db_conn.execute(
        "INSERT INTO corners (match_id, home_corners, away_corners, source_provider, is_validated) VALUES (?,?,?,?,?)",
        (match_id, 4, 7, "provider_b", 1),
    )
    with pytest.raises(sqlite3.IntegrityError):
        db_conn.execute(
            "INSERT INTO corners (match_id, home_corners, away_corners, source_provider, is_validated) VALUES (?,?,?,?,?)",
            (match_id, 0, 0, "provider_a", 0),
        )
