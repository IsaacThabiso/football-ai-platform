from features.team_features import FEATURE_COLUMNS, build_match_features
from tests.conftest import make_league, make_match, make_team


def test_cold_start_returns_all_feature_columns_with_no_history(db_conn):
    league_id = make_league(db_conn)
    home = make_team(db_conn, "New FC", league_id)
    away = make_team(db_conn, "Other FC", league_id)
    match_id = make_match(db_conn, league_id, home, away, "2026-06-01T15:00:00Z", status="SCHEDULED")

    features = build_match_features(db_conn, match_id)
    for col in FEATURE_COLUMNS:
        assert col in features
        assert features[col] is not None


def test_rolling_form_reflects_recent_results(db_conn):
    league_id = make_league(db_conn)
    home = make_team(db_conn, "Strong FC", league_id)
    away = make_team(db_conn, "Weak FC", league_id)
    third = make_team(db_conn, "Filler FC", league_id)

    # Strong FC has scored heavily in its last 5 matches.
    for i in range(5):
        make_match(db_conn, league_id, home, third, f"2026-01-{i+1:02d}T15:00:00Z", home_score=4, away_score=0)

    target_match = make_match(db_conn, league_id, home, away, "2026-02-01T15:00:00Z", status="SCHEDULED")
    features = build_match_features(db_conn, target_match)

    assert features["home_goals_scored_avg_5"] == 4.0
    assert features["home_points_per_game_5"] == 3.0
    assert features["home_goals_scored_max_5"] == 4


def test_no_leakage_from_future_matches(db_conn):
    """A match scheduled AFTER the target match must never influence its features."""
    league_id = make_league(db_conn)
    home = make_team(db_conn, "Team A", league_id)
    away = make_team(db_conn, "Team B", league_id)

    target_match = make_match(db_conn, league_id, home, away, "2026-01-01T15:00:00Z", status="SCHEDULED")
    # A "future" finished match relative to the target - must not leak in.
    make_match(db_conn, league_id, home, away, "2026-06-01T15:00:00Z", home_score=9, away_score=0)

    features = build_match_features(db_conn, target_match)
    assert features["home_goals_scored_max_5"] != 9


def test_h2h_max_goals(db_conn):
    league_id = make_league(db_conn)
    home = make_team(db_conn, "Team A", league_id)
    away = make_team(db_conn, "Team B", league_id)

    make_match(db_conn, league_id, home, away, "2025-01-01T15:00:00Z", home_score=6, away_score=1)
    make_match(db_conn, league_id, away, home, "2025-06-01T15:00:00Z", home_score=1, away_score=1)

    target_match = make_match(db_conn, league_id, home, away, "2026-01-01T15:00:00Z", status="SCHEDULED")
    features = build_match_features(db_conn, target_match)
    assert features["h2h_max_goals"] == 7
    assert features["h2h_home_wins"] == 1
