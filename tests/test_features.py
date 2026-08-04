import features.team_features as tf
from features.team_features import FEATURE_COLUMNS, build_match_features
from tests.conftest import make_league, make_match, make_match_stats, make_team


def _clear_caches():
    """The league-environment and referee caches are module-level and keyed by
    id/name, which collide across tests that build their own tiny fixtures."""
    tf._ENV_CACHE.clear()
    tf._REFEREE_CACHE.clear()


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


class TestHalfTimeFeatures:
    """fh_over_05/15 and sh_over_05/15 were trained AND served on full-time
    goals form alone, while 176,353 matches carried a half-time score no
    feature read."""

    def test_half_time_form_is_read(self, db_conn):
        _clear_caches()
        league_id = make_league(db_conn)
        home = make_team(db_conn, "Fast Starters", league_id)
        away = make_team(db_conn, "Opponent", league_id)
        third = make_team(db_conn, "Filler", league_id)
        # Every goal of every match arrived before the break.
        for i in range(5):
            make_match(db_conn, league_id, home, third, f"2026-01-{i+1:02d}T15:00:00Z",
                       home_score=2, away_score=0, home_score_ht=2, away_score_ht=0)

        target = make_match(db_conn, league_id, home, away, "2026-02-01T15:00:00Z", status="SCHEDULED")
        f = build_match_features(db_conn, target)
        assert f["home_ht_goals_avg"] == 2.0
        assert f["home_ht_over_05_streak"] == 1.0
        assert f["home_ht_goal_share"] == 1.0
        assert f["home_sh_goals_avg"] == 0.0
        assert f["home_ht_matches"] == 5

    def test_a_cagey_side_is_distinguishable_from_a_fast_starter(self, db_conn):
        """Same full-time average, opposite first-half behaviour. Without these
        features the two are literally the same input vector."""
        _clear_caches()
        league_id = make_league(db_conn)
        fast = make_team(db_conn, "Fast", league_id)
        slow = make_team(db_conn, "Slow", league_id)
        filler = make_team(db_conn, "Filler", league_id)
        opp = make_team(db_conn, "Opp", league_id)
        for i in range(5):
            make_match(db_conn, league_id, fast, filler, f"2026-01-{i+1:02d}T15:00:00Z",
                       home_score=2, away_score=0, home_score_ht=2, away_score_ht=0)
            make_match(db_conn, league_id, slow, filler, f"2026-01-{i+1:02d}T18:00:00Z",
                       home_score=2, away_score=0, home_score_ht=0, away_score_ht=0)

        f_fast = build_match_features(db_conn, make_match(
            db_conn, league_id, fast, opp, "2026-02-01T15:00:00Z", status="SCHEDULED"))
        f_slow = build_match_features(db_conn, make_match(
            db_conn, league_id, slow, opp, "2026-02-01T18:00:00Z", status="SCHEDULED"))

        assert f_fast["home_goals_scored_avg_5"] == f_slow["home_goals_scored_avg_5"]
        assert f_fast["home_ht_goals_avg"] > f_slow["home_ht_goals_avg"]

    def test_missing_half_time_falls_back_rather_than_reading_as_goalless(self, db_conn):
        """A match with no recorded half-time score is not a match that was 0-0
        at the break - imputing 0 would teach exactly that."""
        _clear_caches()
        league_id = make_league(db_conn)
        home = make_team(db_conn, "NoHT", league_id)
        away = make_team(db_conn, "Opp", league_id)
        filler = make_team(db_conn, "Filler", league_id)
        for i in range(5):
            make_match(db_conn, league_id, home, filler, f"2026-01-{i+1:02d}T15:00:00Z",
                       home_score=3, away_score=1)  # no HT columns

        f = build_match_features(db_conn, make_match(
            db_conn, league_id, home, away, "2026-02-01T15:00:00Z", status="SCHEDULED"))
        assert f["home_ht_matches"] == 0
        assert f["home_ht_goals_avg"] > 0, "must fall back to the league baseline, not 0"


class TestShotFeatures:
    """117,234 matches carried shots and shots-on-target. The trainer selected
    the columns into every card-market training row and discarded them."""

    def test_shots_and_accuracy_are_read(self, db_conn):
        _clear_caches()
        league_id = make_league(db_conn)
        home = make_team(db_conn, "Sharp", league_id)
        away = make_team(db_conn, "Opp", league_id)
        filler = make_team(db_conn, "Filler", league_id)
        for i in range(5):
            mid = make_match(db_conn, league_id, home, filler, f"2026-01-{i+1:02d}T15:00:00Z",
                             home_score=2, away_score=0)
            make_match_stats(db_conn, mid, shots_home=20, sot_home=10, red_home=1)

        f = build_match_features(db_conn, make_match(
            db_conn, league_id, home, away, "2026-02-01T15:00:00Z", status="SCHEDULED"))
        assert f["home_shots_for_avg"] == 20
        assert f["home_sot_for_avg"] == 10
        assert f["home_sot_ratio"] == 0.5
        assert f["home_reds_for_avg"] == 1.0

    def test_sot_ratio_survives_a_side_that_took_no_shots(self, db_conn):
        _clear_caches()
        league_id = make_league(db_conn)
        home = make_team(db_conn, "Shotless", league_id)
        away = make_team(db_conn, "Opp", league_id)
        filler = make_team(db_conn, "Filler", league_id)
        for i in range(3):
            mid = make_match(db_conn, league_id, home, filler, f"2026-01-{i+1:02d}T15:00:00Z",
                             home_score=0, away_score=1)
            make_match_stats(db_conn, mid, shots_home=0, sot_home=0)

        f = build_match_features(db_conn, make_match(
            db_conn, league_id, home, away, "2026-02-01T15:00:00Z", status="SCHEDULED"))
        assert f["home_sot_ratio"] is not None  # no ZeroDivisionError, no None in the vector


class TestRefereeFeatures:
    def test_referee_card_tendency_is_read(self, db_conn):
        _clear_caches()
        league_id = make_league(db_conn)
        home = make_team(db_conn, "A", league_id)
        away = make_team(db_conn, "B", league_id)
        filler = make_team(db_conn, "Filler", league_id)
        for i in range(12):  # above _MIN_REFEREE_MATCHES
            mid = make_match(db_conn, league_id, home, filler, f"2026-01-{i+1:02d}T15:00:00Z",
                             home_score=1, away_score=1, referee="Strict Official")
            make_match_stats(db_conn, mid, yellow_home=5, yellow_away=5, red_home=1)

        f = build_match_features(db_conn, make_match(
            db_conn, league_id, home, away, "2026-02-01T15:00:00Z",
            status="SCHEDULED", referee="Strict Official"))
        assert f["has_referee"] == 1
        assert f["referee_cards_avg"] == 10
        assert f["referee_reds_avg"] == 1.0

    def test_no_referee_is_flagged_rather_than_faked(self, db_conn):
        """Upcoming fixtures rarely carry an official - only football-data.co.uk
        supplies them, and only historically."""
        _clear_caches()
        league_id = make_league(db_conn)
        f = build_match_features(db_conn, make_match(
            db_conn, league_id, make_team(db_conn, "A", league_id),
            make_team(db_conn, "B", league_id), "2026-02-01T15:00:00Z", status="SCHEDULED"))
        assert f["has_referee"] == 0
        assert f["referee_matches"] == 0
        assert f["referee_cards_avg"] is not None  # a league default, never None

    def test_a_thin_referee_record_falls_back(self, db_conn):
        _clear_caches()
        league_id = make_league(db_conn)
        home = make_team(db_conn, "A", league_id)
        away = make_team(db_conn, "B", league_id)
        filler = make_team(db_conn, "Filler", league_id)
        for i in range(3):  # below _MIN_REFEREE_MATCHES
            mid = make_match(db_conn, league_id, home, filler, f"2026-01-{i+1:02d}T15:00:00Z",
                             home_score=1, away_score=1, referee="New Official")
            make_match_stats(db_conn, mid, yellow_home=9, yellow_away=9)

        f = build_match_features(db_conn, make_match(
            db_conn, league_id, home, away, "2026-02-01T15:00:00Z",
            status="SCHEDULED", referee="New Official"))
        assert f["has_referee"] == 0, "3 matches is not enough to claim a tendency"
        assert f["referee_cards_avg"] < 18

    def test_referee_tendency_does_not_leak_from_the_future(self, db_conn):
        """The whole module guarantees windows strictly before the target date.
        A career average would have been cheaper and would have folded matches
        played AFTER this fixture into its own features."""
        _clear_caches()
        league_id = make_league(db_conn)
        home = make_team(db_conn, "A", league_id)
        away = make_team(db_conn, "B", league_id)
        filler = make_team(db_conn, "Filler", league_id)
        # Calm before the target date...
        for i in range(12):
            mid = make_match(db_conn, league_id, home, filler, f"2026-01-{i+1:02d}T15:00:00Z",
                             home_score=1, away_score=1, referee="Ref X")
            make_match_stats(db_conn, mid, yellow_home=1, yellow_away=1)
        target = make_match(db_conn, league_id, home, away, "2026-02-01T15:00:00Z",
                            status="SCHEDULED", referee="Ref X")
        # ...card-happy afterwards. Must not influence the target's features.
        for i in range(12):
            mid = make_match(db_conn, league_id, home, filler, f"2026-03-{i+1:02d}T15:00:00Z",
                             home_score=1, away_score=1, referee="Ref X")
            make_match_stats(db_conn, mid, yellow_home=9, yellow_away=9)

        f = build_match_features(db_conn, target)
        assert f["referee_cards_avg"] == 2, "future matches leaked into the referee average"
