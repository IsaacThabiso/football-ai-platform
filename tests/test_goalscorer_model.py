import math

from models.goalscorer_model import poisson_prob_at_least, poisson_prob_at_least_one
from tests.conftest import make_league, make_match, make_team


def test_poisson_at_least_one_matches_closed_form():
    lam = 0.35
    expected = 1 - math.exp(-lam)
    assert abs(poisson_prob_at_least_one(lam) - expected) < 1e-9


def test_poisson_at_least_n_decreases_as_n_increases():
    lam = 1.4
    p1 = poisson_prob_at_least(lam, 1)
    p5 = poisson_prob_at_least(lam, 5)
    p10 = poisson_prob_at_least(lam, 10)
    assert p1 > p5 > p10
    assert p10 < 0.001  # a team averaging 1.4 goals essentially never hits 10+ in one match


def test_poisson_at_least_zero_is_certain():
    assert poisson_prob_at_least(2.0, 0) == 1.0


def test_predict_match_goalscorers_skips_web_search_only_players(db_conn):
    from models.goalscorer_model import predict_match_goalscorers

    league_id = make_league(db_conn)
    home = make_team(db_conn, "Home FC", league_id)
    away = make_team(db_conn, "Away FC", league_id)
    match_id = make_match(db_conn, league_id, home, away, "2026-06-01T15:00:00Z", status="SCHEDULED")

    db_conn.execute(
        "INSERT INTO players (name, normalized_name, team_id, source_provider, is_active) VALUES (?,?,?,?,1)",
        ("Some Player", "some player", home, "web_search"),
    )
    db_conn.commit()

    predictions = predict_match_goalscorers(db_conn, match_id)
    assert predictions == []  # web_search-sourced player has no stats history, must not be scored


class TestZeroChanceCandidatesAreNotListed:
    """A 0% row is not a prediction.

    /goalscorers showed a defender third at "0%" with lambda 0.00, because the
    list was padded to top_n regardless of whether the model had anything to say
    about the players in it. Zero is also a claim we cannot support - anyone on
    the pitch can score - so it is never a probability we mean.
    """

    def _squad(self, db_conn, scorers):
        """scorers: {name: (goals, appearances)} via season stats."""
        from tests.conftest import make_league, make_match, make_team

        league = make_league(db_conn)
        home = make_team(db_conn, "Home FC", league)
        away = make_team(db_conn, "Away FC", league)
        for name, (goals, played) in scorers.items():
            cur = db_conn.execute(
                "INSERT INTO players (name, normalized_name, team_id, position, source_provider) "
                "VALUES (?,?,?,'F','test')", (name, name.lower(), home))
            db_conn.execute(
                "INSERT INTO player_season_stats (player_id, team_id, league_id, season, goals, "
                "played_matches, source_provider) VALUES (?,?,?,'2025',?,?,'test')",
                (cur.lastrowid, home, league, goals, played))
        match = make_match(db_conn, league, home, away, "2026-02-01T15:00:00", status="SCHEDULED")
        db_conn.commit()
        return match

    def test_a_player_with_no_goals_is_left_out(self, db_conn):
        from models.goalscorer_model import predict_match_goalscorers

        match = self._squad(db_conn, {
            "Striker": (8, 16),
            "Defender": (0, 16),      # lambda 0 - not a candidate
        })
        names = [p["name"] for p in predict_match_goalscorers(db_conn, match, top_n=5)]

        assert "Striker" in names
        assert "Defender" not in names, "listed a 0% row as a prediction"

    def test_the_list_is_not_padded_to_top_n(self, db_conn):
        """One real candidate should show one, not three."""
        from models.goalscorer_model import predict_match_goalscorers

        match = self._squad(db_conn, {
            "Striker": (8, 16), "Defender": (0, 16), "Keeper": (0, 16),
        })
        assert len(predict_match_goalscorers(db_conn, match, top_n=5)) == 1

    def test_a_genuinely_unlikely_scorer_is_still_listed(self, db_conn):
        """Only the absence of measured scoring is filtered - a 2% striker is a
        real if unlikely candidate and the model's job is to rank him."""
        from models.goalscorer_model import predict_match_goalscorers

        match = self._squad(db_conn, {"Fringe": (1, 30)})
        picks = predict_match_goalscorers(db_conn, match, top_n=5)

        assert len(picks) == 1
        assert 0 < picks[0]["probability_score"] < 0.20
