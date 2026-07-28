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
