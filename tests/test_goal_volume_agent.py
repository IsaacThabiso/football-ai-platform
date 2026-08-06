"""Goal volume: how many, at match and player level.

The multi-goal numbers are the ones most likely to be quietly wrong, because
nobody checks a 0.2% figure. So the tests pin the arithmetic against the
closed-form Poisson and pin the ordering that makes the ladder meaningful:
P(1+) > P(2+) > P(3+) > P(4+), always, for every lambda.
"""

import math

import pytest

from agents.goal_volume_agent import (
    NOTABLE_2PLUS,
    agent,
    expected_match_goals,
    multi_goal_candidates,
)
from models.goalscorer_model import poisson_prob_at_least, poisson_prob_at_least_one
from tests.conftest import make_league, make_match, make_team


class TestMultiGoalArithmetic:
    @pytest.mark.parametrize("lam", [0.05, 0.2, 0.55, 0.8, 1.2, 2.5])
    def test_the_ladder_is_strictly_decreasing(self, lam):
        """2+ can never be likelier than 1+. A ladder that inverts is the same
        class of nonsense models/coherence.py exists to stop."""
        p1 = poisson_prob_at_least_one(lam)
        p2 = poisson_prob_at_least(lam, 2)
        p3 = poisson_prob_at_least(lam, 3)
        p4 = poisson_prob_at_least(lam, 4)
        assert p1 > p2 > p3 > p4
        assert 0.0 <= p4 and p1 <= 1.0

    def test_two_plus_matches_the_closed_form(self):
        """P(X>=2) = 1 - e^-l - l*e^-l."""
        lam = 0.55
        expected = 1 - math.exp(-lam) - lam * math.exp(-lam)
        assert poisson_prob_at_least(lam, 2) == pytest.approx(expected, abs=1e-9)

    def test_a_player_who_cannot_score_has_no_multi_goal_chance(self):
        assert poisson_prob_at_least(0.0, 2) == pytest.approx(0.0)
        assert poisson_prob_at_least(0.0, 4) == pytest.approx(0.0)

    def test_the_model_returns_all_four_rungs(self, db_conn):
        from models.goalscorer_model import predict_match_goalscorers

        league = make_league(db_conn)
        home, away = make_team(db_conn, "A", league), make_team(db_conn, "B", league)
        player = db_conn.execute(
            "INSERT INTO players (name, normalized_name, team_id, position, is_active) "
            "VALUES ('Striker','striker',?, 'F', 1)", (home,)).lastrowid
        db_conn.execute(
            "INSERT INTO player_season_stats (player_id, team_id, league_id, season, goals, "
            "played_matches, minutes_played, source_provider) VALUES (?,?,?,'2025',10,20,1800,'test')",
            (player, home, league))
        for i in range(6):
            past = make_match(db_conn, league, home, away, f"2025-05-{i + 1:02d}T15:00:00",
                              status="FINISHED", home_score=2, away_score=1)
            db_conn.execute(
                "INSERT INTO player_match_stats (player_id, match_id, team_id, minutes_played, "
                "goals, source_provider) VALUES (?,?,?,90,1,'test')", (player, past, home))
        fixture = make_match(db_conn, league, home, away, "2026-02-01T15:00:00", status="SCHEDULED")
        db_conn.commit()

        picks = predict_match_goalscorers(db_conn, fixture, top_n=3)
        assert picks
        p = picks[0]
        assert p["probability_score"] > p["probability_2plus"] > p["probability_3plus"] > p["probability_4plus"]


class TestExpectedMatchGoals:
    def _sides(self, db_conn, home_scores, away_scores):
        league = make_league(db_conn)
        home, away = make_team(db_conn, "H", league), make_team(db_conn, "A", league)
        other = make_team(db_conn, "Other", league)
        for i, s in enumerate(home_scores):
            make_match(db_conn, league, home, other, f"2025-06-{i + 1:02d}T15:00:00",
                       status="FINISHED", home_score=s, away_score=1)
        for i, s in enumerate(away_scores):
            make_match(db_conn, league, away, other, f"2025-07-{i + 1:02d}T15:00:00",
                       status="FINISHED", home_score=s, away_score=1)
        db_conn.commit()
        return league, home, away

    def test_it_pairs_attack_against_the_other_side_defence(self, db_conn):
        """Both sides score 2 and concede 1, so 3.0 total - not 6.0 from adding
        the raw scoring rates, and not 2.0 from averaging carelessly."""
        league, home, away = self._sides(db_conn, [2] * 6, [2] * 6)
        out = expected_match_goals(db_conn, home, away, league, "2026-01-01")
        assert out["home_expected"] == pytest.approx(1.5)
        assert out["away_expected"] == pytest.approx(1.5)
        assert out["total"] == pytest.approx(3.0)

    def test_no_estimate_without_enough_history(self, db_conn):
        league, home, away = self._sides(db_conn, [2, 1], [1, 2])
        assert expected_match_goals(db_conn, home, away, league, "2026-01-01") is None

    def test_it_never_reads_the_fixture_being_predicted(self, db_conn):
        league, home, away = self._sides(db_conn, [2] * 6, [2] * 6)
        assert expected_match_goals(db_conn, home, away, league, "2025-06-02") is None, (
            "counted matches on or after the cutoff")

    def test_the_comparison_is_against_this_league_not_a_global_average(self, db_conn):
        """3.1 goals is unremarkable in a division averaging 3.2 and notable in
        one averaging 2.4, and only the league's own environment knows which."""
        league, home, away = self._sides(db_conn, [2] * 6, [2] * 6)
        out = expected_match_goals(db_conn, home, away, league, "2026-01-01")
        assert out["league_typical"] > 0
        assert out["vs_league"] == pytest.approx(out["total"] - out["league_typical"])


class TestCandidateSelection:
    def _pick(self, db_conn, match_id, team_id, name, p1, p2, p3=0.01, p4=0.001):
        player = db_conn.execute(
            "INSERT INTO players (name, normalized_name, team_id) VALUES (?,?,?)",
            (name, name.lower(), team_id)).lastrowid
        db_conn.execute(
            "INSERT INTO player_goal_predictions (match_id, player_id, team_id, "
            "lambda_expected_goals, probability_score, rank_in_match, model_version, "
            "probability_2plus, probability_3plus, probability_4plus) "
            "VALUES (?,?,?,0.5,?,1,'v1',?,?,?)",
            (match_id, player, team_id, p1, p2, p3, p4))

    def test_longshots_are_not_listed(self, db_conn):
        """At a lambda of 0.35 a brace is 4.9% - naming that is noise dressed as
        insight."""
        league = make_league(db_conn)
        home, away = make_team(db_conn, "A", league), make_team(db_conn, "B", league)
        match = make_match(db_conn, league, home, away, "2026-02-01T15:00:00", status="SCHEDULED")
        self._pick(db_conn, match, home, "Longshot", 0.30, NOTABLE_2PLUS / 2)
        self._pick(db_conn, match, home, "Real", 0.55, NOTABLE_2PLUS * 2)
        db_conn.commit()

        names = [c["name"] for c in multi_goal_candidates(db_conn, match)]
        assert names == ["Real"]

    def test_picks_without_multi_goal_figures_are_skipped(self, db_conn):
        """Rows predicted before these columns existed carry NULL, and NULL is
        not zero - it means unknown."""
        league = make_league(db_conn)
        home, away = make_team(db_conn, "A", league), make_team(db_conn, "B", league)
        match = make_match(db_conn, league, home, away, "2026-02-01T15:00:00", status="SCHEDULED")
        player = db_conn.execute(
            "INSERT INTO players (name, normalized_name, team_id) VALUES ('Old','old',?)",
            (home,)).lastrowid
        db_conn.execute(
            "INSERT INTO player_goal_predictions (match_id, player_id, team_id, "
            "lambda_expected_goals, probability_score, rank_in_match, model_version) "
            "VALUES (?,?,?,0.5,0.4,1,'v1')", (match, player, home))
        db_conn.commit()

        assert multi_goal_candidates(db_conn, match) == []


def test_the_agent_states_that_its_total_is_not_a_probability(db_conn):
    """A count and a probability rendered side by side are easy to confuse, and
    only one of them is calibrated."""
    league = make_league(db_conn)
    home, away = make_team(db_conn, "H", league), make_team(db_conn, "A", league)
    other = make_team(db_conn, "Other", league)
    for i in range(6):
        make_match(db_conn, league, home, other, f"2025-06-{i + 1:02d}T15:00:00",
                   status="FINISHED", home_score=2, away_score=1)
        make_match(db_conn, league, away, other, f"2025-07-{i + 1:02d}T15:00:00",
                   status="FINISHED", home_score=2, away_score=1)
    fixture = make_match(db_conn, league, home, away, "2026-02-01T15:00:00", status="SCHEDULED")
    db_conn.commit()

    result = agent.run({
        "match_id": fixture, "match_date": "2026-02-01T15:00:00", "league_id": league,
        "home_team_id": home, "away_team_id": away,
        "home_name": "H", "away_name": "A", "conn": db_conn,
    })
    assert result.ok
    assert any("not a probability" in f.content for f in result.findings)
