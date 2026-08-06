"""The Match Analyst: home/away correctness, leakage, and thin samples.

Three failure modes drive these tests, and all three produce a number that
looks entirely reasonable on the page:

  - reading the wrong column, so an away side is described by its opponent's
    shots;
  - including the match being predicted, so "form" describes the answer;
  - averaging one recorded match and presenting it as a six-match rate.
"""

from agents.match_analyst import (
    MIN_MATCHES_FOR_PROFILE,
    MIN_RECORDED_FOR_RATE,
    _describe,
    agent,
    team_profile,
)
from tests.conftest import make_league, make_match, make_match_stats, make_team


def _fixture(db_conn, n=6, home_for=2, away_for=0, with_stats=True, start_day=1):
    """`n` finished matches where `team` played AWAY every time.

    Away deliberately: reading `shots_home` regardless of side is the easy bug,
    and it only shows up when the team under test is not the home one.
    """
    league = make_league(db_conn)
    team = make_team(db_conn, "Ours", league)
    other = make_team(db_conn, "Theirs", league)
    for i in range(n):
        match = make_match(db_conn, league, other, team, f"2025-01-{start_day + i:02d}T15:00:00",
                           status="FINISHED", home_score=home_for, away_score=away_for)
        if with_stats:
            # home gets 20 shots, away (our team) gets 5 - asymmetric so a
            # side mix-up is unmissable.
            make_match_stats(db_conn, match, shots_home=20, shots_away=5,
                             sot_home=9, sot_away=2, yellow_home=1, yellow_away=4,
                             fouls_home=8, fouls_away=15)
    db_conn.commit()
    return league, team, other


def test_reads_the_away_columns_for_an_away_side(db_conn):
    _, team, _ = _fixture(db_conn)
    profile = team_profile(db_conn, team, "2025-12-31")

    assert profile["shots"] == 5, "took the home side's shots for an away team"
    assert profile["shots_against"] == 20
    assert profile["on_target"] == 2
    assert profile["cards"] == 4
    assert profile["fouls"] == 15


def test_goals_are_read_from_the_correct_side(db_conn):
    _, team, _ = _fixture(db_conn, home_for=3, away_for=1)
    profile = team_profile(db_conn, team, "2025-12-31")
    assert profile["goals_for"] == 1.0
    assert profile["goals_against"] == 3.0


def test_never_reads_the_fixture_being_analysed(db_conn):
    """A form figure including the target match describes the answer."""
    _, team, _ = _fixture(db_conn, n=6, start_day=1)
    cutoff = team_profile(db_conn, team, "2025-01-04")
    assert cutoff["matches"] == 3, "counted matches on or after the cutoff"


def test_no_profile_below_the_minimum_match_count(db_conn):
    _, team, _ = _fixture(db_conn, n=MIN_MATCHES_FOR_PROFILE - 1)
    assert team_profile(db_conn, team, "2025-12-31") is None


def test_a_thin_statistic_is_omitted_rather_than_averaged(db_conn):
    """Six matches on file, shots recorded for one.

    "14.0 shots" from a single match renders identically to a six-match
    average, so the line is dropped instead of caveated.
    """
    league = make_league(db_conn)
    team = make_team(db_conn, "Ours", league)
    other = make_team(db_conn, "Theirs", league)
    for i in range(6):
        match = make_match(db_conn, league, team, other, f"2025-02-{i + 1:02d}T15:00:00",
                           status="FINISHED", home_score=1, away_score=1)
        if i == 0:
            make_match_stats(db_conn, match, shots_home=14, shots_away=9)
    db_conn.commit()

    profile = team_profile(db_conn, team, "2025-12-31")
    assert profile["shots_recorded"] == 1
    assert profile["shots_recorded"] < MIN_RECORDED_FOR_RATE
    assert "shots" not in _describe("Ours", profile)
    # Goals are recorded for every match, so they are still reported.
    assert "scored" in _describe("Ours", profile)


def test_a_missing_statistic_is_not_counted_as_zero(db_conn):
    """Absent shots must not read as a match in which nobody shot."""
    league = make_league(db_conn)
    team = make_team(db_conn, "Ours", league)
    other = make_team(db_conn, "Theirs", league)
    for i in range(6):
        match = make_match(db_conn, league, team, other, f"2025-03-{i + 1:02d}T15:00:00",
                           status="FINISHED", home_score=1, away_score=0)
        if i < 3:
            make_match_stats(db_conn, match, shots_home=10, shots_away=10)
    db_conn.commit()

    profile = team_profile(db_conn, team, "2025-12-31")
    assert profile["shots"] == 10, "averaged over 6 instead of the 3 with data"
    assert profile["shots_recorded"] == 3


def test_conversion_uses_only_matches_that_recorded_shots(db_conn):
    """Dividing every goal by the shots we happen to hold invents a rate.

    Six matches, one goal each; shots on target recorded for three of them at
    5 apiece. The honest figure is 3 goals over 15 shots, not 6 over 15.
    """
    league = make_league(db_conn)
    team = make_team(db_conn, "Ours", league)
    other = make_team(db_conn, "Theirs", league)
    for i in range(6):
        match = make_match(db_conn, league, team, other, f"2025-04-{i + 1:02d}T15:00:00",
                           status="FINISHED", home_score=1, away_score=0)
        if i < 3:
            make_match_stats(db_conn, match, shots_home=12, shots_away=8, sot_home=5, sot_away=3)
    db_conn.commit()

    profile = team_profile(db_conn, team, "2025-12-31")
    assert profile["conversion"] == 3 / 15
    assert profile["conversion"] <= 1.0


def test_agent_produces_no_probability_and_says_so(db_conn):
    league, team, other = _fixture(db_conn)
    result = agent.run({
        "match_id": 1, "match_date": "2025-12-31",
        "home_team_id": other, "away_team_id": team,
        "home_name": "Theirs", "away_name": "Ours", "conn": db_conn,
    })
    assert result.ok and result.findings
    for finding in result.findings:
        assert "not a probability" in finding.content
        assert finding.source_provider == "match_stats"
        assert finding.confidence is None or 0.0 <= finding.confidence <= 0.9


def test_agent_skips_cleanly_with_no_history(db_conn):
    league = make_league(db_conn)
    a, b = make_team(db_conn, "A", league), make_team(db_conn, "B", league)
    db_conn.commit()
    result = agent.run({
        "match_id": 1, "match_date": "2025-12-31",
        "home_team_id": a, "away_team_id": b,
        "home_name": "A", "away_name": "B", "conn": db_conn,
    })
    assert not result.ok and result.reason
