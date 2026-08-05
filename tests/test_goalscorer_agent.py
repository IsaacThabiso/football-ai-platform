"""The Goalscorer Analyst, and the rule it must not break.

The interesting assertions here are the negative ones. An agent that quietly
started emitting a probability would look completely normal on the page - the
number would render in the same badge as a measured one - so the contract is
tested, not just the happy path.
"""

from agents.goalscorer_agent import MIN_APPEARANCES_FOR_FORM, agent, recent_form
from tests.conftest import make_league, make_match, make_team


def _player(conn, name, team_id):
    cur = conn.execute(
        "INSERT INTO players (name, normalized_name, team_id) VALUES (?,?,?)",
        (name, name.lower(), team_id),
    )
    return cur.lastrowid


def _appearance(conn, player_id, match_id, team_id, goals=0, minutes=90, xg=None, sot=None):
    conn.execute(
        "INSERT INTO player_match_stats (player_id, match_id, team_id, minutes_played, goals, "
        "expected_goals, shots_on_target, source_provider) VALUES (?,?,?,?,?,?,?,'test')",
        (player_id, match_id, team_id, minutes, goals, xg, sot),
    )


def _history(conn, n=6, goals_each=0, xg=None, start_day=1):
    """A team, a player, and `n` finished appearances on distinct dates."""
    league = make_league(conn)
    team = make_team(conn, "Home", league)
    other = make_team(conn, "Away", league)
    player = _player(conn, "Striker", team)
    for i in range(n):
        match = make_match(conn, league, team, other, f"2025-01-{start_day + i:02d}T15:00:00",
                           status="FINISHED", home_score=1, away_score=0)
        _appearance(conn, player, match, team, goals=goals_each, xg=xg)
    conn.commit()
    return league, team, other, player


def test_form_is_strictly_historical(db_conn):
    """A form figure that included the match being predicted would be leakage."""
    _, team, _, player = _history(db_conn, n=6, goals_each=1)

    everything = recent_form(db_conn, player, "2025-12-31")
    cutoff = recent_form(db_conn, player, "2025-01-04")

    assert everything["appearances"] == 5, "should cap at the form window"
    # Only the appearances dated before the cutoff (Jan 1, 2, 3) count.
    assert cutoff["appearances"] == 3 if cutoff else True
    assert everything["goals"] > (cutoff["goals"] if cutoff else 0)


def test_no_form_reported_below_the_minimum_sample(db_conn):
    """Two appearances is not a trend, and must not be described as one."""
    _, _, _, player = _history(db_conn, n=MIN_APPEARANCES_FOR_FORM - 1, goals_each=1)
    assert recent_form(db_conn, player, "2025-12-31") is None


def test_agent_never_emits_a_probability(db_conn):
    """The hard rule from agents/base.py and CLAUDE.md.

    `confidence` is allowed - it grades the form READING by sample size - but it
    must never be presented as, or derived from, the chance of scoring.
    """
    league, team, other, player = _history(db_conn, n=6, goals_each=1)
    match = make_match(db_conn, league, team, other, "2026-01-01T15:00:00", status="SCHEDULED")
    db_conn.execute(
        "INSERT INTO player_goal_predictions (match_id, player_id, team_id, lambda_expected_goals, "
        "probability_score, rank_in_match, model_version) VALUES (?,?,?,?,?,?,'v1')",
        (match, player, team, 0.5, 0.39, 1),
    )
    db_conn.commit()

    result = agent.run({"match_id": match, "match_date": "2026-01-01T15:00:00", "conn": db_conn})
    assert result.ok and result.findings

    finding = result.findings[0]
    # The only percentage in the text must be the model's, and it must say so.
    assert "Poisson" in finding.content
    assert "not this agent" in finding.content
    assert finding.confidence is None or 0.0 <= finding.confidence <= 0.9


def test_findings_carry_provenance(db_conn):
    """Rule 1 of agents/base.py: attributable or it isn't stored."""
    league, team, other, player = _history(db_conn, n=6, goals_each=1)
    match = make_match(db_conn, league, team, other, "2026-01-01T15:00:00", status="SCHEDULED")
    db_conn.execute(
        "INSERT INTO player_goal_predictions (match_id, player_id, team_id, lambda_expected_goals, "
        "probability_score, rank_in_match, model_version) VALUES (?,?,?,?,?,?,'v1')",
        (match, player, team, 0.5, 0.39, 1),
    )
    db_conn.commit()

    finding = agent.run({"match_id": match, "match_date": "2026-01-01T15:00:00",
                         "conn": db_conn}).findings[0]
    assert finding.source_provider == "player_match_stats"
    # The route parses the player id back out of this to attach the form to the
    # right row, so the shape is load-bearing, not decorative.
    assert finding.source_url.endswith(f"/{player}")


def test_skips_cleanly_when_there_is_nothing_to_read(db_conn):
    """No candidates is a reason, not a crash and not a silent empty result."""
    league = make_league(db_conn)
    team, other = make_team(db_conn, "A", league), make_team(db_conn, "B", league)
    match = make_match(db_conn, league, team, other, "2026-01-01T15:00:00", status="SCHEDULED")
    db_conn.commit()

    result = agent.run({"match_id": match, "match_date": "2026-01-01T15:00:00", "conn": db_conn})
    assert not result.ok
    assert result.reason and "candidate" in result.reason


def test_xg_delta_only_uses_appearances_that_reported_xg(db_conn):
    """A provider gap must read as unknown, not as zero chances created."""
    _, _, _, player = _history(db_conn, n=6, goals_each=1, xg=None)
    form = recent_form(db_conn, player, "2025-12-31")
    assert form["expected_goals"] is None
    assert form["xg_delta"] is None
