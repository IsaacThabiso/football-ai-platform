"""Covers the agent layer's two load-bearing guarantees: it never invents a
player, and it only ever makes the model MORE conservative about minutes.
"""

from agents.base import Agent, AgentResult, Finding
from agents.lineup_agent import LineupAgent


def _findings(*texts: str) -> list[Finding]:
    return [Finding(kind="lineup", title="news", content=t, source_provider="exa") for t in texts]


def test_availability_only_annotates_players_we_already_hold():
    """The old squad scraper pulled names out of prose and filed "League
    History" and "Stadion Widzewa" as players. Availability extraction must
    never introduce a name - only annotate a roster we already trust."""
    agent = LineupAgent()
    out = agent._extract_availability(
        _findings("Stadion Widzewa hosts the match. Kowalski is ruled out with injury."),
        player_names=["Jan Kowalski"],
    )
    assert set(out) == {"Jan Kowalski"}


def test_no_squad_means_no_availability():
    agent = LineupAgent()
    assert agent._extract_availability(_findings("Someone is ruled out."), player_names=[]) == {}


def test_ruled_out_zeroes_expected_minutes():
    agent = LineupAgent()
    out = agent._extract_availability(
        _findings("Harry Kane has been ruled out for three weeks."), ["Harry Kane"]
    )
    assert out["Harry Kane"]["status"] == "out"
    assert out["Harry Kane"]["minutes_factor"] == 0.0


def test_doubtful_reduces_but_does_not_zero():
    agent = LineupAgent()
    out = agent._extract_availability(
        _findings("Erling Haaland is a major doubt after a fitness test."), ["Erling Haaland"]
    )
    assert out["Erling Haaland"]["status"] == "doubtful"
    assert 0.0 < out["Erling Haaland"]["minutes_factor"] < 1.0


def test_most_pessimistic_reading_wins():
    """Conflicting reports must not let an optimistic sentence override an
    injury - a retrieval mistake should cost confidence, never manufacture it."""
    agent = LineupAgent()
    out = agent._extract_availability(
        _findings("Mbappe returns to the squad.", "Mbappe is ruled out with a hamstring problem."),
        ["Kylian Mbappe"],
    )
    assert out["Kylian Mbappe"]["minutes_factor"] == 0.0


def test_availability_factor_never_exceeds_one():
    """The agent may only lower expected minutes below the positional default,
    never inflate them."""
    agent = LineupAgent()
    out = agent._extract_availability(
        _findings("Vinicius returns and is fit again after recovering."), ["Vinicius Junior"]
    )
    for entry in out.values():
        assert entry["minutes_factor"] <= 1.0


def test_short_surnames_are_skipped_to_avoid_false_matches():
    """A three-letter surname would match inside unrelated words."""
    agent = LineupAgent()
    out = agent._extract_availability(_findings("The cup tie is out of reach."), ["Player Ba"])
    assert out == {}


def test_evidence_is_always_attached():
    agent = LineupAgent()
    out = agent._extract_availability(_findings("Saka is suspended for this fixture."), ["Bukayo Saka"])
    assert out["Bukayo Saka"]["evidence"]


def test_agent_reports_a_reason_when_it_does_nothing():
    """Silent no-ops are indistinguishable from never having run - the exact
    failure that made star-predictions look like the AI wasn't wired up."""
    result = Agent()._skip("nothing to do")
    assert result.ok is False and result.reason == "nothing to do"


def test_lineup_agent_needs_both_team_names():
    agent = LineupAgent()
    assert agent.should_run({"home_name": "A", "away_name": "B"}) is True
    assert agent.should_run({"home_name": "A"}) is False


def test_agent_result_counts_findings():
    r = AgentResult(agent="x", ok=True, findings=_findings("a", "b"))
    assert r.stored_count == 2
