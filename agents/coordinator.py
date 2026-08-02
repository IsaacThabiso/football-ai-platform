"""Routes fixtures to the agents that can actually help them.

The scarce resource is provider quota, not compute, so the coordinator's job is
mostly to *not* run things: it asks what a fixture is already missing, dispatches
only the agents that fill those gaps, and refuses to spend on a provider that is
near its ceiling.

It does NOT re-implement provider fallback. Agents call through
core/orchestrator.py, which already routes by capability in priority order,
rotates a provider's own keys on 401/403/429, and skips providers out of quota.
"""

import logging
import sqlite3
import time

from agents.base import Agent, AgentResult
from agents.lineup_agent import agent as lineup_agent
from agents.news_agent import agent as news_agent
from agents.odds_agent import agent as odds_agent
from agents.market_psychology_agent import agent as market_psychology_agent
from agents.player_agent import agent as player_agent
from agents.referee_agent import agent as referee_agent
from agents.rss_agent import agent as rss_agent
from agents.travel_agent import agent as travel_agent
from core.db import get_connection
from core.provider_registry import registry
from core.quota_tracker import usage_fraction

logger = logging.getLogger(__name__)

# Order matters only for readability - the coordinator runs each independently
# and budget-guards them separately. Cheap/keyless agents are listed first so a
# reader sees what still works once the metered providers are exhausted.
AGENTS: tuple[Agent, ...] = (
    rss_agent, market_psychology_agent, travel_agent,
    lineup_agent, news_agent, referee_agent, player_agent, odds_agent,
)

# Above this share of a provider's window, only agents that need no external
# call may run. Leaves headroom for the ingestion jobs, which feed the models
# themselves and therefore outrank enrichment.
BUDGET_CEILING = 0.85


def _budget_blocked(agent: Agent) -> str | None:
    """Which of this agent's providers, if any, is too close to its limit."""
    for capability in getattr(agent, "requires_capabilities", ()):  # noqa: B009
        providers = registry.for_capability(capability)
        if not providers:
            return f"no provider configured for {capability}"
        if all(usage_fraction(p) >= BUDGET_CEILING for p in providers):
            return f"every {capability} provider above {BUDGET_CEILING:.0%} of quota"
    return None


STORE_RETRIES = 4
STORE_BACKOFF_SECONDS = 1.5


def _write_with_retry(conn, write) -> int:
    """Run `write(conn)` inside a commit, retrying while SQLite is busy.

    Flask, the scheduler and any manual run share one SQLite writer, and a
    long-running job can hold it past the 5s busy_timeout. Observed live: a
    lock discarded 21 news findings that had already been paid for in provider
    quota. Waiting a few seconds beats throwing away fetched data - or, for the
    run ledger, losing the record of what an agent actually did.
    """
    last_error: Exception | None = None
    for attempt in range(STORE_RETRIES):
        try:
            result = write(conn)
            conn.commit()
            return result
        except sqlite3.OperationalError as e:
            if "locked" not in str(e).lower() and "busy" not in str(e).lower():
                raise
            last_error = e
            conn.rollback()
            if attempt + 1 < STORE_RETRIES:
                time.sleep(STORE_BACKOFF_SECONDS * (attempt + 1))
    raise last_error if last_error else RuntimeError("write failed without an error")


def _record_run(conn, match_id: int, result: AgentResult) -> None:
    def write(c):
        c.execute(
            "INSERT INTO agent_runs (agent, match_id, ok, findings, reason) VALUES (?,?,?,?,?)",
            (result.agent, match_id, int(result.ok), result.stored_count, result.reason),
        )
        return 0

    _write_with_retry(conn, write)


def _store_findings(conn, match_id: int, result: AgentResult) -> int:
    """Persist an agent's findings.

    Re-running an agent legitimately re-returns the same URLs, and
    match_research is unique on (match_id, kind, source_url), so this upserts
    rather than letting a duplicate abort the whole fixture.
    """
    def write(c):
        stored = 0
        for f in result.findings:
            c.execute(
                "INSERT INTO match_research "
                "(match_id, kind, title, content, source_provider, source_url, confidence) "
                "VALUES (?,?,?,?,?,?,?) "
                "ON CONFLICT(match_id, kind, source_url) DO UPDATE SET "
                "title=excluded.title, content=excluded.content, "
                "source_provider=excluded.source_provider, confidence=excluded.confidence, "
                "fetched_at=datetime('now')",
                (match_id, f.kind, f.title, f.content, f.source_provider, f.source_url, f.confidence),
            )
            stored += 1
        return stored

    return _write_with_retry(conn, write)


def _squad_names(conn, home_team_id: int, away_team_id: int) -> list[str]:
    rows = conn.execute(
        "SELECT name FROM players WHERE team_id IN (?, ?) AND is_active=1",
        (home_team_id, away_team_id),
    ).fetchall()
    return [r["name"] for r in rows]


def _fresh_kinds(conn, match_id: int, ttl_hours: int) -> set[str]:
    """Research kinds already held for this fixture and still inside their TTL.
    An agent whose output is already fresh is skipped rather than re-fetched."""
    rows = conn.execute(
        "SELECT DISTINCT kind FROM match_research WHERE match_id=? AND fetched_at >= datetime('now', ?)",
        (match_id, f"-{ttl_hours} hours"),
    ).fetchall()
    return {r["kind"] for r in rows}


def build_context(conn, match_id: int, ttl_hours: int = 20) -> dict | None:
    """Everything the agents need, plus what this fixture is missing."""
    row = conn.execute(
        "SELECT m.id, m.match_date, m.league_id, m.home_team_id, m.away_team_id, "
        "       ht.name AS home_name, at.name AS away_name "
        "FROM matches m JOIN teams ht ON ht.id=m.home_team_id JOIN teams at ON at.id=m.away_team_id "
        "WHERE m.id=?",
        (match_id,),
    ).fetchone()
    if not row:
        return None

    has_odds = conn.execute(
        "SELECT 1 FROM odds WHERE match_id=? LIMIT 1", (match_id,)
    ).fetchone() is not None

    return {
        "match_id": match_id,
        "match_date": row["match_date"],
        "league_id": row["league_id"],
        "home_name": row["home_name"],
        "away_name": row["away_name"],
        "home_team_id": row["home_team_id"],
        "away_team_id": row["away_team_id"],
        "player_names": _squad_names(conn, row["home_team_id"], row["away_team_id"]),
        "fresh_kinds": _fresh_kinds(conn, match_id, ttl_hours),
        "has_odds": has_odds,
    }


def run_agents_for_match(conn, match_id: int, ttl_hours: int = 20) -> dict[str, AgentResult]:
    context = build_context(conn, match_id, ttl_hours)
    if context is None:
        return {}
    # Release SQLite's read lock before any network work. Agents spend seconds
    # in search calls, and holding the connection across that starves the
    # scheduler sharing this database - it produced a real "database is locked"
    # on the first multi-fixture run.
    conn.commit()

    results: dict[str, AgentResult] = {}
    for agent in AGENTS:
        try:
            if not agent.should_run(context):
                result = AgentResult(agent=agent.name, ok=False, reason="nothing missing for this fixture")
            elif (blocked := _budget_blocked(agent)) is not None:
                result = AgentResult(agent=agent.name, ok=False, reason=f"budget: {blocked}")
            else:
                result = agent.run(context)
                if result.ok and result.findings:
                    _store_findings(conn, match_id, result)
        except Exception as e:
            logger.warning(f"agent {agent.name} failed for match {match_id}: {e}")
            result = AgentResult(agent=agent.name, ok=False, reason=str(e))

        _record_run(conn, match_id, result)
        conn.commit()
        results[agent.name] = result
    return results


def run_agents_for_upcoming(hours_ahead: int = 72, max_fixtures: int = 40, ttl_hours: int = 20) -> dict:
    """Fixtures where we hold a squad come first, then closest kickoff.

    `max_fixtures` was 15, sized when the real provider budgets were unknown -
    every search and news provider carried `limits: []`, so usage_fraction()
    could not throttle them and a conservative cap was the only protection.
    Those ceilings have since been measured from live response headers
    (currentsapi 1,000/day/key, newsdata_io 200/day/key, serpstack 100/MONTH
    /key) and configured, so the tracker now enforces them directly. With
    ~378 fixtures inside the 72-hour window, 40 per pass at four passes a day
    is a meaningful share of them and still well inside the news budget, which
    is the plentiful one.

    Ordering by kickoff alone spent the whole budget on whichever obscure
    fixture happened to be next - a Finnish third-tier game and two U19
    matches, in the first live run. Nothing useful came back: those teams have
    no squad on file, so no availability could be attached to anyone. A team we
    hold players for is a team whose news can actually change a prediction.
    """
    conn = get_connection()
    summary: dict[str, str] = {}
    try:
        matches = conn.execute(
            "SELECT m.id, ht.name AS home_name, at.name AS away_name, "
            "  (SELECT COUNT(*) FROM players p "
            "     WHERE p.team_id IN (m.home_team_id, m.away_team_id) AND p.is_active=1) AS squad_known "
            "FROM matches m "
            "JOIN teams ht ON ht.id=m.home_team_id JOIN teams at ON at.id=m.away_team_id "
            "WHERE m.status='SCHEDULED' "
            "AND datetime(m.match_date) BETWEEN datetime('now') AND datetime('now', ?) "
            "ORDER BY (squad_known > 0) DESC, m.match_date ASC",
            (f"+{hours_ahead} hours",),
        ).fetchall()

        processed = 0
        for m in matches:
            if processed >= max_fixtures:
                break
            results = run_agents_for_match(conn, m["id"], ttl_hours)
            if not results:
                continue
            # Only count a fixture against the cap when an agent actually did
            # external work - skipped fixtures cost nothing and shouldn't
            # consume the budget for ones that still need it.
            if any(r.ok for r in results.values()):
                processed += 1
            summary[f"{m['home_name']} vs {m['away_name']}"] = ", ".join(
                f"{r.agent}:{r.stored_count}" if r.ok else f"{r.agent}:skip({r.reason})"
                for r in results.values()
            )
    finally:
        conn.close()
    return summary


if __name__ == "__main__":
    import ingestion.providers  # noqa: F401
    for k, v in run_agents_for_upcoming(max_fixtures=3).items():
        print(f"{k}: {v}")
