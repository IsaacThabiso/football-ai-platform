"""Decides which agents to run for a fixture, and persists what they find.

The scarce resource is provider quota, not compute, so the coordinator's job
is to skip work rather than to do it. It asks each agent whether the fixture
is worth its attention, runs only those that say yes, and stores findings with
their provenance into match_research.

It does NOT re-implement provider fallback. Agents call through
core/orchestrator.py, which already handles "this provider is blocked, use the
next one" and per-key rotation.
"""

import logging

from agents.base import Agent, AgentResult
from agents.lineup_agent import agent as lineup_agent
from core.db import get_connection

logger = logging.getLogger(__name__)

AGENTS: tuple[Agent, ...] = (lineup_agent,)


def _store_findings(conn, match_id: int, result: AgentResult) -> int:
    """Re-running an agent legitimately re-returns the same URLs, and
    match_research is unique on (match_id, kind, source_url) - so refresh the
    row rather than letting the duplicate abort the whole fixture."""
    stored = 0
    for f in result.findings:
        conn.execute(
            "INSERT INTO match_research (match_id, kind, title, content, source_provider, source_url) "
            "VALUES (?,?,?,?,?,?) "
            "ON CONFLICT(match_id, kind, source_url) DO UPDATE SET "
            "title=excluded.title, content=excluded.content, "
            "source_provider=excluded.source_provider, fetched_at=datetime('now')",
            (match_id, f.kind, f.title, f.content, f.source_provider, f.source_url),
        )
        stored += 1
    conn.commit()
    return stored


def _squad_names(conn, match_row) -> list[str]:
    rows = conn.execute(
        "SELECT name FROM players WHERE team_id IN (?, ?) AND is_active=1",
        (match_row["home_team_id"], match_row["away_team_id"]),
    ).fetchall()
    return [r["name"] for r in rows]


def run_agents_for_match(conn, match_id: int) -> dict[str, AgentResult]:
    match_row = conn.execute(
        "SELECT m.id, m.match_date, m.home_team_id, m.away_team_id, "
        "       ht.name AS home_name, at.name AS away_name "
        "FROM matches m JOIN teams ht ON ht.id=m.home_team_id JOIN teams at ON at.id=m.away_team_id "
        "WHERE m.id=?",
        (match_id,),
    ).fetchone()
    if not match_row:
        return {}

    context = {
        "match_id": match_id,
        "match_date": match_row["match_date"],
        "home_name": match_row["home_name"],
        "away_name": match_row["away_name"],
        "home_team_id": match_row["home_team_id"],
        "away_team_id": match_row["away_team_id"],
        "player_names": _squad_names(conn, match_row),
    }
    # Release SQLite's read lock before any network work. Agents spend seconds
    # in search/news calls, and holding the connection across that starves the
    # scheduler, which shares this database - it produced a real "database is
    # locked" failure on the first multi-fixture run. Same lesson as the
    # per-row commits in corners/odds ingestion.
    conn.commit()

    results: dict[str, AgentResult] = {}
    for agent in AGENTS:
        try:
            if not agent.should_run(context):
                results[agent.name] = AgentResult(agent=agent.name, ok=False, reason="not applicable")
                continue
            result = agent.run(context)
            if result.ok and result.findings:
                _store_findings(conn, match_id, result)
            results[agent.name] = result
        except Exception as e:
            logger.warning(f"agent {agent.name} failed for match {match_id}: {e}")
            results[agent.name] = AgentResult(agent=agent.name, ok=False, reason=str(e))
    return results


def _already_has(conn, match_id: int, kind: str, ttl_hours: int) -> bool:
    row = conn.execute(
        "SELECT 1 FROM match_research WHERE match_id=? AND kind=? "
        "AND fetched_at >= datetime('now', ?) LIMIT 1",
        (match_id, kind, f"-{ttl_hours} hours"),
    ).fetchone()
    return row is not None


def run_agents_for_upcoming(hours_ahead: int = 72, max_fixtures: int = 15, ttl_hours: int = 20) -> dict:
    """Fixtures where we hold a squad come first, then closest kickoff.

    Ordering by kickoff alone spent the whole budget on whichever obscure
    fixture happened to be next - a Finnish third-tier game and two U19
    matches, in the first live run. Nothing useful came back: those teams have
    no squad on file, so no availability could be attached to anyone, and the
    searches surfaced unrelated fixtures. A team we hold players for is a team
    whose lineup news can actually change a prediction.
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
            if _already_has(conn, m["id"], "lineup", ttl_hours):
                continue
            results = run_agents_for_match(conn, m["id"])
            processed += 1
            label = f"{m['home_name']} vs {m['away_name']}"
            summary[label] = ", ".join(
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
