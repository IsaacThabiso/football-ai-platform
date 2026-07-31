"""Gathers the real-world context an LLM needs to reason about a fixture.

Split of responsibilities, deliberately:

  * Facts we already hold come from our OWN database - each side's last N
    results and the current league table. We store 17,789 finished matches, so
    this is more reliable than any search snippet and costs no API quota.
  * Search and news APIs are used ONLY for what no stats feed gives us:
    injuries, suspensions, expected lineups, and player-form commentary.

Everything retrieved is written to match_research with its provider and URL
attached. Per CLAUDE.md, search-sourced claims must stay distinguishable from
verified data and must never be silently folded into a probability - they are
context for the narrative and for the clearly-labelled AI scouting section,
nothing more.

Quota discipline: this runs across every upcoming fixture, so it is
incremental by design. A fixture whose research is younger than
RESEARCH_TTL_HOURS is skipped entirely without touching an API, and each run
is capped by `max_fixtures`. Calls go through the generic call() chain, so
exa -> tavily -> serpstack (and currentsapi -> newsdata_io for news) provide
real fallback when one provider is rate-limited.
"""

import logging

from core.db import get_connection
from core.orchestrator import call

logger = logging.getLogger(__name__)

RESEARCH_TTL_HOURS = 20
RECENT_FORM_MATCHES = 5
MAX_SNIPPETS_PER_QUERY = 4
# Keep stored snippets short - they are prompt fuel, not an archive, and an
# unbounded blob would blow the LLM's context window for no benefit.
MAX_SNIPPET_CHARS = 600


def _search_snippets(query: str) -> list[dict]:
    """Web results via the generic capability chain, normalized to a common
    shape. Providers disagree on field names (exa: text/title/id, tavily:
    content/title/url, serpstack: snippet/title/url), so each is read for the
    keys it actually returns rather than assuming one schema."""
    r = call("web_search", query=query)
    if not r.ok or not r.data:
        return []
    out = []
    for item in (r.data or [])[:MAX_SNIPPETS_PER_QUERY]:
        if not isinstance(item, dict):
            continue
        body = item.get("text") or item.get("content") or item.get("snippet") or item.get("description") or ""
        url = item.get("url") or item.get("id") or item.get("link")
        title = item.get("title")
        if not body and not title:
            continue
        out.append({
            "title": (title or "")[:300],
            "content": str(body)[:MAX_SNIPPET_CHARS],
            "url": url,
            "provider": r.provider,
        })
    return out


def _news_snippets(query: str) -> list[dict]:
    r = call("news", query=query)
    if not r.ok or not r.data:
        return []
    out = []
    for item in (r.data or [])[:MAX_SNIPPETS_PER_QUERY]:
        if not isinstance(item, dict):
            continue
        body = item.get("description") or item.get("content") or item.get("summary") or ""
        out.append({
            "title": (item.get("title") or "")[:300],
            "content": str(body)[:MAX_SNIPPET_CHARS],
            "url": item.get("url") or item.get("link"),
            "provider": r.provider,
            # News providers usually date their articles; search providers
            # usually don't. Passed through so the news agent can decay
            # confidence by age instead of treating a week-old injury note the
            # same as this morning's. Providers disagree on the field name.
            "published": (
                item.get("published") or item.get("publishedAt")
                or item.get("pubDate") or item.get("published_date")
            ),
        })
    return out


def recent_form(conn, team_id: int, before_date: str, limit: int = RECENT_FORM_MATCHES) -> list[dict]:
    """Last `limit` finished matches for a team, newest first - from our own
    data, so it is exact rather than whatever a search engine summarized."""
    rows = conn.execute(
        "SELECT m.match_date, m.home_team_id, m.away_team_id, m.home_score, m.away_score, "
        "       ht.name AS home_name, at.name AS away_name "
        "FROM matches m JOIN teams ht ON ht.id=m.home_team_id JOIN teams at ON at.id=m.away_team_id "
        "WHERE m.status='FINISHED' AND m.home_score IS NOT NULL AND m.match_date < ? "
        "  AND (m.home_team_id=? OR m.away_team_id=?) "
        "ORDER BY m.match_date DESC LIMIT ?",
        (before_date, team_id, team_id, limit),
    ).fetchall()

    out = []
    for r in rows:
        is_home = r["home_team_id"] == team_id
        scored = r["home_score"] if is_home else r["away_score"]
        conceded = r["away_score"] if is_home else r["home_score"]
        out.append({
            "date": (r["match_date"] or "")[:10],
            "opponent": r["away_name"] if is_home else r["home_name"],
            "home_or_away": "H" if is_home else "A",
            "scored": scored,
            "conceded": conceded,
            "result": "W" if scored > conceded else ("D" if scored == conceded else "L"),
        })
    return out


def league_table_position(conn, team_id: int, league_id: int) -> dict | None:
    """Most recent standings row for this team, or None if the league has no
    table ingested yet (most don't - see the standings coverage gap)."""
    row = conn.execute(
        "SELECT rank, played, won, drawn, lost, goals_for, goals_against, points, form, snapshot_date "
        "FROM standings WHERE team_id=? AND league_id=? ORDER BY snapshot_date DESC LIMIT 1",
        (team_id, league_id),
    ).fetchone()
    return dict(row) if row else None


def _store(conn, match_id: int, kind: str, snippets: list[dict]) -> int:
    stored = 0
    for s in snippets:
        if not s.get("content") and not s.get("title"):
            continue
        conn.execute(
            "INSERT INTO match_research (match_id, kind, title, content, source_provider, source_url) "
            "VALUES (?,?,?,?,?,?) ON CONFLICT(match_id, kind, source_url) DO UPDATE SET "
            "title=excluded.title, content=excluded.content, "
            "source_provider=excluded.source_provider, fetched_at=datetime('now')",
            (match_id, kind, s.get("title"), s.get("content") or s.get("title"), s["provider"], s.get("url")),
        )
        stored += 1
    return stored


def _has_fresh_research(conn, match_id: int) -> bool:
    row = conn.execute(
        "SELECT 1 FROM match_research WHERE match_id=? "
        "AND fetched_at >= datetime('now', ?) LIMIT 1",
        (match_id, f"-{RESEARCH_TTL_HOURS} hours"),
    ).fetchone()
    return row is not None


def research_match(conn, match_id: int, home_name: str, away_name: str) -> int:
    """Retrieve and store context for one fixture. Two targeted queries rather
    than a broad one: a generic '<home> vs <away>' search returns preview
    listicles, while naming the intent surfaces the actual team-news pages."""
    fixture = f"{home_name} vs {away_name}"
    queries = [
        ("team_news", lambda: _search_snippets(f"{fixture} team news injuries suspensions expected lineup")),
        ("player_ratings", lambda: _search_snippets(f"{home_name} {away_name} key players form goalscorers player ratings")),
        ("headlines", lambda: _news_snippets(fixture)),
    ]

    stored = 0
    for kind, fetch in queries:
        # Fetch BEFORE opening any write, then commit immediately after
        # storing. Doing `_store(...)` and only committing at the end holds a
        # RESERVED lock across the *next* query's network calls - and every
        # provider call writes its own api_usage_log row on a separate
        # connection, so that connection then collides with this one and the
        # whole run dies with "database is locked". Same failure mode already
        # fixed once in corners_ingestion and once in odds_ingestion.
        snippets = fetch()
        stored += _store(conn, match_id, kind, snippets)
        conn.commit()
    return stored


def ingest_research_for_upcoming(days_ahead: int = 3, max_fixtures: int = 25) -> dict:
    """Research upcoming fixtures, newest kickoff first, skipping any already
    covered inside the TTL. `max_fixtures` bounds a single run so this can't
    drain the search quota in one pass."""
    conn = get_connection()
    results = {"considered": 0, "researched": 0, "skipped_fresh": 0, "snippets": 0}
    try:
        matches = conn.execute(
            "SELECT m.id, ht.name AS home_name, at.name AS away_name "
            "FROM matches m JOIN teams ht ON ht.id=m.home_team_id JOIN teams at ON at.id=m.away_team_id "
            "WHERE m.status='SCHEDULED' AND date(m.match_date) BETWEEN date('now') AND date('now', ?) "
            "ORDER BY m.match_date ASC",
            (f"+{days_ahead} days",),
        ).fetchall()

        for match in matches:
            results["considered"] += 1
            if results["researched"] >= max_fixtures:
                break
            if _has_fresh_research(conn, match["id"]):
                results["skipped_fresh"] += 1
                continue
            try:
                results["snippets"] += research_match(conn, match["id"], match["home_name"], match["away_name"])
                results["researched"] += 1
            except Exception as e:
                logger.warning(f"research failed for match {match['id']}: {e}")
    finally:
        conn.close()
    return results


if __name__ == "__main__":
    import ingestion.providers  # noqa: F401 - registers adapters

    logging.basicConfig(level=logging.INFO)
    print(ingest_research_for_upcoming(max_fixtures=3))
