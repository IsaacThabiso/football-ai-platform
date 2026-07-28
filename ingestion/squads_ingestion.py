"""Squad ingestion - feeds the anytime-goalscorer model. Structured-first
fallback chain: API-Football (real player IDs, usable for stats) -> TheSportsDB
rosters -> web search (last resort, name-only, cannot feed the statistical
model - see models/goalscorer_model.py for how that distinction is surfaced).
"""

import logging
import re

from core.db import get_connection
from core.orchestrator import call_specific
from ingestion.common import normalize

logger = logging.getLogger(__name__)

NAME_RE = re.compile(r"(?:^|\n)\s*(?:\d+\.\s*)?([A-Z][a-z]+(?:\s[A-Z][a-z]+)+)")


def _upsert_player(conn, name: str, team_id: int, position: str | None, source_provider: str,
                    provider_player_id: str | None = None, dob: str | None = None, nationality: str | None = None) -> int:
    norm = normalize(name)
    row = conn.execute(
        "SELECT id FROM players WHERE team_id=? AND normalized_name=?", (team_id, norm)
    ).fetchone()
    if row:
        conn.execute(
            "UPDATE players SET position=COALESCE(?, position), updated_at=datetime('now') WHERE id=?",
            (position, row["id"]),
        )
        return row["id"]
    cur = conn.execute(
        "INSERT INTO players (name, normalized_name, team_id, position, date_of_birth, nationality, "
        "source_provider, external_ids) VALUES (?,?,?,?,?,?,?,?)",
        (name, norm, team_id, position, dob, nationality, source_provider,
         f'{{"{source_provider}": "{provider_player_id}"}}' if provider_player_id else None),
    )
    return cur.lastrowid


def ingest_squad_for_team(conn, team_id: int, team_name: str) -> tuple[int, str]:
    """Returns (players_added, source_confidence) - source_confidence is one of
    'structured' (has stats-ready player IDs) or 'search_only' (names only, no
    stats history - the goalscorer model cannot use these)."""
    af_map = conn.execute(
        "SELECT provider_team_id FROM team_provider_map WHERE team_id=? AND provider_name='api_football'", (team_id,)
    ).fetchone()
    if af_map:
        r = call_specific("api_football", "squads", team_id=af_map["provider_team_id"])
        if r.ok and r.data:
            count = 0
            for entry in r.data:
                for p in entry.get("players", []):
                    _upsert_player(conn, p.get("name", "Unknown"), team_id, p.get("position"), "api_football", p.get("id"))
                    count += 1
            if count:
                conn.commit()
                return count, "structured"

    tsdb_map = conn.execute(
        "SELECT provider_team_id FROM team_provider_map WHERE team_id=? AND provider_name='thesportsdb'", (team_id,)
    ).fetchone()
    if tsdb_map:
        r = call_specific("thesportsdb", "squads", team_id=tsdb_map["provider_team_id"])
        if r.ok and r.data:
            count = 0
            for p in r.data:
                _upsert_player(
                    conn, p.get("strPlayer", "Unknown"), team_id, p.get("strPosition"), "thesportsdb",
                    p.get("idPlayer"), p.get("dateBorn"), p.get("strNationality"),
                )
                count += 1
            if count:
                conn.commit()
                return count, "structured"

    r = call_specific("exa", "web_search", query=f"{team_name} squad list current players")
    if r.ok and r.data:
        text = "\n".join(item.get("text", "") or item.get("title", "") for item in r.data if isinstance(item, dict))
        names = list(dict.fromkeys(NAME_RE.findall(text)))[:30]
        for name in names:
            _upsert_player(conn, name, team_id, None, "web_search")
        if names:
            conn.commit()
            return len(names), "search_only"

    return 0, "none"


def ingest_squads_for_upcoming_teams(hours_ahead: int = 48) -> dict:
    conn = get_connection()
    results = {}
    try:
        teams = conn.execute(
            """
            SELECT DISTINCT t.id, t.name FROM teams t
            JOIN matches m ON m.home_team_id = t.id OR m.away_team_id = t.id
            JOIN leagues l ON l.id = m.league_id
            WHERE l.tier <= 2 AND m.status = 'SCHEDULED'
              AND datetime(m.match_date) BETWEEN datetime('now') AND datetime('now', ?)
            """,
            (f"+{hours_ahead} hours",),
        ).fetchall()
        for team in teams:
            try:
                count, confidence = ingest_squad_for_team(conn, team["id"], team["name"])
                results[team["name"]] = f"{count} players ({confidence})"
            except Exception as e:
                logger.warning(f"Squad ingestion failed for {team['name']}: {e}")
    finally:
        conn.close()
    return results


if __name__ == "__main__":
    import ingestion.providers  # noqa: F401
    print(ingest_squads_for_upcoming_teams())
