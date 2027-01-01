"""Season scoring aggregates from football-data.org's /scorers endpoint.

This is the answer to a concrete bottleneck: the goalscorer model needs a
scoring RATE, and the only per-match source (API-Football's
player_match_stats) is capped at 100 calls/day per key and was being fully
consumed before it could supply anything. football-data.org publishes goals
and appearances per competition at 10/minute with no daily cap.

Deliberately NOT sourced from web search or an LLM. Goals feed straight into
the Poisson lambda, so they are a probability-bearing number, and CLAUDE.md's
hard rule is that an LLM may only phrase such a number, never supply one. A
hallucinated goal count becomes a confident wrong probability - the same class
of failure as the calibration bug this codebase already had. Search remains
the right source for the OTHER half of the model (who is fit and starting,
which drives expected_minutes), and that runs through research_ingestion.py.
"""

import logging
from datetime import date

from core.db import get_connection
from core.orchestrator import call_specific
from ingestion.common import normalize

logger = logging.getLogger(__name__)


def _current_season_label() -> str:
    today = date.today()
    return str(today.year if today.month >= 7 else today.year - 1)


def _resolve_player(conn, name: str, team_id: int | None, provider_player_id, position: str | None) -> int | None:
    """Find or create the player. Scoped to the team when we know it, so two
    players sharing a name at different clubs stay distinct."""
    if not name:
        return None
    norm = normalize(name)
    if team_id is not None:
        row = conn.execute(
            "SELECT id FROM players WHERE team_id=? AND normalized_name=?", (team_id, norm)
        ).fetchone()
        if row:
            return row["id"]
    cur = conn.execute(
        "INSERT INTO players (name, normalized_name, team_id, position, source_provider, external_ids) "
        "VALUES (?,?,?,?,?,?)",
        (name, norm, team_id, position, "football_data_org",
         f'{{"football_data_org": "{provider_player_id}"}}' if provider_player_id else None),
    )
    return cur.lastrowid


def ingest_top_scorers_for_mapped_competitions(limit_per_competition: int = 50) -> dict:
    """Pull season scorer tables for every competition mapped to a league.

    Only stores a row when the scorer's club resolves to a team we already
    hold - an unresolvable club would otherwise attach a player to nothing and
    the rate could never be joined back to a fixture.
    """
    season = _current_season_label()
    conn = get_connection()
    results: dict[str, int] = {}
    try:
        mappings = conn.execute(
            "SELECT lpm.provider_league_id, lpm.league_id, l.display_name "
            "FROM league_provider_map lpm JOIN leagues l ON l.id = lpm.league_id "
            "WHERE lpm.provider_name = 'football_data_org'"
        ).fetchall()

        for m in mappings:
            r = call_specific(
                "football_data_org", "top_scorers",
                competition=m["provider_league_id"], limit=limit_per_competition,
            )
            if not r.ok or not r.data:
                # Out-of-season competitions legitimately return nothing.
                continue

            stored = 0
            for entry in r.data:
                player = entry.get("player") or {}
                club = entry.get("team") or {}
                goals, played = entry.get("goals"), entry.get("playedMatches")
                if goals is None or not played:
                    continue

                team_row = conn.execute(
                    "SELECT team_id FROM team_provider_map "
                    "WHERE provider_name='football_data_org' AND provider_team_id=?",
                    (str(club.get("id")),),
                ).fetchone()
                if not team_row:
                    continue
                team_id = team_row["team_id"]

                player_id = _resolve_player(
                    conn, player.get("name"), team_id, player.get("id"), player.get("section")
                )
                if player_id is None:
                    continue

                conn.execute(
                    "INSERT INTO player_season_stats (player_id, team_id, league_id, season, goals, "
                    "assists, penalties, played_matches, source_provider) VALUES (?,?,?,?,?,?,?,?,?) "
                    "ON CONFLICT(player_id, league_id, season, source_provider) DO UPDATE SET "
                    "goals=excluded.goals, assists=excluded.assists, penalties=excluded.penalties, "
                    "played_matches=excluded.played_matches, fetched_at=datetime('now')",
                    (player_id, team_id, m["league_id"], season, goals, entry.get("assists"),
                     entry.get("penalties"), played, "football_data_org"),
                )
                stored += 1
            conn.commit()
            if stored:
                results[m["display_name"]] = stored
    finally:
        conn.close()
    return results


if __name__ == "__main__":
    import ingestion.providers  # noqa: F401
    print(ingest_top_scorers_for_mapped_competitions())
