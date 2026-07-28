"""Player match-stats ingestion - feeds the anytime-goalscorer Poisson model's
goals-per-90 calculation. Only meaningful for teams with a structured squad
source (API-Football), since web-search-sourced players have no provider ID
to join fixture-level stats against.
"""

import logging

from core.db import get_connection
from core.orchestrator import call_specific
from ingestion.common import normalize

logger = logging.getLogger(__name__)


def ingest_player_stats_for_match(conn, match_id: int) -> int:
    af_map = conn.execute(
        "SELECT provider_match_id FROM match_provider_map WHERE match_id=? AND provider_name='api_football'",
        (match_id,),
    ).fetchone()
    if not af_map:
        return 0

    r = call_specific("api_football", "player_match_stats", fixture_id=af_map["provider_match_id"])
    if not r.ok or not r.data:
        return 0

    match = conn.execute("SELECT home_team_id, away_team_id FROM matches WHERE id=?", (match_id,)).fetchone()
    count = 0
    for team_block in r.data:
        af_team_id = (team_block.get("team") or {}).get("id")
        team_row = conn.execute(
            "SELECT team_id FROM team_provider_map WHERE provider_name='api_football' AND provider_team_id=?",
            (str(af_team_id),),
        ).fetchone()
        team_id = team_row["team_id"] if team_row else None
        if team_id is None:
            team_id = match["home_team_id"]  # best-effort fallback, rare edge case

        for p in team_block.get("players", []):
            player_info = p.get("player", {})
            stats_list = p.get("statistics", [])
            if not stats_list:
                continue
            stats = stats_list[0]
            games, goals = stats.get("games", {}) or {}, stats.get("goals", {}) or {}
            minutes = games.get("minutes")
            if minutes is None:
                continue

            norm_name = normalize(player_info.get("name", ""))
            player_row = conn.execute(
                "SELECT id FROM players WHERE team_id=? AND normalized_name=?", (team_id, norm_name)
            ).fetchone()
            if player_row:
                player_id = player_row["id"]
            else:
                cur = conn.execute(
                    "INSERT INTO players (name, normalized_name, team_id, position, source_provider, external_ids) "
                    "VALUES (?,?,?,?,?,?)",
                    (player_info.get("name", "Unknown"), norm_name, team_id, games.get("position"),
                     "api_football", f'{{"api_football": "{player_info.get("id")}"}}'),
                )
                player_id = cur.lastrowid

            conn.execute(
                "INSERT INTO player_match_stats (player_id, match_id, team_id, minutes_played, goals, assists, "
                "started, position, source_provider) VALUES (?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(player_id, match_id) DO UPDATE SET minutes_played=excluded.minutes_played, "
                "goals=excluded.goals, assists=excluded.assists",
                (player_id, match_id, team_id, minutes, goals.get("total") or 0, goals.get("assists"),
                 int(games.get("substitute") is False), games.get("position"), "api_football"),
            )
            count += 1
    conn.commit()
    return count


def ingest_player_stats_for_recent_finished_matches(limit: int = 50) -> int:
    conn = get_connection()
    total = 0
    try:
        matches = conn.execute(
            """
            SELECT m.id FROM matches m
            JOIN match_provider_map mpm ON mpm.match_id = m.id AND mpm.provider_name = 'api_football'
            LEFT JOIN player_match_stats pms ON pms.match_id = m.id
            WHERE m.status = 'FINISHED' AND pms.id IS NULL
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        for m in matches:
            try:
                total += ingest_player_stats_for_match(conn, m["id"])
            except Exception as e:
                logger.warning(f"Player stats ingestion failed for match {m['id']}: {e}")
    finally:
        conn.close()
    return total


if __name__ == "__main__":
    import ingestion.providers  # noqa: F401
    print(ingest_player_stats_for_recent_finished_matches())
