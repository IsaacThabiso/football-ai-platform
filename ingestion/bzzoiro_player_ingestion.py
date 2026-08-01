"""Player squads and per-match statistics from Bzzoiro.

This is what makes /goalscorers possible beyond a handful of fixtures.

The goalscorer model needs a scoring RATE. Until now the only per-match source
was API-Football, capped at 100 calls/day per key and fully consumed by fixture
ingestion before it delivered a single row - `player_match_stats` sat at exactly
zero. The fallback used football-data.org's scorer tables, which cover only
competitions currently in season (three, today) and only their top scorers:
103 players in total, so 44 fixtures had a squad but just 11 had anyone with a
rate.

Bzzoiro publishes 89,799 players and full per-match statistics for them -
minutes, goals, assists, xG, rating, cards - with no stated rate limit. Real
minutes also mean the per-90 rate is exact rather than assuming a full match
per appearance, which had been understating substitutes.

Stats are aggregated per player rather than stored per match, because Bzzoiro's
stat rows carry an `event_id` but no date, and only a fraction of those events
are fixtures we hold. Aggregating sidesteps the need for a date entirely - the
rate is total goals over total minutes, which is what the model consumes.
"""

import logging

from core.db import get_connection
from core.orchestrator import call_specific
from ingestion.common import normalize

logger = logging.getLogger(__name__)

# Bzzoiro rosters include players who barely appear, and a rate from a tiny
# sample is noise dressed as signal: at 90 minutes a single goal in one game
# reads as 1.00 goals/90, which would rank a fringe player above Haaland.
# Three full matches is the minimum where the number starts meaning something.
MIN_MINUTES_FOR_RATE = 270

NON_PLAYING_POSITIONS = {"coach", "manager"}


def _current_season_label() -> str:
    from datetime import date
    today = date.today()
    return str(today.year if today.month >= 7 else today.year - 1)


def _upsert_player(conn, name: str, team_id: int, position: str | None, provider_player_id) -> int | None:
    if not name:
        return None
    norm = normalize(name)
    row = conn.execute(
        "SELECT id FROM players WHERE team_id=? AND normalized_name=?", (team_id, norm)
    ).fetchone()
    if row:
        return row["id"]
    cur = conn.execute(
        "INSERT INTO players (name, normalized_name, team_id, position, source_provider, external_ids) "
        "VALUES (?,?,?,?,?,?)",
        (name, norm, team_id, position, "bzzoiro", f'{{"bzzoiro": "{provider_player_id}"}}'),
    )
    return cur.lastrowid


def ingest_players_for_team(conn, team_id: int, provider_team_id: str, league_id: int | None) -> dict:
    """Squad + aggregated scoring rate for one team."""
    season = _current_season_label()
    r = call_specific("bzzoiro", "squads", team_id=provider_team_id)
    if not r.ok or not r.data:
        return {"players": 0, "rated": 0, "reason": r.reason if not r.ok else "empty squad"}

    added = rated = 0
    for p in r.data:
        name, position = p.get("name"), p.get("position")
        if not name or (position or "").lower() in NON_PLAYING_POSITIONS:
            continue
        player_id = _upsert_player(conn, name, team_id, position, p.get("id"))
        if player_id is None:
            continue
        added += 1
        # Commit before the network call, never across it. A team is ~40
        # players and therefore ~40 requests; holding a write transaction open
        # for that whole span locked out the scheduler and failed every team in
        # the first live run. Same lesson as corners and odds ingestion.
        conn.commit()

        stats_r = call_specific("bzzoiro", "player_stats", player_id=p["id"])
        if not stats_r.ok or not stats_r.data:
            continue

        minutes = goals = assists = appearances = 0
        for s in stats_r.data:
            mins = s.get("minutes_played")
            if not mins:
                continue
            minutes += int(mins)
            goals += int(s.get("goals") or 0)
            assists += int(s.get("goal_assist") or 0)
            appearances += 1

        if minutes < MIN_MINUTES_FOR_RATE:
            continue
        conn.execute(
            "INSERT INTO player_season_stats (player_id, team_id, league_id, season, goals, assists, "
            "penalties, played_matches, minutes_played, source_provider) VALUES (?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(player_id, league_id, season, source_provider) DO UPDATE SET "
            "goals=excluded.goals, assists=excluded.assists, played_matches=excluded.played_matches, "
            "minutes_played=excluded.minutes_played, fetched_at=datetime('now')",
            (player_id, team_id, league_id, season, goals, assists, None, appearances, minutes, "bzzoiro"),
        )
        conn.commit()
        rated += 1

    return {"players": added, "rated": rated}


def ingest_players_for_upcoming_teams(hours_ahead: int = 336, max_teams: int = 20) -> dict:
    """Teams with a fixture coming up that have a Bzzoiro mapping but no
    scoring rates yet, soonest kickoff first.

    Capped per run because a team costs one squad call plus one stats call per
    player (~40), so an unbounded pass would be thousands of requests. Bzzoiro
    states no limit, but hammering a free provider is a good way to acquire one.
    """
    conn = get_connection()
    results: dict[str, str] = {}
    try:
        teams = conn.execute(
            """
            SELECT t.id, t.name, tpm.provider_team_id, MIN(m.match_date) AS next_match,
                   MAX(m.league_id) AS league_id
            FROM teams t
            JOIN team_provider_map tpm ON tpm.team_id = t.id AND tpm.provider_name = 'bzzoiro'
            JOIN matches m ON m.home_team_id = t.id OR m.away_team_id = t.id
            WHERE m.status = 'SCHEDULED'
              AND datetime(m.match_date) BETWEEN datetime('now') AND datetime('now', ?)
              AND NOT EXISTS (
                  SELECT 1 FROM player_season_stats s
                  WHERE s.team_id = t.id AND s.source_provider = 'bzzoiro'
              )
            GROUP BY t.id
            ORDER BY next_match ASC
            LIMIT ?
            """,
            (f"+{hours_ahead} hours", max_teams),
        ).fetchall()

        for team in teams:
            try:
                out = ingest_players_for_team(conn, team["id"], team["provider_team_id"], team["league_id"])
                results[team["name"]] = f"{out['players']} players, {out['rated']} with a rate"
            except Exception as e:
                logger.warning(f"bzzoiro player ingestion failed for {team['name']}: {e}")
                results[team["name"]] = f"failed: {e}"
    finally:
        conn.close()
    return results


if __name__ == "__main__":
    import ingestion.providers  # noqa: F401
    for k, v in ingest_players_for_upcoming_teams(max_teams=3).items():
        print(f"{k}: {v}")
