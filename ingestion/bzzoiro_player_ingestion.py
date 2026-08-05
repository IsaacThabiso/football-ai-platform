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

Stats are stored BOTH per match and as a season aggregate.

The aggregate alone was the original design, on the reasoning that Bzzoiro's
stat rows carry an `event_id` but no date, so a per-match row could not be
placed in time. That reasoning was wrong: `match_provider_map` holds 69,699
Bzzoiro event ids, and a match carries its own date - so the event id resolves
to a date through a table we already maintain. Measured on the first player
tried, 39 of 39 event ids resolved.

The distinction matters more than it sounds. An aggregate is a single number
covering a player's whole recorded history, so:

  - It cannot be computed "as of" a date, which makes it leakage. A rate that
    includes goals scored AFTER the match being predicted is not a forecast.
    `features/player_features.py` filters per-match rows on `match_date <
    before_date` and cannot filter an aggregate at all.
  - It cannot express form. Three goals last month and three goals two years
    ago are the same number.
  - It cannot be used to grade a prediction. `player_goal_predictions` sat at
    393 rows with 0 graded, because nothing recorded who actually scored in a
    specific match.

The aggregate is still written, as the fallback for players whose events we do
not hold.
"""

import json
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


def _resolve_event_ids(conn, event_ids: list[str]) -> dict[str, int]:
    """Bzzoiro event id -> our match id, for the events we actually hold.

    Looked up in one query rather than per row: a player returns up to 50 stat
    rows and a team has ~40 players, so the per-row version would be 2,000
    queries per team.
    """
    if not event_ids:
        return {}
    marks = ",".join("?" * len(event_ids))
    return {
        str(r["provider_match_id"]): r["match_id"]
        for r in conn.execute(
            f"SELECT provider_match_id, match_id FROM match_provider_map "
            f"WHERE provider_name='bzzoiro' AND provider_match_id IN ({marks})",
            event_ids,
        )
    }


def store_player_match_rows(conn, player_id: int, team_id: int, stat_rows: list[dict]) -> int:
    """Write one row per appearance we can place against a match we hold.

    Rows whose event id is not in `match_provider_map` are skipped rather than
    guessed at - an appearance we cannot date is exactly the leakage risk this
    table exists to avoid, and it still counts toward the season aggregate.
    """
    event_ids = [str(s["event_id"]) for s in stat_rows if s.get("event_id") is not None]
    resolved = _resolve_event_ids(conn, event_ids)
    if not resolved:
        return 0

    written = 0
    for s in stat_rows:
        match_id = resolved.get(str(s.get("event_id")))
        if match_id is None:
            continue
        minutes = s.get("minutes_played")
        if minutes is None:
            continue
        conn.execute(
            "INSERT INTO player_match_stats (player_id, match_id, team_id, minutes_played, goals, "
            "assists, started, position, source_provider, expected_goals, shots_on_target, "
            "total_shots, big_chance_missed) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(player_id, match_id) DO UPDATE SET "
            "minutes_played=excluded.minutes_played, goals=excluded.goals, assists=excluded.assists, "
            "expected_goals=excluded.expected_goals, shots_on_target=excluded.shots_on_target, "
            "total_shots=excluded.total_shots, big_chance_missed=excluded.big_chance_missed",
            (player_id, match_id, team_id, int(minutes), int(s.get("goals") or 0),
             int(s.get("goal_assist") or 0),
             # Bzzoiro has no "substitute" flag; a full-length appearance is the
             # closest available proxy and is only used as a feature, never as a
             # claim about the teamsheet.
             int(int(minutes) >= 90),
             None, "bzzoiro",
             s.get("expected_goals"), s.get("shots_on_target"),
             s.get("total_shots"), s.get("big_chance_missed")),
        )
        written += 1
    conn.commit()
    return written


def ingest_players_for_team(conn, team_id: int, provider_team_id: str, league_id: int | None) -> dict:
    """Squad + aggregated scoring rate for one team."""
    season = _current_season_label()
    r = call_specific("bzzoiro", "squads", team_id=provider_team_id)
    if not r.ok or not r.data:
        return {"players": 0, "rated": 0, "reason": r.reason if not r.ok else "empty squad"}

    added = rated = match_rows = 0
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

        # Per-match rows first, so the model has a dated, leakage-free history
        # even for a player whose total minutes fall below the aggregate gate.
        match_rows += store_player_match_rows(conn, player_id, team_id, stats_r.data)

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

    return {"players": added, "rated": rated, "match_rows": match_rows}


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
                results[team["name"]] = (
                    f"{out['players']} players, {out['rated']} with a rate, "
                    f"{out.get('match_rows', 0)} match rows")
            except Exception as e:
                logger.warning(f"bzzoiro player ingestion failed for {team['name']}: {e}")
                results[team["name"]] = f"failed: {e}"
    finally:
        conn.close()
    return results


def backfill_match_rows(max_players: int = 200) -> dict:
    """Per-match history for players who only ever got the season aggregate.

    Needed because ingest_players_for_upcoming_teams() skips any team that
    already has aggregate rows, so the players ingested under the
    aggregate-only design would never acquire a dated history on their own.

    One request per player and no squad call, so it is cheaper per player than
    a full team pass.

    Players we have already bet on go first. An ungraded prediction on a
    finished match is the one case where the data is worth more than a rate: it
    is the only thing that can tell us whether the model was right, and until it
    lands /accuracy has nothing to say about goalscorers at all. After that,
    whoever plays soonest - a dated history only earns its request for a fixture
    we are about to predict.
    """
    conn = get_connection()
    done = rows = 0
    try:
        players = conn.execute(
            """
            SELECT p.id, p.team_id, p.external_ids,
                   MIN(CASE WHEN pgp.id IS NOT NULL THEN 0 ELSE 1 END) AS not_predicted,
                   MIN(m.match_date) AS next_match
            FROM players p
            JOIN player_season_stats s ON s.player_id = p.id AND s.source_provider = 'bzzoiro'
            LEFT JOIN matches m ON (m.home_team_id = p.team_id OR m.away_team_id = p.team_id)
                               AND m.status = 'SCHEDULED'
            LEFT JOIN player_goal_predictions pgp ON pgp.player_id = p.id
                               AND pgp.settled_at IS NULL
                               AND pgp.match_id IN (SELECT id FROM matches WHERE status='FINISHED')
            WHERE p.external_ids LIKE '%bzzoiro%'
              AND NOT EXISTS (SELECT 1 FROM player_match_stats pms WHERE pms.player_id = p.id)
            GROUP BY p.id
            HAVING next_match IS NOT NULL OR not_predicted = 0
            ORDER BY not_predicted ASC, next_match ASC
            LIMIT ?
            """,
            (max_players,),
        ).fetchall()

        for p in players:
            try:
                provider_id = json.loads(p["external_ids"] or "{}").get("bzzoiro")
            except (ValueError, TypeError):
                continue
            if not provider_id:
                continue
            r = call_specific("bzzoiro", "player_stats", player_id=provider_id)
            if not r.ok or not r.data:
                continue
            rows += store_player_match_rows(conn, p["id"], p["team_id"], r.data)
            done += 1
    finally:
        conn.close()
    return {"players": done, "match_rows": rows}


if __name__ == "__main__":
    import ingestion.providers  # noqa: F401
    for k, v in ingest_players_for_upcoming_teams(max_teams=3).items():
        print(f"{k}: {v}")
