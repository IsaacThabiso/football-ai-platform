"""Standings ingestion - feeds both the standings-mismatch scanner and the
rank-based model features. Only leagues with a confirmed provider mapping
(league_provider_map, populated by fixtures ingestion or seeded manually) can
have their standings fetched, since these endpoints need the provider's own
native league/competition ID.
"""

import logging
from datetime import date

from core.db import get_connection
from core.orchestrator import call, call_specific
from ingestion.common import resolve_team

logger = logging.getLogger(__name__)

# See fixtures_ingestion.py's identical note: empty on purpose until a
# fallback-tier provider's real standings-row shape is confirmed live.
_STANDINGS_FALLBACK_NORMALIZERS: dict[str, "callable"] = {}
_STANDINGS_PRIMARY_PROVIDERS = ("football_data_org", "api_football")


def _normalize_football_data_org_standings(raw: list[dict]) -> list[dict]:
    for group in raw:
        if group.get("type") == "TOTAL":
            return [
                {
                    "provider_team_id": row["team"]["id"], "team_name": row["team"]["name"],
                    "rank": row["position"], "played": row.get("playedGames"), "won": row.get("won"),
                    "drawn": row.get("draw"), "lost": row.get("lost"), "goals_for": row.get("goalsFor"),
                    "goals_against": row.get("goalsAgainst"), "goal_difference": row.get("goalDifference"),
                    "points": row.get("points"), "form": row.get("form"),
                }
                for row in group.get("table", [])
            ]
    return []


def _normalize_api_football_standings(raw: list[dict]) -> list[dict]:
    out = []
    for entry in raw:
        groups = ((entry.get("league") or {}).get("standings")) or []
        for group in groups:
            for row in group:
                team = row.get("team", {})
                all_stats = row.get("all", {})
                goals = all_stats.get("goals", {})
                out.append({
                    "provider_team_id": team.get("id"), "team_name": team.get("name"),
                    "rank": row.get("rank"), "played": all_stats.get("played"), "won": all_stats.get("win"),
                    "drawn": all_stats.get("draw"), "lost": all_stats.get("lose"), "goals_for": goals.get("for"),
                    "goals_against": goals.get("against"), "goal_difference": row.get("goalsDiff"),
                    "points": row.get("points"), "form": row.get("form"),
                })
    return out


def _try_standings_fallback(conn, league_id: int, season: str, snapshot_date: str) -> int:
    """No cross-reference exists yet mapping our internal league_id to any
    fallback-tier provider's own league/competition ID (sportmonks, sportsapi360,
    sportsdataio all key standings by their own catalog ID, not ours) - so
    deliberately no id/season kwargs are passed through. Any candidate whose
    fetch_standings requires one (all of them, today) safely TypeErrors and
    gets skipped rather than risk resolving the wrong league under a
    coincidentally-valid-looking internal ID.
    """
    r = call("standings", exclude=_STANDINGS_PRIMARY_PROVIDERS)
    if not r.ok:
        return 0
    normalizer = _STANDINGS_FALLBACK_NORMALIZERS.get(r.provider)
    if normalizer is None:
        logger.info(f"standings fallback: {r.provider} answered for league {league_id} but has no normalizer registered yet - skipping")
        return 0
    count = 0
    for row in normalizer(r.data):
        team_id = resolve_team(conn, row["team_name"], league_id, r.provider, row["provider_team_id"])
        _upsert_standing(conn, league_id, season, team_id, row, r.provider, snapshot_date)
        count += 1
    return count


def ingest_standings_for_league(conn, league_id: int, season: str) -> int:
    snapshot_date = date.today().isoformat()
    count = 0

    fdo_map = conn.execute(
        "SELECT provider_league_id FROM league_provider_map WHERE league_id=? AND provider_name='football_data_org'",
        (league_id,),
    ).fetchone()
    if fdo_map:
        r = call_specific("football_data_org", "standings", competition=fdo_map["provider_league_id"])
        if r.ok:
            for row in _normalize_football_data_org_standings(r.data):
                team_id = resolve_team(conn, row["team_name"], league_id, "football_data_org", row["provider_team_id"])
                _upsert_standing(conn, league_id, season, team_id, row, "football_data_org", snapshot_date)
                count += 1

    if count == 0:
        af_map = conn.execute(
            "SELECT provider_league_id FROM league_provider_map WHERE league_id=? AND provider_name='api_football'",
            (league_id,),
        ).fetchone()
        if af_map:
            # The year>=July cutoff used to compute `season` assumes every
            # league labels its season by the year it STARTS in (true for
            # most of Europe/MLS/Argentina) - but confirmed live via
            # api_football's own /leagues?search= "current" season flag that
            # J1 League (Japan) labels its current season by the year it
            # ENDS in instead (e.g. "2027" for the season underway in July
            # 2026). Rather than guess which convention a given league
            # follows, try the heuristic season first and fall back to
            # heuristic+1 - bounded to exactly one extra call - only when the
            # first attempt returns nothing.
            for candidate_season in (season, str(int(season) + 1)):
                r = call_specific("api_football", "standings", league_id=af_map["provider_league_id"], season=candidate_season)
                if r.ok:
                    rows = _normalize_api_football_standings(r.data)
                    if rows:
                        for row in rows:
                            team_id = resolve_team(conn, row["team_name"], league_id, "api_football", row["provider_team_id"])
                            _upsert_standing(conn, league_id, candidate_season, team_id, row, "api_football", snapshot_date)
                            count += 1
                        if candidate_season != season:
                            logger.info(f"league {league_id}: api_football standings needed season={candidate_season}, not the heuristic {season}")
                        break

    if count == 0:
        count += _try_standings_fallback(conn, league_id, season, snapshot_date)

    conn.execute(
        "INSERT INTO league_refresh_state (league_id, last_standings_fetch_at, coverage_status) VALUES (?, datetime('now'), ?) "
        "ON CONFLICT(league_id) DO UPDATE SET last_standings_fetch_at=datetime('now'), coverage_status=excluded.coverage_status",
        (league_id, "covered" if count else "no_data_found"),
    )
    conn.commit()
    return count


def _upsert_standing(conn, league_id, season, team_id, row, provider_name, snapshot_date):
    conn.execute(
        "INSERT INTO standings (league_id, season, team_id, rank, played, won, drawn, lost, goals_for, "
        "goals_against, goal_difference, points, form, snapshot_date, source_provider) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (league_id, season, team_id, row["rank"], row["played"], row["won"], row["drawn"], row["lost"],
         row["goals_for"], row["goals_against"], row["goal_difference"], row["points"], row["form"],
         snapshot_date, provider_name),
    )


def ingest_standings_for_tier(tier: int = 1, season: str | None = None) -> dict:
    season = season or str(date.today().year if date.today().month >= 7 else date.today().year - 1)
    conn = get_connection()
    results = {}
    try:
        leagues = conn.execute("SELECT id, display_name FROM leagues WHERE tier=? AND is_active=1", (tier,)).fetchall()
        for league in leagues:
            try:
                results[league["display_name"]] = ingest_standings_for_league(conn, league["id"], season)
            except Exception as e:
                logger.warning(f"Standings ingestion failed for {league['display_name']}: {e}")
    finally:
        conn.close()
    return results


if __name__ == "__main__":
    import ingestion.providers  # noqa: F401
    print(ingest_standings_for_tier(tier=1))
