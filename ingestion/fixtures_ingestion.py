"""Fixture ingestion - date-scoped queries (one call covers every league a
provider knows about) rather than per-league queries, per the plan's quota
arithmetic. Each provider's raw response shape is normalized to a common dict
before being handed to ingestion.common.upsert_match.
"""

import logging
from datetime import date, timedelta

from core.db import get_connection
from core.orchestrator import call_specific
from ingestion.common import resolve_league, resolve_team, upsert_match

logger = logging.getLogger(__name__)

STATUS_MAP = {
    # Normalize each provider's own status vocabulary to ours.
    "NS": "SCHEDULED", "TBD": "SCHEDULED", "SCHEDULED": "SCHEDULED", "TIMED": "SCHEDULED",
    "1H": "LIVE", "2H": "LIVE", "HT": "LIVE", "LIVE": "LIVE", "ET": "LIVE", "IN_PLAY": "LIVE", "PAUSED": "LIVE",
    "FT": "FINISHED", "AET": "FINISHED", "PEN": "FINISHED", "FINISHED": "FINISHED",
    "PST": "POSTPONED", "POSTPONED": "POSTPONED", "CANC": "CANCELLED", "CANCELLED": "CANCELLED",
    "ABD": "CANCELLED", "SUSP": "POSTPONED",
}


def _norm_status(raw: str | None) -> str:
    return STATUS_MAP.get((raw or "").upper(), "SCHEDULED")


def _ingest_normalized(conn, items: list[dict], provider_name: str) -> int:
    count = 0
    for item in items:
        try:
            league_id = resolve_league(
                conn, item.get("league_country"), item["league_name"], provider_name, item.get("league_provider_id")
            )
            home_id = resolve_team(conn, item["home_name"], league_id, provider_name, item.get("home_provider_id"))
            away_id = resolve_team(conn, item["away_name"], league_id, provider_name, item.get("away_provider_id"))
            upsert_match(
                conn, league_id, home_id, away_id, item["match_date"], _norm_status(item.get("status")),
                provider_name, item["provider_match_id"], season=item.get("season"),
                home_score=item.get("home_score"), away_score=item.get("away_score"),
                home_score_ht=item.get("home_score_ht"), away_score_ht=item.get("away_score_ht"),
            )
            count += 1
        except Exception as e:
            logger.warning(f"{provider_name} fixture normalize/upsert failed for item {item.get('provider_match_id')}: {e}")
    conn.commit()
    return count


def _normalize_api_football(raw: list[dict]) -> list[dict]:
    out = []
    for fx in raw:
        fixture, league, teams, goals = fx.get("fixture", {}), fx.get("league", {}), fx.get("teams", {}), fx.get("goals", {})
        if not fixture.get("id") or not teams.get("home") or not teams.get("away"):
            continue
        out.append({
            "provider_match_id": fixture["id"],
            "match_date": fixture.get("date"),
            "status": (fixture.get("status") or {}).get("short"),
            "league_name": league.get("name", "Unknown"),
            "league_country": league.get("country"),
            "league_provider_id": league.get("id"),
            "season": str(league.get("season", "")),
            "home_name": teams["home"].get("name", "Unknown"),
            "home_provider_id": teams["home"].get("id"),
            "away_name": teams["away"].get("name", "Unknown"),
            "away_provider_id": teams["away"].get("id"),
            "home_score": goals.get("home"),
            "away_score": goals.get("away"),
        })
    return out


def _normalize_football_data_org(raw: list[dict]) -> list[dict]:
    out = []
    for m in raw:
        home, away = m.get("homeTeam", {}), m.get("awayTeam", {})
        competition, area = m.get("competition", {}), m.get("area", {})
        score = (m.get("score") or {}).get("fullTime", {}) or {}
        ht = (m.get("score") or {}).get("halfTime", {}) or {}
        if not m.get("id") or not home.get("id") or not away.get("id"):
            continue
        out.append({
            "provider_match_id": m["id"],
            "match_date": m.get("utcDate"),
            "status": m.get("status"),
            "league_name": competition.get("name", "Unknown"),
            "league_country": area.get("name"),
            "league_provider_id": competition.get("id"),
            "season": str((m.get("season") or {}).get("id", "")),
            "home_name": home.get("name", "Unknown"),
            "home_provider_id": home.get("id"),
            "away_name": away.get("name", "Unknown"),
            "away_provider_id": away.get("id"),
            "home_score": score.get("home"),
            "away_score": score.get("away"),
            "home_score_ht": ht.get("home"),
            "away_score_ht": ht.get("away"),
        })
    return out


def _normalize_openligadb(raw: list[dict], league_code: str, season: str) -> list[dict]:
    out = []
    for m in raw:
        team1, team2 = m.get("team1", {}), m.get("team2", {})
        if not m.get("matchID") or not team1.get("teamId") or not team2.get("teamId"):
            continue
        results = m.get("matchResults") or []
        final = next((r for r in results if "endergebnis" in (r.get("resultName") or "").lower()), None)
        out.append({
            "provider_match_id": m["matchID"],
            "match_date": m.get("matchDateTimeUTC") or m.get("matchDateTime"),
            "status": "FINISHED" if m.get("matchIsFinished") else "SCHEDULED",
            "league_name": m.get("leagueName", league_code),
            "league_country": "Germany",
            "league_provider_id": m.get("leagueShortcut", league_code),
            "season": season,
            "home_name": team1.get("teamName", "Unknown"),
            "home_provider_id": team1.get("teamId"),
            "away_name": team2.get("teamName", "Unknown"),
            "away_provider_id": team2.get("teamId"),
            "home_score": final.get("pointsTeam1") if final else None,
            "away_score": final.get("pointsTeam2") if final else None,
        })
    return out


def _normalize_bzzoiro(raw: list[dict]) -> list[dict]:
    # Field names are a best-effort guess pending live verification against a
    # real Bzzoiro response - defensive .get() fallbacks throughout.
    out = []
    for ev in raw:
        home = ev.get("home_team") or ev.get("home") or {}
        away = ev.get("away_team") or ev.get("away") or {}
        league = ev.get("league") or {}
        event_id = ev.get("id") or ev.get("event_id")
        if not event_id or not home or not away:
            continue
        out.append({
            "provider_match_id": event_id,
            "match_date": ev.get("start_time") or ev.get("date_from") or ev.get("kickoff"),
            "status": ev.get("status"),
            "league_name": league.get("name") if isinstance(league, dict) else str(league or "Unknown"),
            "league_country": league.get("country") if isinstance(league, dict) else None,
            "league_provider_id": league.get("id") if isinstance(league, dict) else None,
            "home_name": home.get("name") if isinstance(home, dict) else str(home),
            "home_provider_id": home.get("id") if isinstance(home, dict) else None,
            "away_name": away.get("name") if isinstance(away, dict) else str(away),
            "away_provider_id": away.get("id") if isinstance(away, dict) else None,
            "home_score": ev.get("home_score"),
            "away_score": ev.get("away_score"),
        })
    return out


def ingest_tier1_tier2_fixtures(days_ahead: int = 6) -> dict:
    """Date-scoped fixture discovery across every league a provider knows about.

    These providers deliberately cover different, complementary slices of the
    league list, so each is queried directly every cycle via call_specific()
    rather than treated as a single fallback chain for one generic request.
    """
    conn = get_connection()
    today = date.today()
    results: dict[str, int] = {}
    try:
        r = call_specific("bzzoiro", "fixtures", date_from=today.isoformat(),
                           date_to=(today + timedelta(days=days_ahead)).isoformat())
        if r.ok:
            results["bzzoiro"] = _ingest_normalized(conn, _normalize_bzzoiro(r.data), "bzzoiro")

        for offset in range(days_ahead + 1):
            d = (today + timedelta(days=offset)).isoformat()
            r = call_specific("api_football", "fixtures", date=d)
            if r.ok:
                results["api_football"] = results.get("api_football", 0) + _ingest_normalized(
                    conn, _normalize_api_football(r.data), "api_football"
                )

        r = call_specific(
            "football_data_org", "fixtures",
            date_from=today.isoformat(), date_to=(today + timedelta(days=days_ahead)).isoformat(),
        )
        if r.ok:
            results["football_data_org"] = _ingest_normalized(conn, _normalize_football_data_org(r.data), "football_data_org")

        season = str(today.year if today.month >= 7 else today.year - 1)
        for league_code in ("DE_BUNDESLIGA", "DE_2BUNDESLIGA", "DE_3LIGA"):
            r = call_specific("openligadb", "fixtures", league_code=league_code, season=season)
            if r.ok:
                results[f"openligadb:{league_code}"] = _ingest_normalized(
                    conn, _normalize_openligadb(r.data, league_code, season), "openligadb"
                )
    finally:
        conn.close()
    return results


if __name__ == "__main__":
    import ingestion.providers  # noqa: F401 - registers adapters
    print(ingest_tier1_tier2_fixtures())
