"""Fixture ingestion - date-scoped queries (one call covers every league a
provider knows about) rather than per-league queries, per the plan's quota
arithmetic. Each provider's raw response shape is normalized to a common dict
before being handed to ingestion.common.upsert_match.
"""

import logging
from datetime import date, timedelta

from core.db import get_connection
from core.orchestrator import call, call_specific
from core.provider_registry import registry
from core.quota_tracker import usage_fraction
from ingestion.common import PlaceholderTeam, resolve_league, resolve_team, upsert_match

logger = logging.getLogger(__name__)

# Share of API-Football's daily budget that fixture sweeps may consume. The
# remainder is held back for player_match_stats, injuries and lineups, which
# no other configured provider can serve.
API_FOOTBALL_FIXTURES_BUDGET = 0.5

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
    skipped_placeholders = 0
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
        except PlaceholderTeam as e:
            # Expected, not broken. A provider publishes the bracket before the
            # ties are decided ("Winner Match 16 vs Winner Match 14"), and the
            # right response is to wait for the real names rather than to store
            # a fixture nobody can be credited with. Logged at info so it does
            # not read as a fault in the alert-shaped WARNING stream.
            skipped_placeholders += 1
            logger.info(f"{provider_name}: skipping undecided tie - {e}")
        except Exception as e:
            logger.warning(f"{provider_name} fixture normalize/upsert failed for item {item.get('provider_match_id')}: {e}")
    conn.commit()
    if skipped_placeholders:
        logger.info(f"{provider_name}: {skipped_placeholders} undecided tie(s) skipped")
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


def _bzzoiro_league_catalog() -> dict[int, dict]:
    """provider_league_id -> {name, country}, fetched fresh per ingestion run.

    Deliberately does NOT default an unknown id to "Unknown" - resolve_league()
    permanently pins the first mapping it sees for a given provider_league_id,
    so a wrong guess here would corrupt league_provider_map, not just this run.
    """
    r = call_specific("bzzoiro", "leagues", limit=200)
    if not r.ok or not r.data:
        return {}
    results = r.data if isinstance(r.data, list) else r.data.get("results", [])
    return {
        lg["id"]: {"name": lg.get("name") or "Unknown", "country": lg.get("country")}
        for lg in results if lg.get("id") is not None
    }


def _normalize_bzzoiro(raw: list[dict], league_catalog: dict[int, dict] | None = None) -> list[dict]:
    # Confirmed against a real live Bzzoiro response (event id 5153, MLS):
    # flat home_team/away_team strings + home_team_id/away_team_id, event_date,
    # status ("finished"/"notstarted"/...), a flat league_id integer (NOT a
    # nested league object), home_score/away_score/home_score_ht/away_score_ht.
    catalog = league_catalog if league_catalog is not None else _bzzoiro_league_catalog()
    out = []
    for ev in raw:
        event_id = ev.get("id")
        home_name, away_name = ev.get("home_team"), ev.get("away_team")
        if not event_id or not home_name or not away_name:
            continue
        league = catalog.get(ev.get("league_id"))
        if league is None:
            # Unknown league id - skip rather than bucket into a fake "Unknown"
            # league that would merge every distinct Bzzoiro league together.
            continue
        out.append({
            "provider_match_id": event_id,
            "match_date": ev.get("event_date"),
            "status": ev.get("status"),
            "league_name": league["name"],
            "league_country": league["country"],
            "league_provider_id": ev.get("league_id"),
            "home_name": home_name,
            "home_provider_id": ev.get("home_team_id"),
            "away_name": away_name,
            "away_provider_id": ev.get("away_team_id"),
            "home_score": ev.get("home_score"),
            "away_score": ev.get("away_score"),
            "home_score_ht": ev.get("home_score_ht"),
            "away_score_ht": ev.get("away_score_ht"),
        })
    return out


# The four sources above are queried directly every cycle because they cover
# deliberately different, complementary league slices - not because they're
# meant to be each other's only fallback. But if one of them hard-fails for a
# given day, the run previously just accepted the gap instead of giving any of
# the OTHER configured fixtures providers (sportmonks/sportsapi360/sportsdataio/
# sportscore_io - real candidates in providers.yaml; sportsdataio already
# confirmed to hold a live, authenticating key) a chance via the generic
# priority-ordered call(). _FIXTURES_FALLBACK_NORMALIZERS is deliberately empty
# for now: none of those adapters' raw shapes have been confirmed against a
# real populated response yet (sportsdataio authenticates but is licensed only
# for the current Champions League season, which isn't populated during the
# off-season - verified live, not guessed), and guessing a shape wrong is
# exactly the bug already found and fixed once this session for Bzzoiro. Add
# an entry here the moment a provider's real shape is ground-truthed.
_FIXTURES_FALLBACK_NORMALIZERS: dict[str, "callable"] = {}
_FIXTURES_PRIMARY_PROVIDERS = ("bzzoiro", "api_football", "football_data_org", "openligadb")


def _try_fixtures_fallback(conn, results: dict, day_iso: str) -> None:
    r = call("fixtures", date=day_iso, exclude=_FIXTURES_PRIMARY_PROVIDERS)
    if not r.ok:
        return
    normalizer = _FIXTURES_FALLBACK_NORMALIZERS.get(r.provider)
    if normalizer is None:
        logger.info(f"fixtures fallback: {r.provider} answered for {day_iso} but has no normalizer registered yet - skipping")
        return
    results[r.provider] = results.get(r.provider, 0) + _ingest_normalized(conn, normalizer(r.data), r.provider)


# Must not be shorter than scheduler.jobs.PREDICTION_LOOKAHEAD_DAYS. It was 6
# against a 14-day prediction window, so the back half of that window could not
# contain fixtures no matter which provider was asked - measured on 2026-08-02,
# only 31 of 83 recently-active leagues had any upcoming fixture at all.
DEFAULT_DAYS_AHEAD = 14


def ingest_tier1_tier2_fixtures(days_ahead: int = DEFAULT_DAYS_AHEAD) -> dict:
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
        else:
            _try_fixtures_fallback(conn, results, today.isoformat())

        # API-Football is the ONLY source for player_match_stats, injuries and
        # lineups, but it's capped at 100/day per key and this loop spends one
        # call per day-offset on every cycle. Measured over 24h: 131 of 200
        # calls went to fixtures while player_match_stats got exactly 1, so the
        # goalscorer model could never obtain the stats it needs. Fixtures are
        # already covered by Bzzoiro (no limit), football-data.org and
        # OpenLigaDB, so this yields once the budget is half spent rather than
        # crowding out the capabilities nothing else can supply.
        if usage_fraction(registry.get("api_football")) < API_FOOTBALL_FIXTURES_BUDGET:
            for offset in range(days_ahead + 1):
                d = (today + timedelta(days=offset)).isoformat()
                r = call_specific("api_football", "fixtures", date=d)
                if r.ok:
                    results["api_football"] = results.get("api_football", 0) + _ingest_normalized(
                        conn, _normalize_api_football(r.data), "api_football"
                    )
                else:
                    _try_fixtures_fallback(conn, results, d)
        else:
            logger.info("api_football fixtures skipped - reserving remaining quota for player stats/injuries")
            results["api_football"] = results.get("api_football", 0)

        r = call_specific(
            "football_data_org", "fixtures",
            date_from=today.isoformat(), date_to=(today + timedelta(days=days_ahead)).isoformat(),
        )
        if r.ok:
            results["football_data_org"] = _ingest_normalized(conn, _normalize_football_data_org(r.data), "football_data_org")
        else:
            _try_fixtures_fallback(conn, results, today.isoformat())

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
