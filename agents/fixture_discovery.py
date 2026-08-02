"""Fixture Discovery: find the matches we are blind to, and go and get them.

Measured on 2026-08-02: 83 leagues had played inside the last 60 days, and only
31 of them had a single upcoming fixture. 60 demonstrably active leagues had
NONE. A platform cannot predict a match it does not know exists, so that gap
caps everything downstream regardless of how good the models are.

Two causes, both addressed here:

1. The sweep looked six days ahead while predictions run fourteen
   (PREDICTION_LOOKAHEAD_DAYS). Half the prediction window could not contain
   fixtures by construction, no matter which provider was asked.
2. The sweep is date-scoped only. That is the efficient shape - one call
   returns every league playing that day - but a league whose provider does not
   answer date queries is invisible to it forever, and nothing noticed because
   "no fixtures returned" and "this provider does not cover that league" look
   identical from the outside.

So this works from the GAP rather than from the calendar: it asks which leagues
have recent results but no future fixtures, and targets those leagues directly
through their own provider mapping. That inverts the usual failure - instead of
sweeping and hoping, it names what is missing and reports what it could not fix.

Unlike the agents in agents/coordinator.py this is not per-fixture; there is no
match to attach it to. It runs as a scheduler job and reports which leagues are
still blind and why.
"""

import logging
from datetime import date, timedelta

from core.db import get_connection
from core.orchestrator import call_specific
from core.provider_registry import registry

logger = logging.getLogger(__name__)

# A league that has played inside this window is active, whatever its
# configured tier says. Long enough to survive an international break.
RECENT_ACTIVITY_DAYS = 60

# How far ahead a league is considered covered. Must be at least
# scheduler.jobs.PREDICTION_LOOKAHEAD_DAYS or the predictor will keep reaching
# past the horizon the fixture sweep fills.
COVERAGE_HORIZON_DAYS = 14

# Per run, so one pass cannot drain a daily quota chasing 60 leagues at once.
# The blind list is ordered by recent activity, so the busiest leagues are
# attempted first and the tail is picked up on later cycles.
MAX_LEAGUES_PER_RUN = 12


def blind_leagues(conn, limit: int = MAX_LEAGUES_PER_RUN) -> list[dict]:
    """Leagues with recent results but no upcoming fixture, busiest first."""
    rows = conn.execute(
        """
        SELECT l.id, l.display_name, l.country, l.name, COUNT(*) AS recent
        FROM matches m JOIN leagues l ON l.id = m.league_id
        WHERE m.status = 'FINISHED'
          AND m.match_date > datetime('now', ?)
          AND l.is_active = 1
          AND l.id NOT IN (
              SELECT DISTINCT league_id FROM matches
              WHERE status != 'FINISHED' AND match_date >= datetime('now')
                AND league_id IS NOT NULL
          )
        GROUP BY l.id
        ORDER BY recent DESC
        LIMIT ?
        """,
        (f"-{RECENT_ACTIVITY_DAYS} day", limit),
    ).fetchall()
    return [dict(r) for r in rows]


def coverage_report(conn) -> dict:
    """How much of the prediction window actually has fixtures in it."""
    q = lambda sql: conn.execute(sql).fetchone()[0]  # noqa: E731
    return {
        "leagues_active_recently": q(
            f"SELECT COUNT(DISTINCT league_id) FROM matches WHERE status='FINISHED' "
            f"AND match_date > datetime('now','-{RECENT_ACTIVITY_DAYS} day')"),
        "leagues_with_upcoming": q(
            "SELECT COUNT(DISTINCT league_id) FROM matches WHERE status!='FINISHED' "
            "AND match_date >= datetime('now')"),
        "upcoming_fixtures": q(
            "SELECT COUNT(*) FROM matches WHERE status!='FINISHED' AND match_date >= datetime('now')"),
        "in_prediction_window": q(
            f"SELECT COUNT(*) FROM matches WHERE status!='FINISHED' AND match_date "
            f"BETWEEN datetime('now') AND datetime('now','+{COVERAGE_HORIZON_DAYS} day')"),
    }


def _provider_for_league(conn, league_id: int) -> list[tuple[str, str]]:
    """(provider, provider_league_id) pairs known for this league."""
    return [(r["provider_name"], r["provider_league_id"]) for r in conn.execute(
        "SELECT provider_name, provider_league_id FROM league_provider_map WHERE league_id=?",
        (league_id,))]


def _current_season() -> str:
    today = date.today()
    return str(today.year if today.month >= 7 else today.year - 1)


def discover(horizon_days: int = COVERAGE_HORIZON_DAYS,
             max_leagues: int = MAX_LEAGUES_PER_RUN) -> dict:
    """Fill the fixture gap, and report whatever could not be filled."""
    from ingestion.fixtures_ingestion import (
        _ingest_normalized,
        _normalize_api_football,
        _normalize_bzzoiro,
        ingest_tier1_tier2_fixtures,
    )

    conn = get_connection()
    try:
        before = coverage_report(conn)
        targets = blind_leagues(conn, limit=max_leagues)
        mappings = {t["id"]: _provider_for_league(conn, t["id"]) for t in targets}
    finally:
        conn.close()

    # A wide date sweep first: one call per provider covers every league playing
    # in the window, so it is by far the cheapest way to close most of the gap.
    swept = ingest_tier1_tier2_fixtures(days_ahead=horizon_days)

    stats = {"swept": swept, "targeted": {}, "still_blind": [], "coverage_before": before}
    today = date.today()

    for target in targets:
        league_id = target["id"]
        added = 0
        attempted = []
        for provider_name, provider_league_id in mappings.get(league_id, []):
            try:
                provider = registry.get(provider_name)
            except KeyError:
                continue
            if not provider.is_configured:
                continue
            attempted.append(provider_name)
            # Connection is opened per write below, never held across this call.
            if provider_name == "bzzoiro":
                result = call_specific(
                    "bzzoiro", "fixtures", league_id=provider_league_id,
                    date_from=today.isoformat(),
                    date_to=(today + timedelta(days=horizon_days)).isoformat())
                normalize = _normalize_bzzoiro
            elif provider_name == "api_football":
                result = call_specific("api_football", "fixtures",
                                       league_id=provider_league_id, season=_current_season())
                normalize = _normalize_api_football
            else:
                continue
            if not result.ok or not result.data:
                continue
            conn = get_connection()
            try:
                added += _ingest_normalized(conn, normalize(result.data), provider_name)
            finally:
                conn.close()
            if added:
                break

        if added:
            stats["targeted"][target["display_name"]] = added
        else:
            # Naming WHY matters: "no provider mapping" is a configuration gap
            # we can close, "provider returned nothing" may just mean the season
            # is over. Collapsing them into one silent zero is how the 60-league
            # hole survived unnoticed.
            stats["still_blind"].append({
                "league": target["display_name"],
                "recent_matches": target["recent"],
                "reason": ("no configured provider mapping" if not attempted
                           else f"no fixtures returned by {', '.join(attempted)}"),
            })

    conn = get_connection()
    try:
        stats["coverage_after"] = coverage_report(conn)
    finally:
        conn.close()

    gained = stats["coverage_after"]["upcoming_fixtures"] - before["upcoming_fixtures"]
    logger.info("fixture_discovery: +%d upcoming fixtures, %d leagues targeted, %d still blind",
                gained, len(stats["targeted"]), len(stats["still_blind"]))
    for blind in stats["still_blind"]:
        logger.info("  still blind: %s (%d recent) - %s",
                    blind["league"], blind["recent_matches"], blind["reason"])
    return stats


if __name__ == "__main__":
    import json
    logging.basicConfig(level=logging.INFO)
    import ingestion.providers  # noqa: F401
    print(json.dumps(discover(), indent=2, default=str))
