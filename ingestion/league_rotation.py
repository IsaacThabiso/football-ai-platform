"""Tier 3/4 rotation - decides which long-tail leagues get their per-league-only
data (standings, squads) refreshed each cycle within a hard budget.

Fixture discovery doesn't need this: date-scoped bulk queries (see
fixtures_ingestion.py) already cover every league a provider knows about,
tier-agnostic, in one call. Rotation matters specifically for endpoints that
can only be queried one league at a time (standings, squads) - which is
exactly the scarce resource the plan's arithmetic is about. Oldest-checked-
first, with a backoff multiplier for leagues that keep coming back empty so
confirmed-uncovered leagues stop eating equal rotation share.
"""

import logging
from datetime import date

from core.db import get_connection
from ingestion.standings_ingestion import ingest_standings_for_league

logger = logging.getLogger(__name__)

BASE_INTERVAL_DAYS = 3


def get_leagues_due_for_rotation(conn, tier: int, budget: int) -> list:
    interval_expr = f"'+' || (({BASE_INTERVAL_DAYS}) * (1 + MIN(3, COALESCE(lrs.consecutive_empty_fetches, 0) / 5))) || ' days'"
    rows = conn.execute(
        f"""
        SELECT l.id, l.display_name, lrs.consecutive_empty_fetches
        FROM leagues l
        LEFT JOIN league_refresh_state lrs ON lrs.league_id = l.id
        WHERE l.tier = ? AND l.is_active = 1
          AND (
                lrs.last_standings_fetch_at IS NULL
                OR datetime(lrs.last_standings_fetch_at, {interval_expr}) <= datetime('now')
              )
        ORDER BY COALESCE(lrs.last_standings_fetch_at, '1970-01-01') ASC
        LIMIT ?
        """,
        (tier, budget),
    ).fetchall()
    return rows


def run_rotation(tier: int = 3, budget: int = 40, season: str | None = None) -> dict:
    season = season or str(date.today().year if date.today().month >= 7 else date.today().year - 1)
    conn = get_connection()
    results = {}
    try:
        due = get_leagues_due_for_rotation(conn, tier, budget)
        for league in due:
            try:
                count = ingest_standings_for_league(conn, league["id"], season)
                results[league["display_name"]] = count
                if count == 0:
                    conn.execute(
                        "UPDATE league_refresh_state SET consecutive_empty_fetches = consecutive_empty_fetches + 1 "
                        "WHERE league_id = ?",
                        (league["id"],),
                    )
                else:
                    conn.execute(
                        "UPDATE league_refresh_state SET consecutive_empty_fetches = 0 WHERE league_id = ?",
                        (league["id"],),
                    )
                conn.commit()
            except Exception as e:
                logger.warning(f"Rotation failed for {league['display_name']}: {e}")
    finally:
        conn.close()
    return results


if __name__ == "__main__":
    import ingestion.providers  # noqa: F401
    print(run_rotation(tier=3, budget=40))
