"""Odds ingestion - append-only (odds movement over time is itself a signal,
see core/db.py's `odds` table comment). Matches an odds-provider's own event
list back to our internal matches by team name + date, since most odds APIs
don't share our match IDs.
"""

import logging
from datetime import date, timedelta

from core.db import get_connection
from core.orchestrator import call_specific
from ingestion.common import normalize

logger = logging.getLogger(__name__)


def _find_match(conn, home_name: str, away_name: str, near_date: str | None = None):
    home_n, away_n = normalize(home_name), normalize(away_name)
    query = (
        "SELECT m.id, m.match_date, ht.name AS home_name, at.name AS away_name FROM matches m "
        "JOIN teams ht ON ht.id = m.home_team_id JOIN teams at ON at.id = m.away_team_id "
        "WHERE m.status IN ('SCHEDULED', 'LIVE') "
    )
    params = []
    if near_date:
        query += "AND date(m.match_date) BETWEEN date(?, '-1 day') AND date(?, '+1 day') "
        params += [near_date, near_date]
    rows = conn.execute(query, params).fetchall()
    for row in rows:
        if normalize(row["home_name"]) == home_n and normalize(row["away_name"]) == away_n:
            return row["id"]
    return None


def _store_odds(conn, match_id: int, bookmaker: str, market: str, selection: str, odds_value: float, provider_name: str):
    conn.execute(
        "INSERT INTO odds (match_id, bookmaker, market, selection, odds_value, source_provider) VALUES (?,?,?,?,?,?)",
        (match_id, bookmaker, market, selection, odds_value, provider_name),
    )


def ingest_the_odds_api(league_names: list[str] | None = None) -> int:
    league_names = league_names or ["Premier League", "La Liga", "Serie A", "Bundesliga", "Ligue 1", "Champions League"]
    conn = get_connection()
    count = 0
    try:
        for league_name in league_names:
            r = call_specific("the_odds_api", "odds", league_name=league_name)
            if not r.ok:
                continue
            for event in r.data or []:
                home, away = event.get("home_team"), event.get("away_team")
                if not home or not away:
                    continue
                match_id = _find_match(conn, home, away, event.get("commence_time", "")[:10] or None)
                if not match_id:
                    continue
                for book in event.get("bookmakers", []):
                    for market in book.get("markets", []):
                        for outcome in market.get("outcomes", []):
                            selection = outcome["name"]
                            if market["key"] == "totals" and "point" in outcome:
                                selection = f"{outcome['name']} {outcome['point']}"
                            _store_odds(conn, match_id, book["title"], market["key"], selection, outcome["price"], "the_odds_api")
                            count += 1
        conn.commit()
    finally:
        conn.close()
    return count


def ingest_bzzoiro_odds(limit: int = 200) -> int:
    conn = get_connection()
    count = 0
    try:
        r = call_specific("bzzoiro", "odds", limit=limit)
        if not r.ok or not r.data:
            return 0
        rows = r.data if isinstance(r.data, list) else r.data.get("results", [])
        for row in rows:
            home = (row.get("home_team") or {}).get("name") if isinstance(row.get("home_team"), dict) else row.get("home_team")
            away = (row.get("away_team") or {}).get("name") if isinstance(row.get("away_team"), dict) else row.get("away_team")
            if not home or not away:
                continue
            match_id = _find_match(conn, home, away)
            if not match_id:
                continue
            for outcome in row.get("outcomes", []) or []:
                _store_odds(
                    conn, match_id, row.get("bookmaker", "bzzoiro"), row.get("market", "1x2"),
                    outcome.get("name", ""), outcome.get("price", 0.0), "bzzoiro",
                )
                count += 1
        conn.commit()
    finally:
        conn.close()
    return count


if __name__ == "__main__":
    import ingestion.providers  # noqa: F401
    print("the_odds_api:", ingest_the_odds_api())
    print("bzzoiro:", ingest_bzzoiro_odds())
