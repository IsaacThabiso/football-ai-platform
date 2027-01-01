"""Results ingestion - re-queries the same date-scoped endpoints as fixtures
ingestion but looking backward, so recently-finished matches get their status
and score updated. Reuses fixtures_ingestion's normalizers and upsert_match's
update-in-place behavior rather than duplicating the parsing logic.
"""

import logging
from datetime import date, timedelta

from core.db import get_connection
from core.orchestrator import call_specific
from ingestion.common import resolve_league, resolve_team, upsert_match
from ingestion.fixtures_ingestion import (
    _ingest_normalized,
    _normalize_api_football,
    _normalize_bzzoiro,
    _normalize_football_data_org,
    _normalize_openligadb,
)

logger = logging.getLogger(__name__)


def ingest_recent_results(days_back: int = 3) -> dict:
    conn = get_connection()
    today = date.today()
    start = today - timedelta(days=days_back)
    results: dict[str, int] = {}
    try:
        r = call_specific("bzzoiro", "fixtures", status="finished", date_from=start.isoformat(), date_to=today.isoformat())
        if r.ok:
            results["bzzoiro"] = _ingest_normalized(conn, _normalize_bzzoiro(r.data), "bzzoiro")

        for offset in range(days_back + 1):
            d = (start + timedelta(days=offset)).isoformat()
            r = call_specific("api_football", "fixtures", date=d)
            if r.ok:
                results["api_football"] = results.get("api_football", 0) + _ingest_normalized(
                    conn, _normalize_api_football(r.data), "api_football"
                )

        r = call_specific("football_data_org", "fixtures", date_from=start.isoformat(), date_to=today.isoformat())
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
    import ingestion.providers  # noqa: F401
    print(ingest_recent_results())
