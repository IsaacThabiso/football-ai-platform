"""Corners ingestion - the validation rule is the important part here, not the
fetch. Legacy corner data was historically corrupted with fake 0-0 readings on
finished matches; every reading is now inserted with an explicit validity
verdict and a note, never silently accepted or silently dropped.

NOTE: matching our internal match_id to SofaScore's own match ID isn't solved
generically here (SofaScore's RapidAPI mirror has no confirmed team/fixture
search endpoint at time of writing - see providers.yaml notes on
rapidapi_sofascore). This operates off match_provider_map entries for
provider_name='sofascore', which some other process (manual seed, or a future
search-based matcher) is responsible for populating.
"""

import logging

from core.db import get_connection
from core.orchestrator import call_specific

logger = logging.getLogger(__name__)


def _validate(status: str, home_corners, away_corners) -> tuple[bool, str | None]:
    if home_corners is None or away_corners is None:
        return False, "missing corner values"
    if status != "FINISHED":
        return False, f"match not FINISHED (status={status})"
    if home_corners == 0 and away_corners == 0:
        return False, "rejected: 0-0 corners on a FINISHED match (known corruption pattern)"
    return True, None


def ingest_corners_for_finished_matches(limit: int = 100) -> dict:
    conn = get_connection()
    stats = {"validated": 0, "rejected": 0, "no_sofascore_mapping": 0}
    try:
        matches = conn.execute(
            """
            SELECT m.id AS match_id, m.status, spm.provider_match_id AS sofascore_id
            FROM matches m
            JOIN match_provider_map spm ON spm.match_id = m.id AND spm.provider_name = 'sofascore'
            LEFT JOIN corners c ON c.match_id = m.id AND c.source_provider = 'rapidapi_sofascore'
            WHERE m.status = 'FINISHED' AND c.id IS NULL
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

        for row in matches:
            r = call_specific("rapidapi_sofascore", "corners", sofascore_match_id=row["sofascore_id"])
            if not r.ok or not r.data:
                stats["no_sofascore_mapping"] += 1
                continue
            home_corners, away_corners = r.data.get("home_corners"), r.data.get("away_corners")
            is_valid, note = _validate(row["status"], home_corners, away_corners)
            conn.execute(
                "INSERT INTO corners (match_id, home_corners, away_corners, source_provider, is_validated, validation_notes) "
                "VALUES (?,?,?,?,?,?) ON CONFLICT(match_id, source_provider) DO UPDATE SET "
                "home_corners=excluded.home_corners, away_corners=excluded.away_corners, "
                "is_validated=excluded.is_validated, validation_notes=excluded.validation_notes, fetched_at=datetime('now')",
                (row["match_id"], home_corners, away_corners, "rapidapi_sofascore", int(is_valid), note),
            )
            stats["validated" if is_valid else "rejected"] += 1
        conn.commit()
    finally:
        conn.close()
    return stats


if __name__ == "__main__":
    import ingestion.providers  # noqa: F401
    print(ingest_corners_for_finished_matches())
