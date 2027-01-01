"""Corners ingestion - the validation rule is the important part here, not the
fetch. Legacy corner data was historically corrupted with fake 0-0 readings on
finished matches; every reading is now inserted with an explicit validity
verdict and a note, never silently accepted or silently dropped.

Bzzoiro is the primary source: match_provider_map already gets a
provider_name='bzzoiro' row automatically as a side effect of fixtures/results
ingestion (ingestion.common.upsert_match), so no separate matching step is
needed - the same event id used to ingest the fixture is reused directly to
fetch its per-event stats. SofaScore (rapidapi_sofascore) remains a fallback
for matches only reachable via that path (whichever process populates a
provider_name='sofascore' mapping) - kept for whenever a matcher or quota
exists, tried only when Bzzoiro has nothing.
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


def _store(conn, match_id: int, source_provider: str, status: str, home_corners, away_corners) -> bool:
    is_valid, note = _validate(status, home_corners, away_corners)
    conn.execute(
        "INSERT INTO corners (match_id, home_corners, away_corners, source_provider, is_validated, validation_notes) "
        "VALUES (?,?,?,?,?,?) ON CONFLICT(match_id, source_provider) DO UPDATE SET "
        "home_corners=excluded.home_corners, away_corners=excluded.away_corners, "
        "is_validated=excluded.is_validated, validation_notes=excluded.validation_notes, fetched_at=datetime('now')",
        (match_id, home_corners, away_corners, source_provider, int(is_valid), note),
    )
    return is_valid


def ingest_corners_for_finished_matches(limit: int = 100) -> dict:
    conn = get_connection()
    stats = {"validated": 0, "rejected": 0, "no_provider_mapping": 0}
    try:
        matches = conn.execute(
            """
            SELECT m.id AS match_id, m.status,
                   bpm.provider_match_id AS bzzoiro_id,
                   spm.provider_match_id AS sofascore_id
            FROM matches m
            LEFT JOIN match_provider_map bpm ON bpm.match_id = m.id AND bpm.provider_name = 'bzzoiro'
            LEFT JOIN match_provider_map spm ON spm.match_id = m.id AND spm.provider_name = 'sofascore'
            LEFT JOIN corners c ON c.match_id = m.id
            WHERE m.status = 'FINISHED' AND c.id IS NULL
              AND (bpm.provider_match_id IS NOT NULL OR spm.provider_match_id IS NOT NULL)
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

        for row in matches:
            home_corners = away_corners = None
            source_provider = None

            if row["bzzoiro_id"]:
                r = call_specific("bzzoiro", "corners", event_id=row["bzzoiro_id"])
                if r.ok and r.data:
                    home_corners, away_corners = r.data.get("home_corners"), r.data.get("away_corners")
                    source_provider = "bzzoiro"

            if source_provider is None and row["sofascore_id"]:
                r = call_specific("rapidapi_sofascore", "corners", sofascore_match_id=row["sofascore_id"])
                if r.ok and r.data:
                    home_corners, away_corners = r.data.get("home_corners"), r.data.get("away_corners")
                    source_provider = "rapidapi_sofascore"

            if source_provider is None:
                stats["no_provider_mapping"] += 1
                continue

            is_valid = _store(conn, row["match_id"], source_provider, row["status"], home_corners, away_corners)
            # Commit per-row rather than once at the end: call_specific() logs to
            # api_usage_log on its own connection, and holding this row's write
            # transaction open across the *next* row's network call contends with
            # that logging connection for SQLite's single writer slot - a real
            # "database is locked" hit once corners ingestion actually had data to write.
            conn.commit()
            stats["validated" if is_valid else "rejected"] += 1
    finally:
        conn.close()
    return stats


if __name__ == "__main__":
    import ingestion.providers  # noqa: F401
    print(ingest_corners_for_finished_matches())
