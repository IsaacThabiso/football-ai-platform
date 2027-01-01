"""Bulk backfill of finished matches, to give the models something to learn from.

This addresses the root cause of near-random model discrimination. Measured
before this existed:

    median finished matches PER TEAM ............. 1.0
    teams with fewer than 5 matches .............. 65%
    upcoming fixtures where a side has <5 ........ 77%

For three of every four fixtures the site predicted, the model had almost no
history behind the numbers, so its form features were noise. That is why AUC sat
near 0.55 regardless of algorithm or features - three separate hypotheses
(feature scaling, gradient boosting, Elo/attack-defence ratings) were each tested
on 6,000 matches and each changed nothing, because the limit was never the model.

We held 17,616 finished matches. Bzzoiro exposes 69,010, with no rate limit.

Deliberately a bulk walk rather than a per-team fetch: one page returns 200
matches covering many teams at once, where a per-team approach would need a
separate call for each of ~1,000 thin teams. Progress is stored so a run resumes
instead of restarting.

Reuses `_normalize_bzzoiro` and `upsert_match` rather than parsing again - that
mapping was ground-truthed against live responses and is the one place this
provider's field names are allowed to live.
"""

import logging

from core.db import get_connection
from core.orchestrator import call_specific
from ingestion.fixtures_ingestion import _bzzoiro_league_catalog, _ingest_normalized, _normalize_bzzoiro

logger = logging.getLogger(__name__)

PAGE_SIZE = 200          # provider caps a page at 200 regardless of what is asked
STATE_KEY = "bzzoiro_history_offset"


def _get_offset(conn) -> int:
    row = conn.execute("SELECT value FROM ingest_state WHERE key=?", (STATE_KEY,)).fetchone()
    try:
        return int(row["value"]) if row and row["value"] is not None else 0
    except (TypeError, ValueError):
        return 0


def _set_offset(conn, offset: int) -> None:
    conn.execute(
        "INSERT INTO ingest_state (key, value, updated_at) VALUES (?,?,datetime('now')) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=datetime('now')",
        (STATE_KEY, str(offset)),
    )
    conn.commit()


def backfill_finished_history(max_pages: int = 20, restart: bool = False) -> dict:
    """Walk finished events, upserting each page.

    Bounded per run so a scheduler cycle stays short; the stored offset means
    successive runs continue rather than repeat. When the walk reaches the end it
    wraps to 0, which refreshes the oldest pages and picks up anything the
    provider has since added.
    """
    conn = get_connection()
    try:
        catalog = _bzzoiro_league_catalog()
        if not catalog:
            return {"pages": 0, "ingested": 0, "reason": "no bzzoiro league catalog"}

        offset = 0 if restart else _get_offset(conn)
        pages = ingested = 0
        exhausted = False

        for _ in range(max_pages):
            r = call_specific("bzzoiro", "fixtures", status="finished", limit=PAGE_SIZE, offset=offset)
            if not r.ok:
                logger.info(f"history backfill stopped at offset {offset}: {r.reason}")
                break
            rows = r.data if isinstance(r.data, list) else (r.data or {}).get("results", [])
            if not rows:
                exhausted = True
                offset = 0  # wrap: next run refreshes from the start
                break

            # _ingest_normalized commits per batch, so the write lock is never
            # held across the next network call - the discipline the corners,
            # odds and player ingestion paths each had to learn.
            ingested += _ingest_normalized(conn, _normalize_bzzoiro(rows, league_catalog=catalog), "bzzoiro")
            pages += 1
            offset += PAGE_SIZE
            _set_offset(conn, offset)

        return {"pages": pages, "ingested": ingested, "next_offset": offset, "exhausted": exhausted}
    finally:
        conn.close()


if __name__ == "__main__":
    import sys

    import ingestion.providers  # noqa: F401
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    pages = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    print(backfill_finished_history(max_pages=pages))
