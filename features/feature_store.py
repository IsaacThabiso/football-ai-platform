"""Precomputed model inputs, so a retrain does not rebuild them from scratch.

A finished match's features cannot change - every window in
features/team_features.py looks strictly backwards from kickoff, so once the
match is over its inputs are fixed forever. They were nonetheless rebuilt on
every training run, at ~97ms each across 214k matches: roughly six hours before
the first model was fitted, repeated weekly, and holding a database connection
open throughout. Two runs died to it, one at 18.4 hours with zero of 32 markets
written.

Materialising turns that into a bounded incremental job - a few hundred rows an
hour as results arrive - and turns the retrain's feature step into a table scan.

Two things make this safe rather than merely fast:

  STALENESS IS AUTOMATIC. Rows are stamped with a hash of FEATURE_COLUMNS. Add
  or reorder a feature and every existing row is stale by definition, so it is
  recomputed. Nothing has to remember to invalidate a cache - the failure mode
  of a stale feature store is a model silently trained on the wrong numbers,
  which is exactly the kind of quiet wrongness this codebase keeps finding.

  A MISS IS NEVER A LIE. load_many() returns only what it holds. Callers build
  what is missing rather than receiving zeros, so a half-populated store trains
  correct models slowly instead of wrong models quickly.

Run the initial backfill as its own process - it is long, and it must not sit on
the scheduler's queue:

    python -m features.feature_store            # until done
    python -m features.feature_store 5000       # bounded pass
"""

import hashlib
import json
import logging
import sqlite3
import sys
import time

from features.team_features import FEATURE_COLUMNS, build_match_features

logger = logging.getLogger(__name__)

#: Identifies the exact column list a stored row was built from. Short because
#: it is repeated on every row; a 12-hex prefix is ample to detect a change,
#: which is all it is for - this is not a security boundary.
FEATURE_HASH = hashlib.sha256(",".join(FEATURE_COLUMNS).encode()).hexdigest()[:12]

#: Rounding applied before storage. Four decimals is far finer than any feature
#: here is meaningful to - rest days, goal averages, de-vigged probabilities -
#: and keeps the JSON roughly a third smaller than full float repr.
_PRECISION = 4

#: Rows per transaction. Small enough that the single SQLite writer is released
#: regularly (a long-held write transaction is what starved concurrent jobs and
#: made a club_metadata run fail outright), large enough that the per-commit
#: cost stays negligible against ~97ms of feature building per row.
BATCH_SIZE = 500


def _encode(features: dict) -> str:
    return json.dumps([round(float(features.get(c) or 0.0), _PRECISION) for c in FEATURE_COLUMNS])


def _decode(blob: str) -> dict:
    return dict(zip(FEATURE_COLUMNS, json.loads(blob)))


def pending_count(conn: sqlite3.Connection) -> int:
    """Finished matches with no current-hash row."""
    return conn.execute(
        "SELECT COUNT(*) FROM matches m "
        "LEFT JOIN match_features f ON f.match_id = m.id AND f.feature_hash = ? "
        "WHERE m.status='FINISHED' AND m.home_score IS NOT NULL AND f.match_id IS NULL",
        (FEATURE_HASH,),
    ).fetchone()[0]


def load_many(conn: sqlite3.Connection, match_ids: list[int] | None = None) -> dict[int, dict]:
    """Stored features, keyed by match_id. Only current-hash rows are returned.

    Omitting `match_ids` loads everything, which is what training wants: one
    scan instead of 214k point lookups.
    """
    if match_ids is not None and not match_ids:
        return {}
    sql = "SELECT match_id, feature_values FROM match_features WHERE feature_hash = ?"
    params: list = [FEATURE_HASH]
    if match_ids is not None:
        sql += f" AND match_id IN ({','.join('?' * len(match_ids))})"
        params += match_ids
    return {r["match_id"]: _decode(r["feature_values"]) for r in conn.execute(sql, params)}


def load_matrix(conn: sqlite3.Connection):
    """Every stored row as one float32 matrix, plus match_id -> row index.

    load_many() returns a dict per match, which is the convenient shape and the
    wrong one at this scale: 223,376 dicts of 90 keys is roughly 1.5GB of Python
    object overhead, and it took a 6GB machine down to 179MB free before the
    first model was fitted.

    The stored value is ALREADY a positional array in FEATURE_COLUMNS order, and
    MarketModel._vectorize turns dicts straight back into exactly that - so the
    dict was pure round-trip cost. As a matrix the same data is 223,376 x 90
    float32, about 80MB, and it is the layout sklearn wants anyway.

    Returns (index, matrix). Callers select rows with matrix[[index[id], ...]].
    """
    import numpy as np

    width = len(FEATURE_COLUMNS)
    total = conn.execute(
        "SELECT COUNT(*) FROM match_features WHERE feature_hash = ?", (FEATURE_HASH,)
    ).fetchone()[0]
    if not total:
        return {}, np.empty((0, width), dtype=np.float32)

    # Counted first so the array can be allocated once and filled in place.
    # Collecting the decoded rows into a Python list and calling np.asarray at
    # the end would rebuild the very thing this function exists to avoid - a
    # list of 223,376 lists of 90 floats is the same ~1.5GB, just deferred to
    # the last moment. Filling row by row means only one decoded row is alive
    # at a time.
    matrix = np.empty((total, width), dtype=np.float32)
    index: dict[int, int] = {}
    for i, row in enumerate(conn.execute(
        "SELECT match_id, feature_values FROM match_features WHERE feature_hash = ?", (FEATURE_HASH,)
    )):
        matrix[i] = json.loads(row["feature_values"])
        index[row["match_id"]] = i
    return index, matrix


def refresh_features(conn: sqlite3.Connection, limit: int | None = None,
                     write_conn: sqlite3.Connection | None = None) -> dict:
    """Compute and store features for finished matches that lack them.

    `write_conn` exists for the same reason it does in models/trainer.py: the
    read may be a snapshot, and writes must land on the live database.
    """
    writer = write_conn if write_conn is not None else conn

    sql = ("SELECT m.id FROM matches m "
           "LEFT JOIN match_features f ON f.match_id = m.id AND f.feature_hash = ? "
           "WHERE m.status='FINISHED' AND m.home_score IS NOT NULL AND f.match_id IS NULL "
           # Newest first: recent matches are the ones an imminent retrain's
           # held-out slice is drawn from, and the ones predictions are served
           # against, so a partial store is useful long before it is complete.
           "ORDER BY m.match_date DESC")
    params: list = [FEATURE_HASH]
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)

    match_ids = [r["id"] for r in conn.execute(sql, params)]
    stats = {"considered": len(match_ids), "stored": 0, "failed": 0, "seconds": 0.0}
    if not match_ids:
        return stats

    started = time.time()
    pending: list[tuple] = []
    for match_id in match_ids:
        try:
            encoded = _encode(build_match_features(conn, match_id))
        except Exception:
            # One unbuildable match must not abandon the pass - the next run
            # will retry it, and the rest of the batch is still worth storing.
            stats["failed"] += 1
            logger.warning("could not build features for match %s", match_id, exc_info=True)
            continue
        pending.append((match_id, FEATURE_HASH, encoded))
        if len(pending) >= BATCH_SIZE:
            _flush(writer, pending)
            stats["stored"] += len(pending)
            pending = []
    if pending:
        _flush(writer, pending)
        stats["stored"] += len(pending)

    stats["seconds"] = round(time.time() - started, 1)
    return stats


def _flush(conn: sqlite3.Connection, rows: list[tuple]) -> None:
    """Write a batch, waiting out a busy writer rather than losing it.

    The first live backfill died here with "database is locked" after 6,400
    rows - the scheduler, the web server and this pass were all writing, and a
    fixed busy_timeout is not enough against a bulk import holding the writer.
    Every row in the batch costs ~97ms of computation, so discarding one is
    expensive in a way a retry is not.
    """
    from core.db import write_with_retry

    def write(c):
        c.executemany(
            "INSERT INTO match_features (match_id, feature_hash, feature_values, computed_at) "
            "VALUES (?,?,?,datetime('now')) "
            "ON CONFLICT(match_id) DO UPDATE SET feature_hash=excluded.feature_hash, "
            "feature_values=excluded.feature_values, computed_at=excluded.computed_at",
            rows,
        )

    write_with_retry(conn, write)


def prune_stale(conn: sqlite3.Connection) -> int:
    """Drop rows built against a superseded FEATURE_COLUMNS.

    Not required for correctness - load_many and refresh_features both filter on
    the current hash, so stale rows are already invisible - but after a feature
    change they are dead weight in a database whose size is worth watching.
    """
    cur = conn.execute("DELETE FROM match_features WHERE feature_hash != ?", (FEATURE_HASH,))
    conn.commit()
    return cur.rowcount


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from core.db import get_connection

    bound = int(sys.argv[1]) if len(sys.argv) > 1 else None
    connection = get_connection()
    try:
        total = pending_count(connection)
        print(f"feature hash {FEATURE_HASH} | {total:,} match(es) pending")
        result = refresh_features(connection, limit=bound)
        print(result)
        remaining = pending_count(connection)
        print(f"{remaining:,} still pending")
    finally:
        connection.close()
