"""Recover the handicap line on odds stored before it was folded into the selection.

Odds-API.io returns a line-based market as a run of rows:

    {"hdp": 5.5, "over": 1.024, "under": 6.72}

`hdp` is the LINE, not a price. Until 2026-07-30 the ingester stored it verbatim,
which did two things: it invented a bogus "hdp" selection whose odds_value was
really a goal or corner line, and it left the over/under prices with nothing
saying WHICH line they belonged to. One fixture ends up with 29 rows all reading
`Corners Totals / over`, at 29 different prices, and no way to tell them apart -
so nothing downstream can use any of them.

`ingestion/odds_ingestion.py::_store_outcome_row` has folded the line into the
selection since then ("Over 5.5"), and no bad row has been written since
2026-07-30. This repairs the 28,509 that predate the fix.

The line is recoverable because the rows were inserted in provider order and
`id` preserves it - each `hdp` row is immediately followed by the over/under
prices for that line:

    188205 hdp    5.5
    188206 over   1.024      <- Over 5.5
    188207 under  6.72       <- Under 5.5
    188208 hdp    5.75
    ...

So the repair walks each (match, bookmaker, market, snapshot) group in id order,
carries the most recent `hdp` value forward as the current line, rewrites the
prices that follow it, and deletes the `hdp` rows themselves - they were never
prices.

Any group that does not start with an `hdp` row is left ALONE. Without a line to
carry, the first prices cannot be attributed, and guessing would put a real
price on the wrong line, which is worse than leaving it unusable.

Dry run by default:

    python -m scripts.repair_handicap_lines
    python -m scripts.repair_handicap_lines --apply
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.db import get_connection
from ingestion.odds_ingestion import _format_line

# Rows whose `selection` is the line itself rather than a bet.
LINE_MARKERS = ("hdp", "handicap")

# Selections that a carried line applies to. A group can also carry bets that
# are not line-based, and those must not be rewritten.
#
# home/away belong here as well as over/under: a Spread market is
# {"hdp": -1.5, "home": 1.9, "away": 1.9} and its line matters exactly as much.
# The first version of this script listed only over/under, so it deleted the
# `hdp` rows in Spread groups - correctly identifying them as lines - while
# leaving the prices they belonged to unattributed. That destroyed 1,508
# recoverable Spread lines and 1,505 more on Alternative Asian markets.
#
# Safe despite "home"/"away" also being 1X2 selections, because only groups
# containing an `hdp` row are walked at all, and a 1X2 market never has one.
LINE_BASED_SELECTIONS = ("over", "under", "home", "away")


def _groups(conn):
    """Every (match, bookmaker, market, snapshot) that still holds a line row."""
    return conn.execute(
        f"""
        SELECT DISTINCT match_id, bookmaker, market, fetched_at
        FROM odds
        WHERE LOWER(selection) IN ({','.join('?' * len(LINE_MARKERS))})
        """,
        LINE_MARKERS,
    ).fetchall()


def repair(dry_run: bool = True, conn=None) -> dict:
    """Walk every line-bearing group and attribute its prices.

    `conn` is injectable so the pairing logic - the part that could put a real
    price on the wrong line - is testable against a fixture rather than only
    against the live database.
    """
    owns_connection = conn is None
    conn = conn or get_connection()
    stats = {"groups": 0, "repaired": 0, "line_rows_removed": 0, "skipped_no_line": 0}
    try:
        for group in _groups(conn):
            stats["groups"] += 1
            rows = conn.execute(
                "SELECT id, selection, odds_value FROM odds "
                "WHERE match_id=? AND bookmaker=? AND market=? AND fetched_at=? ORDER BY id",
                (group["match_id"], group["bookmaker"], group["market"], group["fetched_at"]),
            ).fetchall()

            current_line = None
            for row in rows:
                selection = (row["selection"] or "").lower()

                if selection in LINE_MARKERS:
                    current_line = row["odds_value"]
                    if not dry_run:
                        conn.execute("DELETE FROM odds WHERE id=?", (row["id"],))
                    stats["line_rows_removed"] += 1
                    continue

                if selection not in LINE_BASED_SELECTIONS:
                    # Not a line-based bet - leave it exactly as it is.
                    continue

                if current_line is None:
                    # Prices before the first line row. Unattributable, and a
                    # guess here would attach a real price to the wrong line.
                    stats["skipped_no_line"] += 1
                    continue

                repaired = f"{selection.capitalize()} {_format_line(float(current_line))}"
                if not dry_run:
                    conn.execute(
                        "UPDATE odds SET selection=? WHERE id=?", (repaired, row["id"]))
                stats["repaired"] += 1

        if dry_run:
            conn.rollback()
        else:
            conn.commit()
    finally:
        if owns_connection:
            conn.close()
    return stats


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true",
                        help="actually write changes (default is a dry run)")
    args = parser.parse_args()

    stats = repair(dry_run=not args.apply)
    print(f"groups examined      : {stats['groups']:,}")
    print(f"prices given a line  : {stats['repaired']:,}")
    print(f"line rows removed    : {stats['line_rows_removed']:,}")
    print(f"skipped, no line yet : {stats['skipped_no_line']:,}")
    if not args.apply:
        print("\nDRY RUN - nothing written. Re-run with --apply.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
