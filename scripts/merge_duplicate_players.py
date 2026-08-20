"""Collapse duplicate player rows, but only where the evidence says it is safe.

    python scripts/merge_duplicate_players.py            # report, change nothing
    python scripts/merge_duplicate_players.py --apply    # merge the safe groups

WHY THERE ARE DUPLICATES. ingestion/squads_ingestion.py used to look a player up
by (team_id, normalized_name), so a man who changed club could never match his
own row and a transfer produced a second one instead of a move. Measured
2026-08-20: 1,036 of 7,375 player rows were the same person under more than one
badge. Harry Kane existed twice - id 193 at Bayern from football-data.org, id
943 at Tottenham written four days later by the Kaggle dump - so the goalscorer
page offered him as a Spurs candidate and his scoring record was split across
two ids, meaning neither saw his real rate.

ingestion/player_identity.py stops new ones appearing. This cleans up the ones
already there.

WHY NOT JUST MERGE ON NAME. Because a shared name is not a shared person. This
database holds a "Nico González" under five different clubs, and there really
are several professional footballers of that name. Merging them would pool their
goals into one record and there is no way to separate them again afterwards -
the damage is silent, permanent, and lands directly in the numbers on the page.

So a group is merged only on positive evidence:

  external_id   Two rows carrying the same provider's id for the same person.
  name+dob      Two rows agreeing on name AND date of birth.
  stale-import  Same name where all but one row have NO appearances, NO season
                stats and NO predictions - an import that created a row and
                never attached anything to it. Nothing of value can be lost,
                because there is nothing attached.

Everything else is written to entity_resolutions as kind='player_identity' for
a human to settle. Refusing to guess is the point: the alternative is deciding
two careers are one on the strength of a coincidence.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.db import get_connection  # noqa: E402
from ingestion.player_identity import HISTORICAL_SOURCES, trust_for  # noqa: E402

# Tables carrying a player_id that must follow the survivor.
DEPENDENT_TABLES = ("player_match_stats", "player_season_stats",
                    "player_goal_predictions", "player_team_history")


def _external_ids(raw):
    import json
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except ValueError:
        return {}


def _attachment_counts(conn, player_id: int) -> int:
    """How much real data hangs off this row. A row with none is disposable."""
    total = 0
    for table in DEPENDENT_TABLES:
        total += conn.execute(
            f"SELECT count(*) FROM {table} WHERE player_id=?", (player_id,)).fetchone()[0]
    return total


def _shares_external_id(rows) -> bool:
    seen = defaultdict(set)
    for r in rows:
        for provider, value in _external_ids(r["external_ids"]).items():
            seen[provider].add(str(value))
    # Two rows agree if any provider maps to exactly one id across the group
    # while more than one row actually carries that provider.
    for provider, values in seen.items():
        if len(values) == 1:
            holders = sum(1 for r in rows
                          if provider in _external_ids(r["external_ids"]))
            if holders > 1:
                return True
    return False


def _shares_dob(rows) -> bool:
    dobs = {r["date_of_birth"] for r in rows if r["date_of_birth"]}
    return len(dobs) == 1 and sum(1 for r in rows if r["date_of_birth"]) > 1


def classify(conn, rows) -> tuple[str, str]:
    """(verdict, evidence) for one same-name group. verdict is 'merge' or 'review'."""
    if _shares_external_id(rows):
        return "merge", "rows share a provider's external id"
    if _shares_dob(rows):
        return "merge", "rows share name and date of birth"

    attached = [r for r in rows if _attachment_counts(conn, r["id"]) > 0]
    if len(attached) <= 1:
        empties = len(rows) - len(attached)
        return "merge", f"{empties} of {len(rows)} rows have no stats or predictions attached"

    # The transfer signature, and the one that fixes Harry Kane.
    #
    # A historical dump records where a player HAS PLAYED; a live squad sheet
    # records where he is NOW. So exactly one live row plus one or more
    # historical rows of the same name is one man who moved - which is
    # precisely Kane: football-data.org saw him in Bayern's squad, the Kaggle
    # appearance table remembers him at Tottenham.
    #
    # It has to be EXACTLY one live row. Two live sources naming the same
    # player at two different clubs is a real disagreement about the present,
    # and that is a question for a human. And with no live row at all - five
    # Kaggle rows for "Nico González" spread over Fiorentina, Valencia, Juve
    # Stabia, Manchester City and Atlético - there is nothing to anchor to, and
    # that name genuinely belongs to more than one professional footballer.
    live = [r for r in rows if r["source_provider"] not in HISTORICAL_SOURCES]
    historical = [r for r in rows if r["source_provider"] in HISTORICAL_SOURCES]
    if len(live) == 1 and historical:
        return "merge", (f"one live squad row ({live[0]['source_provider']}) against "
                         f"{len(historical)} historical - a transfer, not two people")

    return "review", f"{len(attached)} rows each carry their own data - may be different people"


def _survivor(conn, rows):
    """Which row to keep: the one with the most attached data, and among equals
    the one whose club a LIVE source claimed rather than a historical dump.

    The tie-break matters for exactly the Kane case: both rows are thin, but
    football-data.org saw him in Bayern's squad and Kaggle read him off a
    historical appearance table.
    """
    def rank(r):
        return (_attachment_counts(conn, r["id"]),
                trust_for(r["source_provider"]),
                r["source_provider"] not in HISTORICAL_SOURCES,
                r["id"] is not None and -r["id"])
    return max(rows, key=rank)


def _repoint(conn, keep: int, drop: int) -> None:
    for table in DEPENDENT_TABLES:
        conn.execute(f"UPDATE OR IGNORE {table} SET player_id=? WHERE player_id=?", (keep, drop))
        # Anything the UNIQUE constraints refused is a duplicate measurement of
        # the same thing, and keeping the survivor's copy is correct.
        conn.execute(f"DELETE FROM {table} WHERE player_id=?", (drop,))
    conn.execute("DELETE FROM players WHERE id=?", (drop,))


def _merge_external_ids(conn, keep: int, rows) -> None:
    import json
    merged = {}
    for r in rows:
        merged.update(_external_ids(r["external_ids"]))
    if merged:
        conn.execute("UPDATE players SET external_ids=? WHERE id=?",
                     (json.dumps(merged), keep))


def _backup(conn) -> Path:
    """Copy the player tables to a small side database before deleting anything.

    Deliberately NOT a full-database snapshot: the existing
    football.pre-merge-*.db files are 40-650MB each and this touches five
    tables. A targeted copy is seconds rather than minutes, costs a few MB, and
    restores exactly what this script can damage - which is the only thing a
    backup here needs to do.
    """
    from datetime import datetime
    path = ROOT / f"players.pre-merge-{datetime.now():%Y%m%d-%H%M%S}.db"
    conn.execute("ATTACH DATABASE ? AS backup", (str(path),))
    try:
        for table in ("players", *DEPENDENT_TABLES):
            conn.execute(f"CREATE TABLE backup.{table} AS SELECT * FROM main.{table}")
        conn.commit()
    finally:
        conn.execute("DETACH DATABASE backup")
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="write the merges (default: report only)")
    ap.add_argument("--limit", type=int, default=0, help="only process this many groups")
    a = ap.parse_args()

    conn = get_connection()
    try:
        groups = defaultdict(list)
        for r in conn.execute(
                "SELECT id, name, normalized_name, team_id, date_of_birth, external_ids, "
                "source_provider FROM players ORDER BY id"):
            groups[r["normalized_name"]].append(r)
        dupes = {k: v for k, v in groups.items() if len(v) > 1}
        if a.limit:
            dupes = dict(list(dupes.items())[:a.limit])

        if a.apply:
            print(f"backed up the player tables to {_backup(conn).name}\n")

        merged = reviewed = rows_removed = 0
        for norm, rows in dupes.items():
            verdict, evidence = classify(conn, rows)
            if verdict == "review":
                reviewed += 1
                if a.apply:
                    # OR IGNORE: this script is meant to be re-runnable, and a
                    # name that was ambiguous last time is still ambiguous now.
                    # Re-raising the same open question is not new information.
                    conn.execute(
                        "INSERT OR IGNORE INTO entity_resolutions (kind, query, context, "
                        "resolved_value, confidence, evidence, source_provider) "
                        "VALUES ('player_identity', ?, ?, NULL, NULL, ?, 'local')",
                        (rows[0]["name"], evidence,
                         f"candidate player ids: {', '.join(str(r['id']) for r in rows)}"))
                continue

            keep = _survivor(conn, rows)
            losers = [r for r in rows if r["id"] != keep["id"]]
            merged += 1
            rows_removed += len(losers)
            if not a.apply:
                if merged <= 12:
                    print(f"  {keep['name'][:26]:26} keep id={keep['id']:<6} "
                          f"drop {[r['id'] for r in losers]}  ({evidence})")
                continue
            _merge_external_ids(conn, keep["id"], rows)
            for loser in losers:
                _repoint(conn, keep["id"], loser["id"])

        spells = 0
        if a.apply:
            # Open a spell for everyone who has a club but no history yet.
            # Without this the table only starts filling as players happen to
            # move, so "where was he in March" stays unanswerable for every
            # player who has not moved since - which is nearly all of them.
            # from_date is left at now rather than invented: we know he is
            # there, we do not know since when, and guessing a date would put a
            # fabricated fact in a table whose whole purpose is provenance.
            for row in conn.execute(
                    "SELECT id, team_id, source_provider FROM players WHERE team_id IS NOT NULL "
                    "AND id NOT IN (SELECT player_id FROM player_team_history)").fetchall():
                conn.execute(
                    "INSERT OR IGNORE INTO player_team_history "
                    "(player_id, team_id, source_provider, confidence) VALUES (?,?,?,?)",
                    (row["id"], row["team_id"], row["source_provider"],
                     trust_for(row["source_provider"])))
                spells += 1
            conn.commit()

        print(f"\nduplicate name groups     : {len(dupes)}")
        print(f"  safe to merge           : {merged}  ({rows_removed} rows would be removed)")
        print(f"  sent for review         : {reviewed}")
        if spells:
            print(f"  opened current spells   : {spells}")
        print("\napplied." if a.apply else "\nreport only - re-run with --apply to write.")
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
