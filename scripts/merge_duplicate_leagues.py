"""One-time cleanup for leagues (and their fixtures) that the old
resolve_league() split across providers.

Before the fix in ingestion/common.py, league matching filtered candidates by
exact `country` string before ever comparing names. Providers disagree on that
taxonomy - API-Football files continental competitions under "World",
football-data.org under "Europe", Bzzoiro under "South America" - so the same
real competition got a separate leagues row per provider, and accented names
("Serie A") never matched their unaccented twin. The visible symptom was one
fixture appearing 2-3 times on the dashboard with different predictions.

New ingestion no longer creates these. This repairs what already exists.

Run with no arguments for a dry run (prints what WOULD change, writes nothing):

    python -m scripts.merge_duplicate_leagues

Add --apply to perform the merge. It backs the database up first and refuses
to proceed if the backup fails.
"""

import argparse
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.db import DB_PATH, get_connection
from ingestion.common import _canonical_alias, normalize


def _group_key(country: str | None, name: str) -> str:
    """Leagues sharing this key are the same real competition.

    Continental competitions key on the alias alone (their country genuinely
    differs between providers). Everything else keys on country+name, so two
    countries' "Premier League" stay separate.
    """
    norm_name = normalize(name)
    alias = _canonical_alias(norm_name)
    if alias != norm_name:
        return alias
    return f"{normalize(country or '')}|{norm_name}"


def find_duplicate_groups(conn) -> dict[str, list]:
    groups: dict[str, list] = defaultdict(list)
    for row in conn.execute("SELECT id, name, country, display_name, tier FROM leagues ORDER BY id"):
        groups[_group_key(row["country"], row["name"])].append(row)
    return {k: v for k, v in groups.items() if len(v) > 1}


def _canonical_of(members: list, conn) -> int:
    """Keep the row carrying the most matches - it has the most history
    attached, so merging into it moves the least data and preserves the
    fixtures other tables already reference."""
    counts = {
        m["id"]: conn.execute("SELECT COUNT(*) c FROM matches WHERE league_id=?", (m["id"],)).fetchone()["c"]
        for m in members
    }
    return max(members, key=lambda m: (counts[m["id"]], -m["id"]))["id"]


def find_duplicate_teams(conn) -> list[tuple[int, list[int]]]:
    """Teams whose normalized names are IDENTICAL. Returns (keeper, [dupes]).

    Deliberately exact-match-only, not affix-stripping: "Bayern München" x4 is
    unambiguous, whereas deciding that "Bahia" and "EC Bahia" are the same club
    is a judgement call that could merge genuinely different sides. Women's,
    youth and reserve teams are separated by the qualifier guard.
    """
    from ingestion.common import _qualifiers

    buckets: dict[tuple, list] = defaultdict(list)
    for row in conn.execute(
        "SELECT t.id, t.name, "
        "  (SELECT COUNT(*) FROM matches m WHERE m.home_team_id=t.id OR m.away_team_id=t.id) AS n_matches "
        "FROM teams t"
    ).fetchall():
        norm = normalize(row["name"])
        if not norm:
            continue
        buckets[(norm, _qualifiers(norm))].append(row)

    out = []
    for members in buckets.values():
        if len(members) < 2:
            continue
        # Keep the row carrying the most history so the least data moves.
        keeper = max(members, key=lambda m: (m["n_matches"], -m["id"]))
        out.append((keeper["id"], [m["id"] for m in members if m["id"] != keeper["id"]]))
    return out


def find_duplicate_matches(conn) -> list[tuple[int, list[int]]]:
    """Fixtures that are the same real match: same normalized team names on the
    same calendar day. Returns (keeper_id, [duplicate_ids])."""
    rows = conn.execute(
        "SELECT m.id, substr(m.match_date,1,10) AS day, ht.name AS home, at.name AS away, "
        "       (SELECT COUNT(*) FROM predictions p WHERE p.match_id=m.id) AS n_preds "
        "FROM matches m JOIN teams ht ON ht.id=m.home_team_id JOIN teams at ON at.id=m.away_team_id"
    ).fetchall()

    buckets: dict[tuple, list] = defaultdict(list)
    for r in rows:
        buckets[(r["day"], normalize(r["home"]), normalize(r["away"]))].append(r)

    out = []
    for members in buckets.values():
        if len(members) < 2:
            continue
        # Keep whichever already carries the most predictions, then the oldest id.
        keeper = max(members, key=lambda m: (m["n_preds"], -m["id"]))
        out.append((keeper["id"], [m["id"] for m in members if m["id"] != keeper["id"]]))
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true", help="actually write changes (default is a dry run)")
    args = parser.parse_args()

    conn = get_connection()
    try:
        league_groups = find_duplicate_groups(conn)
        dup_teams = find_duplicate_teams(conn)
        dup_matches = find_duplicate_matches(conn)
        n_dup_leagues = sum(len(v) - 1 for v in league_groups.values())
        n_dup_teams = sum(len(d) for _, d in dup_teams)
        n_dup_matches = sum(len(d) for _, d in dup_matches)

        print(f"duplicate league groups : {len(league_groups)}  ({n_dup_leagues} rows would be merged away)")
        print(f"duplicate teams         : {n_dup_teams}")
        print(f"duplicate fixtures      : {n_dup_matches}  (recomputed after team merge when applying)")
        print()
        for key, members in list(league_groups.items())[:12]:
            canonical = _canonical_of(members, conn)
            print(f"  [{key}]")
            for m in members:
                mark = "KEEP  " if m["id"] == canonical else "merge "
                print(f"    {mark} #{m['id']:<5} {m['country'] or '?':<16} {m['name']}")
        if len(league_groups) > 12:
            print(f"  ... and {len(league_groups) - 12} more groups")

        if not args.apply:
            print("\nDRY RUN - nothing written. Re-run with --apply to perform the merge.")
            return 0

        backup = DB_PATH.with_name(f"{DB_PATH.stem}.pre-merge-{datetime.now():%Y%m%d-%H%M%S}.db")
        print(f"\nbacking up to {backup.name} ...")
        conn.close()
        shutil.copy2(DB_PATH, backup)
        conn = get_connection()
        print("backup complete")

        merged_leagues = merged_matches = 0
        for members in league_groups.values():
            canonical = _canonical_of(members, conn)
            for m in members:
                if m["id"] == canonical:
                    continue
                conn.execute("UPDATE matches SET league_id=? WHERE league_id=?", (canonical, m["id"]))
                conn.execute("UPDATE teams SET league_id=? WHERE league_id=?", (canonical, m["id"]))
                conn.execute("UPDATE OR IGNORE standings SET league_id=? WHERE league_id=?", (canonical, m["id"]))
                conn.execute("UPDATE OR IGNORE league_provider_map SET league_id=? WHERE league_id=?", (canonical, m["id"]))
                conn.execute("DELETE FROM league_refresh_state WHERE league_id=?", (m["id"],))
                conn.execute("DELETE FROM leagues WHERE id=?", (m["id"],))
                merged_leagues += 1
        conn.commit()

        # Teams before fixtures: repointing a club's matches onto one row is
        # what exposes the fixture duplicates that were previously hidden
        # behind different team ids for the same club.
        merged_teams = 0
        for keeper, dups in find_duplicate_teams(conn):
            for dup in dups:
                conn.execute("UPDATE matches SET home_team_id=? WHERE home_team_id=?", (keeper, dup))
                conn.execute("UPDATE matches SET away_team_id=? WHERE away_team_id=?", (keeper, dup))
                for table, col in (("standings", "team_id"), ("players", "team_id"),
                                   ("team_provider_map", "team_id")):
                    try:
                        conn.execute(f"UPDATE OR IGNORE {table} SET {col}=? WHERE {col}=?", (keeper, dup))
                        conn.execute(f"DELETE FROM {table} WHERE {col}=?", (dup,))
                    except Exception:
                        pass  # table may not exist in older databases
                conn.execute("DELETE FROM teams WHERE id=?", (dup,))
                merged_teams += 1
        conn.commit()
        print(f"merged {merged_teams} duplicate teams")

        # Re-derive after the league and team merges - both can expose further
        # fixture duplicates that were previously distinct by league or team id.
        for keeper, dups in find_duplicate_matches(conn):
            for dup in dups:
                # Move anything worth keeping onto the survivor, then drop the
                # duplicate. OR IGNORE respects the existing uniqueness
                # constraints rather than fighting them.
                conn.execute("UPDATE OR IGNORE odds SET match_id=? WHERE match_id=?", (keeper, dup))
                conn.execute("UPDATE OR IGNORE corners SET match_id=? WHERE match_id=?", (keeper, dup))
                conn.execute("UPDATE OR IGNORE match_provider_map SET match_id=? WHERE match_id=?", (keeper, dup))
                for table in ("predictions", "odds", "corners", "match_provider_map",
                              "match_research", "player_goal_predictions", "standings_mismatches"):
                    try:
                        conn.execute(f"DELETE FROM {table} WHERE match_id=?", (dup,))
                    except Exception:
                        pass  # table may not exist in older databases
                conn.execute("DELETE FROM matches WHERE id=?", (dup,))
                merged_matches += 1
        conn.commit()

        print(f"\nmerged {merged_leagues} duplicate leagues and {merged_matches} duplicate fixtures")
        print(f"leagues now: {conn.execute('SELECT COUNT(*) c FROM leagues').fetchone()['c']}")
        print(f"matches now: {conn.execute('SELECT COUNT(*) c FROM matches').fetchone()['c']}")
        print(f"\nbackup kept at {backup}")
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
