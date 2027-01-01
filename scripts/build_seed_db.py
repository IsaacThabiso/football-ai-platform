"""Build data/seed/football-seed.db from the live database.

    python scripts/build_seed_db.py                 # default windows
    python scripts/build_seed_db.py --days 730      # more history
    python scripts/build_seed_db.py --dry-run       # measure, write nothing

The seed exists so a host with no accumulated state has something to serve the
moment it boots - see main.py::_restore_seed_if_empty. It is a SERVING corpus,
not a training one: the full database is 669MB and the overwhelming majority of
that is history the website never reads.

Until now the seed was built by hand, which is why nothing recorded what was in
it or how to make another one. The rules are here instead.

WHAT COMES ACROSS, and why:

  reference tables      Whole. Leagues, teams, players, standings, the provider
                        maps and model_registry are small, and a missing row
                        here breaks a page rather than degrading it. model_registry
                        in particular decides what may serve at all.

  matches               A trailing window, plus EVERY future fixture regardless
                        of date. History is what team features are computed
                        from, so this window is the direct lever on how many
                        fixtures show "thin history" on a fresh host.

  per-match data        Only rows belonging to a match that came across.
                        Copying these unfiltered is what would make the file
                        enormous - odds alone is 1.47M rows.

  odds                  A SHORTER window than matches. A price quoted on a game
                        played eighteen months ago is dead weight: nothing reads
                        it, and it is the single largest table in the database.

WHAT IS LEFT OUT:

  api_usage_log         Quota accounting for THIS machine's keys. It means
                        nothing on another host, and the fewer places that
                        touch key-adjacent records the better (CLAUDE.md).
  agent_runs, job_runs  Operational history of this machine's scheduler.
  live_scores           Ephemeral by definition; repopulated within minutes.

SIZE. GitHub refuses any file over 100MB outright and warns past 50MB, so this
refuses to write a seed above --max-mb rather than letting a push fail after
the fact. Raising the window is the intended way to spend that budget.
"""

import argparse
import os
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEFAULT_OUT = ROOT / "data" / "seed" / "football-seed.db"

# Copied whole. Every one of these is small and load-bearing.
REFERENCE_TABLES = (
    "leagues",
    "teams",
    "players",
    "venues",
    "standings",
    "model_registry",
    "league_provider_map",
    "league_refresh_state",
    "team_provider_map",
    "entity_resolutions",
    "player_season_stats",
    "ingest_state",
    # Copied whole rather than scoped to the match window: it is keyed on
    # PLAYER, not match, and players come across whole. Small (one open row per
    # player, plus a closed one per move) and load-bearing - it is what answers
    # "which club did he score that for" after a transfer, and without it a
    # fresh host cannot tell a move from a duplicate, which is the failure the
    # table was added to end.
    "player_team_history",
)

# Copied only for matches inside the window. Each maps to the column naming the
# match, because not all of them call it match_id.
MATCH_SCOPED_TABLES = {
    "corners": "match_id",
    "match_stats": "match_id",
    "match_features": "match_id",
    "match_provider_map": "match_id",
    "match_research": "match_id",
    "predictions": "match_id",
    "player_goal_predictions": "match_id",
    "player_match_stats": "match_id",
    "standings_mismatches": "match_id",
}

# Deliberately absent from both lists above. See the module docstring.
EXCLUDED_TABLES = ("api_usage_log", "agent_runs", "job_runs", "live_scores", "sqlite_sequence")


def _table_columns(conn: sqlite3.Connection, table: str, schema: str = "main") -> list[str]:
    return [r[1] for r in conn.execute(f"PRAGMA {schema}.table_info('{table}')")]


def _copy(conn: sqlite3.Connection, table: str, where: str = "") -> int:
    """Copy src.<table> into main.<table>, naming columns explicitly.

    Explicit columns rather than INSERT ... SELECT *, because that form is
    correct only while both schemas list their columns in the same order. They
    do today; a column added to the middle of a CREATE TABLE would silently
    shift every value one place to the left, which is the kind of corruption
    that shows up as nonsense probabilities weeks later.
    """
    src_cols = _table_columns(conn, table, "src")
    dst_cols = _table_columns(conn, table, "main")
    shared = [c for c in src_cols if c in dst_cols]
    if not shared:
        return 0
    cols = ", ".join(f'"{c}"' for c in shared)
    conn.execute(f"INSERT OR IGNORE INTO main.{table} ({cols}) SELECT {cols} FROM src.{table} {where}")
    return conn.execute(f"SELECT count(*) FROM main.{table}").fetchone()[0]


def build(source: Path, out: Path, days: int, odds_days: int, max_mb: int, dry_run: bool) -> int:
    if not source.exists():
        print(f"source database not found: {source}", file=sys.stderr)
        return 1

    # init_db is the ONLY thing allowed to create tables (CLAUDE.md), so the
    # seed gets its schema the same way every other database does - which also
    # means a schema change reaches the seed automatically instead of leaving it
    # a shape nothing else has.
    tmp_dir = Path(tempfile.mkdtemp(prefix="seed-build-"))
    tmp_db = tmp_dir / "football-seed.db"
    try:
        from core.db import init_db

        init_db(tmp_db)

        conn = sqlite3.connect(tmp_db)
        conn.execute("PRAGMA foreign_keys=OFF")
        conn.execute("ATTACH DATABASE ? AS src", (str(source),))

        src_tables = {r[0] for r in conn.execute(
            "SELECT name FROM src.sqlite_master WHERE type='table'")}
        dst_tables = {r[0] for r in conn.execute(
            "SELECT name FROM main.sqlite_master WHERE type='table'")}

        unhandled = src_tables - dst_tables - set(EXCLUDED_TABLES)
        if unhandled:
            print(f"note: present in the source but not in the schema, skipped: {sorted(unhandled)}")
        known = set(REFERENCE_TABLES) | set(MATCH_SCOPED_TABLES) | set(EXCLUDED_TABLES) | {"matches", "odds"}
        unclassified = (src_tables & dst_tables) - known
        if unclassified:
            # A new table must be classified deliberately. Defaulting either way
            # is wrong: copying it whole can balloon the file, and dropping it
            # silently ships a seed missing something a page reads.
            print(f"ERROR: unclassified table(s) {sorted(unclassified)} - add them to "
                  f"REFERENCE_TABLES, MATCH_SCOPED_TABLES or EXCLUDED_TABLES", file=sys.stderr)
            return 2

        report: list[tuple[str, int]] = []

        for t in REFERENCE_TABLES:
            if t in src_tables:
                report.append((t, _copy(conn, t)))

        # Every future fixture, plus a trailing window of finished ones. The
        # OR is what stops a short window from hiding the upcoming matches the
        # dashboard exists to show.
        n = _copy(conn, "matches",
                  f"WHERE date(match_date) >= date('now', '-{days} days') "
                  f"OR date(match_date) >= date('now')")
        report.append(("matches", n))

        for t, col in MATCH_SCOPED_TABLES.items():
            if t in src_tables:
                report.append((t, _copy(
                    conn, t, f"WHERE {col} IN (SELECT id FROM main.matches)")))

        if "odds" in src_tables:
            report.append(("odds", _copy(
                conn, "odds",
                "WHERE match_id IN (SELECT id FROM main.matches WHERE "
                f"date(match_date) >= date('now', '-{odds_days} days'))")))

        conn.commit()
        conn.execute("DETACH DATABASE src")
        conn.execute("VACUUM")
        conn.close()

        size_mb = tmp_db.stat().st_size / 1048576
        width = max(len(t) for t, _ in report)
        print(f"\n{'table':{width}}  rows")
        for t, c in sorted(report):
            print(f"{t:{width}}  {c:>9,}")
        print(f"\nmatch window: {days} days   odds window: {odds_days} days")
        print(f"size: {size_mb:.1f} MB (ceiling {max_mb} MB)")

        if size_mb > max_mb:
            print(f"\nREFUSED: {size_mb:.1f} MB exceeds the {max_mb} MB ceiling. "
                  f"Lower --days/--odds-days, or raise --max-mb if you are sure "
                  f"(GitHub blocks files over 100MB outright).", file=sys.stderr)
            return 3
        if size_mb > 50:
            print("note: over 50MB - GitHub will warn on push but accept it.")

        if dry_run:
            print("\n--dry-run: nothing written.")
            return 0

        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(tmp_db), str(out))
        print(f"\nwrote {out} ({size_mb:.1f} MB)")
        return 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", type=Path, default=None,
                   help="live database to read (default: the configured FOOTBALL_DB_PATH)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    # 730/7 measured against the 669MB live database: 77.9MB, holding 37,341
    # matches and 35,529 precomputed feature rows. Both numbers were chosen by
    # measuring, not guessing - 1095 days produces 92.5MB, which fits git but
    # sits close enough to GitHub's hard 100MB refusal that the next refresh
    # would breach it. A 30-day odds window costs 619,347 rows and 65MB on its
    # own, for prices no page reads.
    p.add_argument("--days", type=int, default=730,
                   help="trailing window of finished matches to keep (default: 730, ~2 seasons). "
                        "Future fixtures are always kept regardless. This is the lever on how "
                        "many fixtures show 'thin history' on a fresh host.")
    p.add_argument("--odds-days", type=int, default=7,
                   help="trailing window of odds (default: 7). Old prices are dead weight.")
    p.add_argument("--max-mb", type=int, default=90,
                   help="refuse to write a seed larger than this (default: 90; GitHub blocks 100)")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    source = a.source or Path(os.getenv("FOOTBALL_DB_PATH") or (ROOT / "football.db"))
    return build(source.resolve(), a.out, a.days, a.odds_days, a.max_mb, a.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
