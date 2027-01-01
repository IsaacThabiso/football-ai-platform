"""One-time import of reusable history from _legacy_backup/football.db into the
fresh schema - this is what gives Phase 1's freshly trained models real depth
on day one instead of zero, without waiting on live API keys.

Scope: FINISHED matches (with scores) and corners, re-validated against the
new is_validated rule so legacy corrupted 0-0 readings don't poison the new
training set. Legacy odds/predictions are NOT imported - odds are low-value
for retraining outcome models (labels come from scores, not odds) and legacy
predictions were literally the source of the write-on-GET duplication bug
being fixed by this rebuild, so they're not worth carrying forward.
"""

import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.db import get_connection
from ingestion.common import resolve_league, resolve_team, upsert_match

LEGACY_DB_PATH = Path(__file__).resolve().parent.parent / "_legacy_backup" / "football.db"


def _extract_country_and_league(row: sqlite3.Row) -> tuple[str | None, str]:
    country, league_name = None, row["league"] or "Unknown"
    try:
        data = json.loads(row["match_data"]) if row["match_data"] else {}
        country = (data.get("area") or {}).get("name")
        league_name = (data.get("competition") or {}).get("name") or league_name
    except (json.JSONDecodeError, TypeError):
        pass
    return country, league_name


def backfill_matches(legacy: sqlite3.Connection, conn: sqlite3.Connection) -> dict[int, int]:
    legacy_teams = {r["id"]: r["name"] for r in legacy.execute("SELECT id, name FROM teams")}
    legacy_to_new_match_id: dict[int, int] = {}

    rows = legacy.execute(
        "SELECT * FROM matches WHERE status='FINISHED' AND home_score IS NOT NULL AND away_score IS NOT NULL"
    ).fetchall()

    for i, row in enumerate(rows):
        home_name = legacy_teams.get(row["home_team_id"])
        away_name = legacy_teams.get(row["away_team_id"])
        if not home_name or not away_name:
            continue

        country, league_name = _extract_country_and_league(row)
        league_id = resolve_league(conn, country, league_name, "legacy_import")
        home_id = resolve_team(conn, home_name, league_id, "legacy_import")
        away_id = resolve_team(conn, away_name, league_id, "legacy_import")

        new_match_id = upsert_match(
            conn, league_id, home_id, away_id, row["match_date"], "FINISHED",
            "legacy_import", f"legacy:{row['id']}", season=row["season"],
            home_score=row["home_score"], away_score=row["away_score"],
        )
        legacy_to_new_match_id[row["id"]] = new_match_id

        if (i + 1) % 2000 == 0:
            conn.commit()
            print(f"  ...{i + 1}/{len(rows)} matches imported")

    conn.commit()
    return legacy_to_new_match_id


def backfill_corners(legacy: sqlite3.Connection, conn: sqlite3.Connection, legacy_to_new_match_id: dict[int, int]) -> dict:
    stats = {"validated": 0, "rejected": 0, "no_match_mapping": 0}
    rows = legacy.execute("SELECT match_id, home_corners, away_corners FROM corners").fetchall()
    for row in rows:
        new_match_id = legacy_to_new_match_id.get(row["match_id"])
        if new_match_id is None:
            stats["no_match_mapping"] += 1
            continue

        home_c, away_c = row["home_corners"], row["away_corners"]
        is_valid = home_c is not None and away_c is not None and not (home_c == 0 and away_c == 0)
        note = None if is_valid else "rejected: 0-0 corners on a FINISHED match (known corruption pattern)" \
            if home_c == 0 and away_c == 0 else "missing corner values"

        conn.execute(
            "INSERT INTO corners (match_id, home_corners, away_corners, source_provider, is_validated, validation_notes) "
            "VALUES (?,?,?,?,?,?) ON CONFLICT(match_id, source_provider) DO NOTHING",
            (new_match_id, home_c, away_c, "legacy_import", int(is_valid), note),
        )
        stats["validated" if is_valid else "rejected"] += 1
    conn.commit()
    return stats


def main():
    if not LEGACY_DB_PATH.exists():
        print(f"No legacy database found at {LEGACY_DB_PATH} - nothing to backfill.")
        return

    legacy = sqlite3.connect(str(LEGACY_DB_PATH))
    legacy.row_factory = sqlite3.Row
    conn = get_connection()

    try:
        print("Importing finished matches...")
        legacy_to_new_match_id = backfill_matches(legacy, conn)
        print(f"Imported {len(legacy_to_new_match_id)} matches.")

        print("Importing corners (re-validated)...")
        corner_stats = backfill_corners(legacy, conn, legacy_to_new_match_id)
        print(f"Corners: {corner_stats}")
    finally:
        legacy.close()
        conn.close()


if __name__ == "__main__":
    main()
