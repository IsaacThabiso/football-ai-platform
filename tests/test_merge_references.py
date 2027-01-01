"""The merge tool's reference list must match the schema, or a merge aborts.

_repoint_team moves every reference off the losing row and then DELETES it. A
foreign key the list does not know about is not a cosmetic omission: the delete
is refused, the exception unwinds, and the whole merge rolls back having done
nothing - after taking a full database backup.

That happened. player_team_history was added to core/db.py with a
`REFERENCES teams(id)` and not added to _TEAM_REFERENCING_COLUMNS, and the
94-club affix merge died on the first delete. The schema is the authority here,
so this asks it directly rather than restating the list.
"""

import pytest

from scripts.merge_duplicate_leagues import _TEAM_REFERENCING_COLUMNS


def _foreign_keys_to(conn, target: str) -> set[tuple[str, str]]:
    """Every (table, column) in the live schema pointing at `target`."""
    found = set()
    for (table,) in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%'").fetchall():
        for fk in conn.execute(f"PRAGMA foreign_key_list('{table}')").fetchall():
            if fk["table"] == target:
                found.add((table, fk["from"]))
    return found


class TestTeamReferences:
    def test_every_foreign_key_to_teams_is_covered(self, db_conn):
        """The regression, stated as an invariant.

        Adding a table that references teams(id) without adding it here breaks
        the merge tool at the moment it is least convenient - mid-run, after the
        backup, having already repointed some rows.
        """
        declared = {(t, c) for t, c in _TEAM_REFERENCING_COLUMNS}
        actual = _foreign_keys_to(db_conn, "teams")
        # matches is handled explicitly by _repoint_team, ahead of this list,
        # because both of its columns point at teams and it is repointed rather
        # than swept.
        actual -= {("matches", "home_team_id"), ("matches", "away_team_id")}
        missing = actual - declared
        assert not missing, (
            f"these reference teams(id) but _repoint_team will not move them, "
            f"so deleting the losing row will fail: {sorted(missing)}")

    def test_the_list_names_no_table_that_does_not_exist(self, db_conn):
        # A stale entry is harmless at runtime - _repoint_team swallows the
        # error - but it hides the fact that the list has stopped describing
        # the schema.
        tables = {r[0] for r in db_conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        unknown = {t for t, _ in _TEAM_REFERENCING_COLUMNS if t not in tables}
        assert not unknown, f"listed but not in the schema: {sorted(unknown)}"

    def test_player_team_history_is_covered(self, db_conn):
        # Named explicitly: this is the one that actually broke, and a general
        # invariant is easy to weaken by accident.
        assert ("player_team_history", "team_id") in _TEAM_REFERENCING_COLUMNS
