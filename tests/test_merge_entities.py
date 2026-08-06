"""Duplicate-entity detection for the one-time registry cleanup.

Every case here is one the detector originally got WRONG against the live
database. A false positive merges two real clubs' histories into one row, which
is silent and unrecoverable without the backup, so the tests are weighted toward
proving the guards refuse rather than proving they merge.
"""

import sqlite3

import pytest

from scripts.merge_duplicate_leagues import (
    _reserve_marker,
    _unmatched_any,
    find_shadow_leagues,
    find_variant_teams,
)


class TestUnmatchedAny:
    def test_counts_short_tokens_the_fduk_matcher_ignores(self):
        # The whole point of this helper: "pb" is two characters, so
        # _pair_match treats it as noise and would merge Botafogo-PB into
        # Botafogo. Here it must count.
        assert _unmatched_any(["botafogo", "pb"], ["botafogo"]) == 1

    def test_zero_when_fully_accounted_for(self):
        assert _unmatched_any(["koln"], ["koln"]) == 0
        assert _unmatched_any(["bochum"], ["bochum"]) == 0

    def test_prefix_still_counts_as_matched(self):
        assert _unmatched_any(["man"], ["manchester"]) == 0


class TestReserveMarker:
    @pytest.mark.parametrize("name,expected", [
        ("Colorado Rapids 2", "2"),
        ("CF Villarreal C", "c"),
        ("Real Madrid", None),
        ("Bayern Munich II", "ii"),
    ])
    def test_marker(self, name, expected):
        assert _reserve_marker(name) == expected


@pytest.fixture()
def conn():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.executescript(
        """
        CREATE TABLE leagues (id INTEGER PRIMARY KEY, name TEXT, country TEXT,
                              display_name TEXT, normalized_key TEXT, tier INTEGER);
        CREATE TABLE teams (id INTEGER PRIMARY KEY, name TEXT, country TEXT, league_id INTEGER);
        CREATE TABLE matches (id INTEGER PRIMARY KEY AUTOINCREMENT, league_id INTEGER,
                              home_team_id INTEGER, away_team_id INTEGER);
        """
    )
    return c


def add_league(conn, lid, name, country):
    conn.execute("INSERT INTO leagues (id, name, country, display_name, normalized_key, tier) "
                 "VALUES (?,?,?,?,?,3)", (lid, name, country, f"{country}: {name}", f"{country}|{name}".lower()))


def add_team(conn, tid, name):
    conn.execute("INSERT INTO teams (id, name) VALUES (?,?)", (tid, name))


def play(conn, league_id, home, away, times=1):
    for _ in range(times):
        conn.execute("INSERT INTO matches (league_id, home_team_id, away_team_id) VALUES (?,?,?)",
                     (league_id, home, away))


class TestShadowLeagues:
    def test_merges_unknown_shadow_with_club_overlap(self, conn):
        add_league(conn, 1, "Eliteserien", "Norway")
        add_league(conn, 2, "Eliteserien", "Unknown")
        for tid in range(10, 18):
            add_team(conn, tid, f"Club {tid}")
        for i in range(10, 17):
            play(conn, 1, i, i + 1)
            play(conn, 2, i, i + 1)
        proposals = find_shadow_leagues(conn)
        assert len(proposals) == 1
        assert (proposals[0]["keep"], proposals[0]["drop"]) == (1, 2)

    def test_refuses_when_the_clubs_are_different(self, conn):
        # Same name, no shared clubs - "Unknown: Premier League" carries matches
        # that may belong to any country, and England's is not a safe default.
        add_league(conn, 1, "Premier League", "England")
        add_league(conn, 2, "Premier League", "Unknown")
        for tid in range(10, 20):
            add_team(conn, tid, f"Club {tid}")
        for i in range(10, 14):
            play(conn, 1, i, i + 1)
        for i in range(15, 19):
            play(conn, 2, i, i + 1)
        assert find_shadow_leagues(conn) == []

    def test_never_crosses_a_gender_boundary(self, conn):
        # "Allsvenskan Women" and "allsvenskan" share every club in the live
        # database and are still different competitions.
        add_league(conn, 1, "Allsvenskan Women", "Sweden")
        add_league(conn, 2, "Allsvenskan", "Unknown")
        for tid in range(10, 18):
            add_team(conn, tid, f"Club {tid}")
        for i in range(10, 17):
            play(conn, 1, i, i + 1)
            play(conn, 2, i, i + 1)
        assert find_shadow_leagues(conn) == []

    def test_two_named_leagues_are_never_touched(self, conn):
        add_league(conn, 1, "Premier League", "England")
        add_league(conn, 2, "Premier League", "Bhutan")
        assert find_shadow_leagues(conn) == []


class TestVariantTeams:
    def _busy(self, conn, tid, other, league=1, times=12):
        play(conn, league, tid, other, times)

    def test_merges_the_fc_suffix_duplicate(self, conn):
        add_team(conn, 1, "Chelsea")
        add_team(conn, 2, "Chelsea FC")
        add_team(conn, 3, "Arsenal")
        self._busy(conn, 1, 3)
        self._busy(conn, 2, 3)
        merges, _review = find_variant_teams(conn)
        assert [(m["keep"], m["drop"]) for m in merges] == [(1, 2)]

    def test_refuses_a_brazilian_state_suffix(self, conn):
        # Botafogo (Rio) and Botafogo-PB (Paraíba) are different clubs. The
        # detector proposed this merge before _unmatched_any existed.
        add_team(conn, 1, "Botafogo")
        add_team(conn, 2, "Botafogo-PB")
        add_team(conn, 3, "Flamengo")
        self._busy(conn, 1, 3)
        self._busy(conn, 2, 3)
        merges, review = find_variant_teams(conn)
        assert merges == []
        assert review == []

    def test_refuses_a_reserve_side(self, conn):
        # _tokens drops bare digits, so "Colorado Rapids 2" reduces to exactly
        # the tokens of "Colorado Rapids".
        add_team(conn, 1, "Colorado Rapids")
        add_team(conn, 2, "Colorado Rapids 2")
        add_team(conn, 3, "LA Galaxy")
        self._busy(conn, 1, 3)
        self._busy(conn, 2, 3)
        merges, review = find_variant_teams(conn)
        assert merges == []
        assert review == []

    def test_two_clubs_that_played_each_other_are_never_merged(self, conn):
        add_team(conn, 1, "Manchester United")
        add_team(conn, 2, "Manchester United FC")
        play(conn, 1, 1, 2, times=12)
        merges, review = find_variant_teams(conn)
        assert merges == []
        assert review == []

    def test_thin_history_goes_to_review_not_to_the_merge_list(self, conn):
        # "FC Hertha 03" is a different club from Hertha BSC, and one match is
        # no evidence either way - so a human decides.
        add_team(conn, 1, "Hertha")
        add_team(conn, 2, "Hertha")
        add_team(conn, 3, "Bayern")
        self._busy(conn, 1, 3)
        play(conn, 1, 2, 3, times=1)
        merges, review = find_variant_teams(conn)
        assert merges == []
        assert len(review) == 1
        assert review[0]["drop"] == 2


class TestMatchReferencingTablesAreComplete:
    """The merge must know every table keyed on match_id.

    match_features was missing from the list, and applying the merge left 8,243
    orphaned feature rows - features the trainer would read for matches that no
    longer exist. Every other child table was repointed correctly, which is what
    made the gap hard to see: the failure was one table wide.

    Derived from the schema rather than restated, so a table added later is
    caught here instead of by the next merge.
    """

    def test_no_match_id_table_is_missing_from_the_list(self, db_conn):
        from scripts.merge_duplicate_leagues import _MATCH_REFERENCING_TABLES

        tables = [
            r["name"] for r in db_conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
        ]
        with_match_id = {
            t for t in tables
            if any(c["name"] == "match_id" for c in db_conn.execute(f"PRAGMA table_info({t})"))
        }
        # `matches` itself is the parent, not a child.
        missing = with_match_id - set(_MATCH_REFERENCING_TABLES) - {"matches"}
        assert not missing, (
            f"tables keyed on match_id that the merge would orphan: {sorted(missing)}")

    def test_the_list_names_only_real_tables(self, db_conn):
        """A typo here would silently skip a table rather than fail."""
        from scripts.merge_duplicate_leagues import _MATCH_REFERENCING_TABLES

        tables = {
            r["name"] for r in db_conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert not set(_MATCH_REFERENCING_TABLES) - tables
