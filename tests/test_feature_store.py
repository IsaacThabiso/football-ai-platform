"""The feature store must be fast AND incapable of serving the wrong numbers.

Speed is the reason it exists; correctness is the reason it can be trusted. A
stale feature store trains models on inputs that no longer mean what their names
say, and nothing downstream would notice - so the hash-invalidation behaviour is
pinned harder here than the caching is.
"""

import json

from features import feature_store
from features.feature_store import (
    FEATURE_HASH,
    load_many,
    pending_count,
    prune_stale,
    refresh_features,
)
from features.team_features import FEATURE_COLUMNS
from tests.conftest import make_league, make_match, make_team


def _corpus(conn, n=6):
    league_id = make_league(conn)
    home = make_team(conn, "A", league_id)
    away = make_team(conn, "B", league_id)
    ids = [make_match(conn, league_id, home, away, f"2026-01-{i+1:02d}T15:00:00Z",
                      home_score=2, away_score=1, home_score_ht=1, away_score_ht=0)
           for i in range(n)]
    conn.commit()
    return ids


class TestRefresh:
    def test_stores_every_finished_match(self, db_conn):
        ids = _corpus(db_conn)
        stats = refresh_features(db_conn)
        assert stats["stored"] == len(ids)
        assert stats["failed"] == 0
        assert pending_count(db_conn) == 0

    def test_is_incremental_not_a_full_rebuild(self, db_conn):
        _corpus(db_conn)
        refresh_features(db_conn)
        assert refresh_features(db_conn)["considered"] == 0, "already-stored matches were rebuilt"

    def test_respects_a_limit_so_a_pass_stays_bounded(self, db_conn):
        _corpus(db_conn, n=6)
        assert refresh_features(db_conn, limit=2)["stored"] == 2
        assert pending_count(db_conn) == 4

    def test_scheduled_matches_are_not_stored(self, db_conn):
        league_id = make_league(db_conn)
        make_match(db_conn, league_id, make_team(db_conn, "A", league_id),
                   make_team(db_conn, "B", league_id), "2026-06-01T15:00:00Z", status="SCHEDULED")
        db_conn.commit()
        assert refresh_features(db_conn)["stored"] == 0


class TestRoundTrip:
    def test_stored_features_match_the_freshly_built_ones(self, db_conn):
        from features.team_features import build_match_features
        ids = _corpus(db_conn)
        refresh_features(db_conn)
        stored = load_many(db_conn)[ids[-1]]
        built = build_match_features(db_conn, ids[-1])
        for column in FEATURE_COLUMNS:
            assert abs(stored[column] - float(built[column] or 0.0)) < 1e-3, column

    def test_every_feature_column_survives_the_round_trip(self, db_conn):
        ids = _corpus(db_conn)
        refresh_features(db_conn)
        assert set(load_many(db_conn)[ids[0]]) == set(FEATURE_COLUMNS)

    def test_loading_a_subset_returns_only_that_subset(self, db_conn):
        ids = _corpus(db_conn)
        refresh_features(db_conn)
        assert set(load_many(db_conn, [ids[0], ids[1]])) == {ids[0], ids[1]}

    def test_loading_an_empty_subset_asks_nothing_of_the_database(self, db_conn):
        assert load_many(db_conn, []) == {}


class TestStaleness:
    def test_a_changed_feature_set_invalidates_every_row(self, db_conn, monkeypatch):
        """The failure this guards is silent: values stored against 90 columns,
        read back against 91, every name shifted by one, models trained on
        numbers that do not mean what they claim."""
        _corpus(db_conn)
        refresh_features(db_conn)
        assert pending_count(db_conn) == 0

        monkeypatch.setattr(feature_store, "FEATURE_HASH", "different0000")
        assert pending_count(db_conn) == 6, "rows from an older feature set were treated as current"
        assert load_many(db_conn) == {}, "a stale row was served as if it were current"

    def test_the_hash_actually_tracks_the_column_list(self):
        import hashlib
        expected = hashlib.sha256(",".join(FEATURE_COLUMNS).encode()).hexdigest()[:12]
        assert FEATURE_HASH == expected

    def test_prune_removes_stale_rows_and_keeps_current_ones(self, db_conn):
        ids = _corpus(db_conn)
        refresh_features(db_conn)
        # Age one existing row rather than inventing a match_id - the table has
        # a foreign key to matches, and a test that fabricates one would be
        # testing a state the database cannot reach.
        db_conn.execute("UPDATE match_features SET feature_hash='oldhash00000' WHERE match_id=?",
                        (ids[0],))
        db_conn.commit()
        assert prune_stale(db_conn) == 1
        assert db_conn.execute("SELECT COUNT(*) FROM match_features").fetchone()[0] == len(ids) - 1


class TestStorageShape:
    def test_values_are_a_positional_array_not_an_object(self, db_conn):
        """Repeating 90 key names on 214k rows would roughly triple the size.
        Positional storage is only safe because the hash pins the order."""
        ids = _corpus(db_conn)
        refresh_features(db_conn)
        blob = db_conn.execute("SELECT feature_values FROM match_features WHERE match_id=?",
                               (ids[0],)).fetchone()[0]
        decoded = json.loads(blob)
        assert isinstance(decoded, list)
        assert len(decoded) == len(FEATURE_COLUMNS)

    def test_no_none_reaches_storage(self, db_conn):
        ids = _corpus(db_conn)
        refresh_features(db_conn)
        for value in json.loads(db_conn.execute(
                "SELECT feature_values FROM match_features WHERE match_id=?", (ids[0],)).fetchone()[0]):
            assert isinstance(value, (int, float))
