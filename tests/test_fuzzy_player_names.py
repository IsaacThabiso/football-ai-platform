"""Near-miss player names: proposed for review, never merged.

The exact-name pass groups on normalized_name, so a MISSPELLING escapes it.
After that pass ran on the live database, Guirassy still sat as three rows -
"Sehrou Guirassy" and "Serhou Guirassy" both at Borussia Dortmund, plus "Herba
Guirassy" at Nantes. The first two are one man with a transposition, and his
goal record stayed split exactly the way Harry Kane's had been.

The reason this pass only PROPOSES is visible in its own live output. Sorted by
score, the top matches include:

    Sehrou Guirassy ~ Serhou Guirassy    93%   both Borussia Dortmund
    Sergi Gomez     ~ Sergio Gomez       96%   different clubs
    Pablo Mari      ~ Pablo Marin        95%   different clubs
    Dean Henderson  ~ Ewan Henderson     93%   different clubs

Sergi and Sergio Gómez are two real footballers, and they score HIGHER than the
pair we actually want. Any threshold that caught Guirassy automatically would
have welded them into one player and pooled their goals, permanently. So the
score decides what to ASK, and a human decides what to merge.
"""

import pytest

from scripts.merge_duplicate_players import (
    FUZZY_KIND,
    FUZZY_MIN_LENGTH,
    FUZZY_MIN_RATIO,
    _blocking_key,
    find_similar_names,
)
from tests.conftest import make_league, make_team


@pytest.fixture
def clubs(db_conn):
    league = make_league(db_conn)
    return {"dortmund": make_team(db_conn, "Borussia Dortmund", league),
            "nantes": make_team(db_conn, "Nantes", league),
            "espanyol": make_team(db_conn, "Espanyol", league)}


def _player(conn, name, team_id, normalized=None):
    from ingestion.common import normalize
    cur = conn.execute(
        "INSERT INTO players (name, normalized_name, team_id, source_provider) "
        "VALUES (?,?,?,'bzzoiro')", (name, normalized or normalize(name), team_id))
    conn.commit()
    return cur.lastrowid


def _pairs(conn):
    return {tuple(sorted((p["a"]["name"], p["b"]["name"]))) for p in find_similar_names(conn)}


class TestItFindsTheMisspelling:
    def test_a_transposed_first_name_at_the_same_club_is_proposed(self, db_conn, clubs):
        """The case that motivated this. Two spellings, one man, one club - and
        the exact pass cannot see it because the names genuinely differ."""
        _player(db_conn, "Sehrou Guirassy", clubs["dortmund"])
        _player(db_conn, "Serhou Guirassy", clubs["dortmund"])
        assert ("Sehrou Guirassy", "Serhou Guirassy") in _pairs(db_conn)

    def test_a_surname_typo_is_still_blocked_together(self, db_conn, clubs):
        # Blocking on the first four characters of the surname has to survive a
        # typo in the surname itself, not just the first name.
        _player(db_conn, "Serhou Guirassy", clubs["dortmund"])
        _player(db_conn, "Serhou Guirassi", clubs["dortmund"])
        assert _blocking_key("serhou guirassy") == _blocking_key("serhou guirassi")
        assert len(find_similar_names(db_conn)) == 1

    def test_identical_names_are_left_to_the_exact_pass(self, db_conn, clubs):
        # Otherwise every duplicate would be reported twice, in two different
        # queues, with two different remedies.
        _player(db_conn, "Serhou Guirassy", clubs["dortmund"])
        _player(db_conn, "Serhou Guirassy", clubs["nantes"])
        assert find_similar_names(db_conn) == []

    def test_a_same_club_pair_outranks_a_different_club_one(self, db_conn, clubs):
        """Ordering is the whole value of the queue - a human works down it, so
        the near-certain cases have to arrive first."""
        _player(db_conn, "Sergi Gomez", clubs["espanyol"])
        _player(db_conn, "Sergio Gomez", clubs["nantes"])
        _player(db_conn, "Sehrou Guirassy", clubs["dortmund"])
        _player(db_conn, "Serhou Guirassy", clubs["dortmund"])
        first = find_similar_names(db_conn)[0]
        assert first["same_club"] is True
        assert "Guirassy" in first["a"]["name"]


class TestItRefusesToDecide:
    def test_two_real_players_are_reported_not_merged(self, db_conn, clubs):
        """Sergi Gómez and Sergio Gómez score 96% - HIGHER than the Guirassy
        pair this pass exists for. It reports them; it must never act."""
        a = _player(db_conn, "Sergi Gomez", clubs["espanyol"])
        b = _player(db_conn, "Sergio Gomez", clubs["nantes"])
        proposals = find_similar_names(db_conn)
        assert len(proposals) == 1
        # Both rows survive: this function returns findings, it does not write.
        assert db_conn.execute("SELECT count(*) FROM players").fetchone()[0] == 2
        assert {a, b} == {proposals[0]["a"]["id"], proposals[0]["b"]["id"]}

    def test_it_writes_nothing_at_all(self, db_conn, clubs):
        _player(db_conn, "Sehrou Guirassy", clubs["dortmund"])
        _player(db_conn, "Serhou Guirassy", clubs["dortmund"])
        find_similar_names(db_conn)
        assert db_conn.execute(
            "SELECT count(*) FROM entity_resolutions").fetchone()[0] == 0

    def test_the_queue_is_a_separate_kind_from_exact_duplicates(self):
        # A human answering "are these one person" needs to know whether the
        # names matched exactly or only nearly - the two questions have very
        # different priors.
        assert FUZZY_KIND != "player_identity"


class TestThresholds:
    def test_short_names_are_excluded(self, db_conn, clubs):
        """Single-name Brazilian players would pair with each other on almost
        any threshold, and this database holds several of each."""
        _player(db_conn, "Allan", clubs["dortmund"])
        _player(db_conn, "Alan", clubs["nantes"])
        assert find_similar_names(db_conn) == []
        assert FUZZY_MIN_LENGTH >= 6

    def test_unrelated_names_are_not_proposed(self, db_conn, clubs):
        _player(db_conn, "Kevin van Veen", clubs["dortmund"])
        _player(db_conn, "Mikael Ishak", clubs["nantes"])
        assert find_similar_names(db_conn) == []

    def test_the_threshold_is_demanding(self):
        # Low enough and the queue fills with noise nobody reads, which is the
        # same as having no queue.
        assert FUZZY_MIN_RATIO >= 0.85
