"""Kaggle club matching and appearance aggregation.

Club identity is the risk, exactly as it was for football-data.co.uk: these are
transfermarkt names being mapped onto a registry that has already been
de-duplicated once, and a wrong match would attach another club's squad value
and scoring rates.
"""

import sqlite3

import pytest

from ingestion.kaggle_import import MIN_MINUTES_FOR_RATE, _match_clubs, _to_float, _to_int


@pytest.fixture()
def conn():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.executescript(
        """
        CREATE TABLE leagues (id INTEGER PRIMARY KEY, country TEXT);
        CREATE TABLE teams (id INTEGER PRIMARY KEY, name TEXT, league_id INTEGER);
        """
    )
    c.execute("INSERT INTO leagues (id, country) VALUES (1,'England'), (2,'Germany'), (3,'Belgium')")
    return c


def add(conn, tid, name, league_id):
    conn.execute("INSERT INTO teams (id, name, league_id) VALUES (?,?,?)", (tid, name, league_id))


COMPETITIONS = {"GB1": "England", "L1": "Germany", "BE1": "Belgium"}


class TestCoercion:
    @pytest.mark.parametrize("raw,expected", [
        ("1,250,000", 1250000), ("500000", 500000), ("", None), (None, None), ("n/a", None),
    ])
    def test_to_int(self, raw, expected):
        assert _to_int(raw) == expected

    def test_to_float(self):
        assert _to_float("25.3") == 25.3
        assert _to_float("") is None


class TestMatchClubs:
    def test_matches_within_the_right_country(self, conn):
        add(conn, 10, "Arminia Bielefeld", 2)
        clubs = [{"club_id": "10", "name": "Arminia Bielefeld", "domestic_competition_id": "L1"}]
        assert _match_clubs(conn, clubs, COMPETITIONS) == {"10": 10}

    def test_does_not_reach_across_countries(self, conn):
        # A same-named club in another country is a different club.
        add(conn, 10, "Arminia Bielefeld", 2)
        clubs = [{"club_id": "10", "name": "Arminia Bielefeld", "domestic_competition_id": "GB1"}]
        assert _match_clubs(conn, clubs, COMPETITIONS) == {}

    def test_never_invents_a_team(self, conn):
        # This source enriches clubs we already predict. Creating teams from it
        # would re-fragment a registry that was just de-duplicated.
        clubs = [{"club_id": "99", "name": "Some Unknown FC", "domestic_competition_id": "GB1"}]
        assert _match_clubs(conn, clubs, COMPETITIONS) == {}
        assert conn.execute("SELECT COUNT(*) FROM teams").fetchone()[0] == 0

    def test_distinctive_word_left_unmatched_is_refused(self, conn):
        add(conn, 20, "Cercle Brugge", 3)
        clubs = [{"club_id": "1", "name": "Club Brugge", "domestic_competition_id": "BE1"}]
        assert _match_clubs(conn, clubs, COMPETITIONS) == {}

    def test_two_kaggle_clubs_cannot_claim_one_team(self, conn):
        """Injectivity, the rule that caught Paris FC / Paris SG."""
        add(conn, 30, "Manchester United", 1)
        clubs = [
            {"club_id": "a", "name": "Manchester United", "domestic_competition_id": "GB1"},
            {"club_id": "b", "name": "Manchester United", "domestic_competition_id": "GB1"},
        ]
        mapping = _match_clubs(conn, clubs, COMPETITIONS)
        assert len(set(mapping.values())) == len(mapping)
        assert len(mapping) <= 1

    def test_abbreviation_still_resolves(self, conn):
        add(conn, 40, "Manchester United", 1)
        add(conn, 41, "Manchester City", 1)
        clubs = [{"club_id": "x", "name": "Man United", "domestic_competition_id": "GB1"}]
        assert _match_clubs(conn, clubs, COMPETITIONS) == {"x": 40}

    def test_unknown_competition_is_skipped_not_guessed(self, conn):
        add(conn, 50, "Arsenal", 1)
        clubs = [{"club_id": "y", "name": "Arsenal", "domestic_competition_id": "ZZZ"}]
        assert _match_clubs(conn, clubs, COMPETITIONS) == {}


class TestThresholds:
    def test_minutes_floor_matches_the_other_player_source(self):
        # A per-90 rate from under three matches of pitch time is noise, and
        # ingestion/bzzoiro_player_ingestion.py already draws the line here.
        from ingestion.bzzoiro_player_ingestion import MIN_MINUTES_FOR_RATE as bzzoiro_floor
        assert MIN_MINUTES_FOR_RATE == bzzoiro_floor
