"""Settling identity questions with evidence rather than with string distance.

The queue exists because similarity cannot answer the question: "Sergi Gómez"
and "Sergio Gómez" score 96% and are two people, while "Sehrou Guirassy" and
"Serhou Guirassy" score 93% and are one. Nothing about the spelling separates
those cases.

What does separate them is data the database already holds. A provider that
carries both rows under DIFFERENT ids has itself decided they are different
people, and it knows its own catalogue better than a string distance does.

The asymmetry below is deliberate and load-bearing. Evidence is accepted for
"these are different"; it is never acted on for "these are the same". Being
wrong about different costs a duplicate, and the next pass can still merge it.
Being wrong about same pools two careers into one record and nothing can
separate them again.
"""

import json

import pytest

from scripts.review_player_identities import classify
from tests.conftest import make_league, make_team


def _player(conn, name, team_id, external_ids=None):
    from ingestion.common import normalize
    cur = conn.execute(
        "INSERT INTO players (name, normalized_name, team_id, source_provider, external_ids) "
        "VALUES (?,?,?,'kaggle',?)",
        (name, normalize(name), team_id, json.dumps(external_ids) if external_ids else None))
    conn.commit()
    return cur.lastrowid


def _rows(conn, *ids):
    holes = ",".join("?" * len(ids))
    return conn.execute(
        f"SELECT id, name, team_id, external_ids FROM players WHERE id IN ({holes})",
        list(ids)).fetchall()


@pytest.fixture
def clubs(db_conn):
    league = make_league(db_conn)
    return (make_team(db_conn, "Espanyol", league),
            make_team(db_conn, "Real Sociedad", league))


class TestProviderIdsDecide:
    def test_different_ids_from_one_provider_means_two_people(self, db_conn, clubs):
        """Sergi Gómez and Sergio Gómez, which score 96% on name alone."""
        a = _player(db_conn, "Sergi Gomez", clubs[0], {"kaggle": "111"})
        b = _player(db_conn, "Sergio Gomez", clubs[1], {"kaggle": "222"})
        verdict, why = classify(db_conn, _rows(db_conn, a, b))
        assert verdict == "distinct"
        assert "different ids" in why

    def test_one_shared_id_means_one_person(self, db_conn, clubs):
        a = _player(db_conn, "Harry Kane", clubs[0], {"kaggle": "500"})
        b = _player(db_conn, "Harry Kane", clubs[1], {"kaggle": "500"})
        assert classify(db_conn, _rows(db_conn, a, b))[0] == "same"

    def test_ids_from_different_providers_decide_nothing(self, db_conn, clubs):
        """The Guirassy case. football-data.org holds one row and Kaggle the
        other, so no single catalogue has an opinion about the pair - and two
        unrelated ids are not a disagreement."""
        a = _player(db_conn, "Sehrou Guirassy", clubs[0], {"football_data_org": "1"})
        b = _player(db_conn, "Serhou Guirassy", clubs[0], {"kaggle": "2"})
        assert classify(db_conn, _rows(db_conn, a, b))[0] == "undecided"

    def test_a_provider_holding_only_one_row_decides_nothing(self, db_conn, clubs):
        a = _player(db_conn, "Someone", clubs[0], {"kaggle": "1"})
        b = _player(db_conn, "Someone Else", clubs[1], None)
        assert classify(db_conn, _rows(db_conn, a, b))[0] == "undecided"


class TestAppearingTogetherDecides:
    def test_two_rows_in_one_fixture_are_two_people(self, db_conn, clubs):
        # Nobody plays himself. This outranks every other signal.
        a = _player(db_conn, "Danilo", clubs[0], {"kaggle": "9"})
        b = _player(db_conn, "Danilo", clubs[1], {"kaggle": "9"})   # same id, still distinct
        db_conn.execute(
            "INSERT INTO matches (league_id, home_team_id, away_team_id, match_date, status) "
            "VALUES (NULL,?,?, '2026-01-01T12:00:00','FINISHED')", clubs)
        match_id = db_conn.execute("SELECT id FROM matches").fetchone()[0]
        for pid, team in ((a, clubs[0]), (b, clubs[1])):
            db_conn.execute(
                "INSERT INTO player_match_stats (player_id, match_id, team_id, goals) "
                "VALUES (?,?,?,0)", (pid, match_id, team))
        db_conn.commit()

        verdict, why = classify(db_conn, _rows(db_conn, a, b))
        assert verdict == "distinct"
        assert "same fixture" in why


class TestOverlappingSeasonsDecide:
    def test_two_clubs_in_one_season_is_two_people(self, db_conn, clubs):
        a = _player(db_conn, "Nico Gonzalez", clubs[0])
        b = _player(db_conn, "Nico Gonzalez", clubs[1])
        for pid, team in ((a, clubs[0]), (b, clubs[1])):
            db_conn.execute(
                "INSERT INTO player_season_stats (player_id, team_id, season, goals, source_provider) "
                "VALUES (?,?,'2025',5,'kaggle')", (pid, team))
        db_conn.commit()
        verdict, why = classify(db_conn, _rows(db_conn, a, b))
        assert verdict == "distinct"
        assert "2025" in why

    def test_consecutive_seasons_at_two_clubs_is_a_transfer(self, db_conn, clubs):
        # The shape of a career, not of two people - so this must NOT be called
        # distinct, or every transfer would be.
        a = _player(db_conn, "Harry Kane", clubs[0])
        b = _player(db_conn, "Harry Kane", clubs[1])
        db_conn.execute(
            "INSERT INTO player_season_stats (player_id, team_id, season, goals, source_provider) "
            "VALUES (?,?,'2024',5,'kaggle')", (a, clubs[0]))
        db_conn.execute(
            "INSERT INTO player_season_stats (player_id, team_id, season, goals, source_provider) "
            "VALUES (?,?,'2025',5,'kaggle')", (b, clubs[1]))
        db_conn.commit()
        assert classify(db_conn, _rows(db_conn, a, b))[0] == "undecided"

    def test_one_season_at_the_same_club_is_not_two_people(self, db_conn, clubs):
        a = _player(db_conn, "Serhou Guirassy", clubs[0])
        b = _player(db_conn, "Sehrou Guirassy", clubs[0])
        for pid in (a, b):
            db_conn.execute(
                "INSERT INTO player_season_stats (player_id, team_id, season, goals, source_provider) "
                "VALUES (?,?,'2026',4,'kaggle')", (pid, clubs[0]))
        db_conn.commit()
        assert classify(db_conn, _rows(db_conn, a, b))[0] == "undecided"


class TestItNeverMerges:
    def test_classify_writes_nothing(self, db_conn, clubs):
        """The whole tool reports. Merging stays behind
        merge_duplicate_players.py --apply, because the evidence that two rows
        are the SAME person is far weaker than the evidence that they are not."""
        a = _player(db_conn, "Sergi Gomez", clubs[0], {"kaggle": "1"})
        b = _player(db_conn, "Sergio Gomez", clubs[1], {"kaggle": "2"})
        before = db_conn.execute("SELECT count(*) FROM players").fetchone()[0]
        classify(db_conn, _rows(db_conn, a, b))
        assert db_conn.execute("SELECT count(*) FROM players").fetchone()[0] == before
