"""One player is one row, and he is at one club at a time.

The goalscorer page offered Harry Kane as a Tottenham candidate while he played
for Bayern. Nothing failed loudly - a transfer simply had no way to be
represented. ingestion/squads_ingestion.py looked a player up by (team_id,
normalized_name), so a man at a new club could never match his own row, and the
only thing the database could do with a move was record a second person.

Measured 2026-08-20 before the fix: 1,036 of 7,375 player rows were the same
person under more than one badge; Kane's 175 goals sat split across two ids, so
neither one showed his real scoring rate.

Two things are pinned here, and they are separate on purpose: identity must
never involve the club, and a historical dump must never overwrite a live squad
sheet just by being written afterwards.
"""

import pytest

from ingestion.player_identity import (
    HISTORICAL_SOURCES,
    resolve_player,
    set_current_team,
    upsert_player,
)
from tests.conftest import make_league, make_team


@pytest.fixture
def clubs(db_conn):
    league = make_league(db_conn)
    return {
        "bayern": make_team(db_conn, "FC Bayern Munchen", league),
        "spurs": make_team(db_conn, "Tottenham Hotspur", league),
        "city": make_team(db_conn, "Manchester City", league),
    }


class TestIdentityIgnoresTheClub:
    def test_the_same_player_at_a_new_club_is_the_same_row(self, db_conn, clubs):
        """The bug, in one test. A squad sheet naming a player we hold at another
        club must MOVE him, not clone him."""
        first = upsert_player(db_conn, "Harry Kane", clubs["spurs"],
                              source_provider="thesportsdb")
        again = upsert_player(db_conn, "Harry Kane", clubs["bayern"],
                              source_provider="football_data_org")
        assert again == first
        assert db_conn.execute(
            "SELECT count(*) FROM players WHERE normalized_name='harry kane'").fetchone()[0] == 1

    def test_he_ends_up_at_the_new_club(self, db_conn, clubs):
        upsert_player(db_conn, "Harry Kane", clubs["spurs"], source_provider="thesportsdb")
        upsert_player(db_conn, "Harry Kane", clubs["bayern"], source_provider="football_data_org")
        team = db_conn.execute(
            "SELECT team_id FROM players WHERE normalized_name='harry kane'").fetchone()[0]
        assert team == clubs["bayern"]

    def test_the_old_spell_is_kept_not_overwritten(self, db_conn, clubs):
        # "Which club did he score that for" has to stay answerable after he
        # leaves - players.team_id alone cannot express it.
        upsert_player(db_conn, "Harry Kane", clubs["spurs"], source_provider="thesportsdb")
        upsert_player(db_conn, "Harry Kane", clubs["bayern"], source_provider="football_data_org")
        spells = db_conn.execute(
            "SELECT team_id, to_date FROM player_team_history ORDER BY id").fetchall()
        assert len(spells) == 2
        assert spells[0]["team_id"] == clubs["spurs"] and spells[0]["to_date"] is not None
        assert spells[1]["team_id"] == clubs["bayern"] and spells[1]["to_date"] is None

    def test_exactly_one_spell_is_open_at_a_time(self, db_conn, clubs):
        for club in ("spurs", "bayern", "city"):
            upsert_player(db_conn, "Harry Kane", clubs[club], source_provider="bzzoiro")
        open_spells = db_conn.execute(
            "SELECT count(*) FROM player_team_history WHERE to_date IS NULL").fetchone()[0]
        assert open_spells == 1

    def test_an_unchanged_squad_does_not_churn_the_history(self, db_conn, clubs):
        # The squad job runs every 3 hours. If seeing a player where he already
        # is opened a new spell, the table would grow by a row per player per
        # run and the history would become meaningless.
        for _ in range(4):
            upsert_player(db_conn, "Harry Kane", clubs["bayern"], source_provider="bzzoiro")
        assert db_conn.execute("SELECT count(*) FROM player_team_history").fetchone()[0] == 1


class TestHistoricalSourcesCannotOverwriteLiveOnes:
    def test_kaggle_may_not_move_a_player_a_live_squad_claimed(self, db_conn, clubs):
        """The specific mechanism that produced the wrong answer.

        The Kaggle dump is not WRONG that Kane once played for Tottenham. It is
        wrong that he plays there now - and because it runs monthly, it would
        otherwise move him back every month simply by writing last.
        """
        upsert_player(db_conn, "Harry Kane", clubs["bayern"],
                      source_provider="football_data_org")
        outcome = set_current_team(db_conn, db_conn.execute(
            "SELECT id FROM players").fetchone()["id"], clubs["spurs"], "kaggle")
        assert outcome == "refused"
        assert db_conn.execute("SELECT team_id FROM players").fetchone()[0] == clubs["bayern"]

    def test_kaggle_may_still_fill_in_a_club_nobody_claimed(self, db_conn, clubs):
        # A stale club beats no club: a player with no team at all is invisible
        # to the goalscorer page entirely.
        pid = upsert_player(db_conn, "Some Journeyman", None, source_provider="kaggle")
        assert set_current_team(db_conn, pid, clubs["spurs"], "kaggle") == "first"

    def test_a_live_source_may_correct_a_historical_one(self, db_conn, clubs):
        pid = upsert_player(db_conn, "Harry Kane", clubs["spurs"], source_provider="kaggle")
        assert set_current_team(db_conn, pid, clubs["bayern"], "bzzoiro") == "moved"

    def test_the_historical_set_names_the_dumps_not_the_feeds(self):
        assert "kaggle" in HISTORICAL_SOURCES
        assert "bzzoiro" not in HISTORICAL_SOURCES
        assert "api_football" not in HISTORICAL_SOURCES


class TestAmbiguityIsRecordedNotGuessed:
    def test_two_people_sharing_a_name_are_not_silently_joined(self, db_conn, clubs):
        """There really are several footballers called Nico González - this
        database held one under five clubs. Guessing pools their goals into one
        record, and nothing can separate them again afterwards."""
        db_conn.execute(
            "INSERT INTO players (name, normalized_name, team_id, source_provider) "
            "VALUES ('Nico Gonzalez','nico gonzalez',?,'kaggle')", (clubs["city"],))
        db_conn.execute(
            "INSERT INTO players (name, normalized_name, team_id, source_provider) "
            "VALUES ('Nico Gonzalez','nico gonzalez',?,'kaggle')", (clubs["spurs"],))
        db_conn.commit()

        assert upsert_player(db_conn, "Nico Gonzalez", clubs["bayern"],
                             source_provider="bzzoiro") is None

    def test_the_question_is_written_down_for_a_human(self, db_conn, clubs):
        for club in ("city", "spurs"):
            db_conn.execute(
                "INSERT INTO players (name, normalized_name, team_id, source_provider) "
                "VALUES ('Nico Gonzalez','nico gonzalez',?,'kaggle')", (clubs[club],))
        db_conn.commit()
        upsert_player(db_conn, "Nico Gonzalez", clubs["bayern"], source_provider="bzzoiro")

        row = db_conn.execute(
            "SELECT query, evidence FROM entity_resolutions WHERE kind='player_identity'"
        ).fetchone()
        assert row is not None and "Nico Gonzalez" in row["query"]

    def test_one_row_of_that_name_is_not_ambiguous(self, db_conn, clubs):
        upsert_player(db_conn, "Solo Name", clubs["city"], source_provider="kaggle")
        assert upsert_player(db_conn, "Solo Name", clubs["bayern"],
                             source_provider="bzzoiro") is not None


class TestResolution:
    def test_an_external_id_beats_a_name(self, db_conn, clubs):
        pid = upsert_player(db_conn, "J. Smith", clubs["city"],
                            source_provider="bzzoiro", provider_player_id="777")
        found, how = resolve_player(db_conn, "Totally Different Spelling",
                                    source_provider="bzzoiro", provider_player_id="777")
        assert (found, how) == (pid, "external_id")

    def test_external_ids_from_several_providers_accumulate(self, db_conn, clubs):
        """The old code wrote a fresh single-entry object every time, so a
        player seen by three providers kept only whichever wrote last - throwing
        away the one thing that could link two rows across providers."""
        import json
        pid = upsert_player(db_conn, "Multi Source", clubs["city"],
                            source_provider="bzzoiro", provider_player_id="1")
        upsert_player(db_conn, "Multi Source", clubs["city"],
                      source_provider="api_football", provider_player_id="2")
        ids = json.loads(db_conn.execute(
            "SELECT external_ids FROM players WHERE id=?", (pid,)).fetchone()[0])
        assert ids == {"bzzoiro": "1", "api_football": "2"}

    def test_a_date_of_birth_separates_two_men_of_one_name(self, db_conn, clubs):
        upsert_player(db_conn, "Nico Gonzalez", clubs["city"],
                      source_provider="bzzoiro", dob="1998-04-28")
        found, how = resolve_player(db_conn, "Nico Gonzalez",
                                    source_provider="thesportsdb", dob="1998-04-28")
        assert how == "name+dob" and found is not None

    def test_an_unknown_player_is_new(self, db_conn):
        assert resolve_player(db_conn, "Nobody At All",
                              source_provider="bzzoiro") == (None, "new")


class TestUndecomposedLettersFold:
    """NFKD cannot take apart a letter whose stroke is part of the glyph.

    Before ingestion/common.py gained an explicit map, the regex saw a non-ASCII
    character and replaced it with a SPACE - so "Bodø" became "bod " and
    "Zagłębie" became "zag ebie", splitting a word in half and matching nothing.
    Six pairs that are plainly one entity could never collide: four clubs, whose
    history was therefore computed from a fraction of their matches, and two
    players.
    """

    @pytest.mark.parametrize("written,plain", [
        ("Bodø/Glimt", "Bodo/Glimt"),
        ("FC Nordsjælland", "FC Nordsjaelland"),
        ("Zagłębie Sosnowiec", "Zaglebie Sosnowiec"),
        ("Þróttur Vogar", "Throttur Vogar"),
        ("Bartłomiej Wdowik", "Bartlomiej Wdowik"),
        ("Filip Jørgensen", "Filip Jorgensen"),
        ("SG Sonnenhof Großaspach", "SG Sonnenhof Grossaspach"),
    ])
    def test_both_spellings_reach_the_same_key(self, written, plain):
        from ingestion.common import normalize
        assert normalize(written) == normalize(plain)

    def test_no_hole_is_left_where_the_letter_was(self):
        # The specific damage: a dropped letter became a word boundary, so one
        # token silently became two.
        from ingestion.common import normalize
        assert normalize("Zagłębie") == "zaglebie"
        assert normalize("Bodø") == "bodo"

    def test_accents_still_fold_as_before(self):
        # The NFKD path this sits in front of must keep working - it is what
        # stopped "Série A" and "Serie A" being two leagues.
        from ingestion.common import normalize
        assert normalize("Série A") == normalize("Serie A") == "serie a"

    def test_genuinely_different_names_stay_different(self):
        from ingestion.common import normalize
        assert normalize("Bodø/Glimt") != normalize("Bodo Glimt FK")
