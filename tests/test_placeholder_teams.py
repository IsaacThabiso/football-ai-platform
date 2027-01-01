"""A slot in a draw is not a club, and must never become a team row.

Providers publish a cup bracket before the ties are decided, so
"Winner Match 16 vs Winner Match 14" arrived as a fixture with two team names
like any other. Seven such rows existed.

The seven junk rows were not the cost. The provider later attached a RESULT to
the stub instead of replacing the names, so the database held
"Winner Match 16 0-1 Winner Match 14" as a FINISHED match - and the platform
spent 90 odds rows, 128 predictions and 151 research findings on fixtures whose
participants were unknown. An unattributable score is not thin data: no club can
be credited with it, so it can never inform anything, and every downstream row
built on it was wasted work.

The guard is deliberately anchored to the WHOLE normalized name. A substring
rule would discard "Winners FC" and "Match Attax United", which are real, and
silently dropping real fixtures is a far worse failure than keeping seven bad
rows.
"""

import pytest

from ingestion.common import PlaceholderTeam, is_placeholder_team, resolve_team
from tests.conftest import make_league


class TestRecognisesDrawSlots:
    @pytest.mark.parametrize("name", [
        "Winner Match 16", "Winner Match 43 U20", "winner match 14",
        "Winner of Match 3", "Loser Match 12", "Winner QF1", "Loser of Tie 4",
        "Winner Group A", "Loser Group B",
        "TBD", "TBA", "To be decided", "To Be Announced", "Bye", "Unknown",
        "Match 12", "Qualifier 7",
    ])
    def test_is_a_placeholder(self, name):
        assert is_placeholder_team(name) is True


class TestLeavesRealClubsAlone:
    @pytest.mark.parametrize("name", [
        # Each of these would be destroyed by a substring rule.
        "Winners FC",
        "Match Attax United",
        "Racing Club de Lens",
        "FC Tobol",
        "Bayern München",
        "Unknown Athletic",
        "Byes Town FC",
        "Winner Sports Club",
        "Grupo Deportivo TBA",
    ])
    def test_is_not_a_placeholder(self, name):
        assert is_placeholder_team(name) is False

    def test_a_real_club_still_resolves(self, db_conn):
        league = make_league(db_conn)
        assert resolve_team(db_conn, "FC Tobol", league, "bzzoiro") is not None


class TestResolveTeamRefuses:
    def test_it_raises_rather_than_returning_something(self, db_conn):
        """Raising, not returning None.

        None would make every call site responsible for remembering to check,
        and forgetting is silent - a match row pointing at team 0, or at
        whatever the next insert happened to create.
        """
        league = make_league(db_conn)
        with pytest.raises(PlaceholderTeam):
            resolve_team(db_conn, "Winner Match 16", league, "bzzoiro")

    def test_no_row_is_created_for_it(self, db_conn):
        league = make_league(db_conn)
        before = db_conn.execute("SELECT count(*) FROM teams").fetchone()[0]
        with pytest.raises(PlaceholderTeam):
            resolve_team(db_conn, "Winner Match 16", league, "bzzoiro")
        assert db_conn.execute("SELECT count(*) FROM teams").fetchone()[0] == before


class TestIngestionSkipsRatherThanFails:
    def test_one_undecided_tie_does_not_lose_the_rest_of_the_sweep(self, db_conn):
        """The whole point of catching it in the caller.

        A fixture sweep covers every league a provider knows about, so letting
        a bracket stub abort the pass would cost a day's fixtures to save seven
        rows.
        """
        from ingestion.fixtures_ingestion import _ingest_normalized

        items = [
            {"provider_match_id": "1", "match_date": "2026-08-06T13:00:00", "status": "NS",
             "league_name": "Test Cup", "league_country": "Testland",
             "home_name": "Winner Match 16", "away_name": "Winner Match 14"},
            {"provider_match_id": "2", "match_date": "2026-08-06T15:00:00", "status": "NS",
             "league_name": "Test Cup", "league_country": "Testland",
             "home_name": "FC Tobol", "away_name": "Inter Turku"},
        ]
        assert _ingest_normalized(db_conn, items, "bzzoiro") == 1
        names = {r[0] for r in db_conn.execute("SELECT name FROM teams")}
        assert "FC Tobol" in names
        assert not any(is_placeholder_team(n) for n in names)
