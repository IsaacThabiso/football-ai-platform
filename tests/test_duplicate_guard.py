"""The duplicate guard, and the distinctions it has to get right.

Counting duplicates is easy. The hard part is not counting things that only
look like duplicates - odds legitimately change, so the same selection at a new
price later is history, and calling it duplication would make the guard cry wolf
on 1.3M rows of perfectly good data.
"""

from agents.duplicate_guard import agent, scan
from tests.conftest import make_league, make_match, make_team


def _by_key(conn):
    return {entry["key"]: entry for entry in scan(conn)}


def _odds(conn, match_id, price, fetched_at, bookmaker="Bet365",
          market="1x2", selection="1"):
    conn.execute(
        "INSERT INTO odds (match_id, bookmaker, market, selection, odds_value, "
        "source_provider, fetched_at) VALUES (?,?,?,?,?,'test',?)",
        (match_id, bookmaker, market, selection, price, fetched_at))


def test_a_clean_database_reports_nothing(db_conn):
    league = make_league(db_conn)
    home, away = make_team(db_conn, "A", league), make_team(db_conn, "B", league)
    make_match(db_conn, league, home, away, "2026-01-01T15:00:00")
    db_conn.commit()

    assert all(entry["duplicates"] == 0 for entry in scan(db_conn))


def test_two_league_rows_for_one_competition_are_found(db_conn):
    make_league(db_conn, country="Italy", name="Serie A", normalized_key="italy|serie a")
    make_league(db_conn, country="Italy", name="Serie A", normalized_key="italy|serie-a-2")
    db_conn.commit()

    assert _by_key(db_conn)["leagues"]["duplicates"] == 1


def test_two_countries_sharing_a_league_name_are_not_duplicates(db_conn):
    """England and Russia both run a "Premier League" and they are different."""
    make_league(db_conn, country="England", name="Premier League", normalized_key="e|pl")
    make_league(db_conn, country="Russia", name="Premier League", normalized_key="r|pl")
    db_conn.commit()

    assert _by_key(db_conn)["leagues"]["duplicates"] == 0


def test_one_fixture_under_two_leagues_is_found(db_conn):
    """The real shape: 1,398 of these, and every one splits a match's predictions."""
    league_a = make_league(db_conn, country="X", name="A", normalized_key="x|a")
    league_b = make_league(db_conn, country="X", name="B", normalized_key="x|b")
    home, away = make_team(db_conn, "Bayern", league_a), make_team(db_conn, "Stuttgart", league_a)
    make_match(db_conn, league_a, home, away, "2026-04-19T15:00:00")
    make_match(db_conn, league_b, home, away, "2026-04-19T18:00:00")
    db_conn.commit()

    assert _by_key(db_conn)["matches_across_leagues"]["duplicates"] == 1


def test_the_same_two_clubs_on_different_dates_are_not_duplicates(db_conn):
    """Home and away legs of a tie are two real matches."""
    league = make_league(db_conn)
    home, away = make_team(db_conn, "A", league), make_team(db_conn, "B", league)
    make_match(db_conn, league, home, away, "2026-04-19T15:00:00")
    make_match(db_conn, league, home, away, "2026-04-26T15:00:00")
    db_conn.commit()

    assert _by_key(db_conn)["matches_across_leagues"]["duplicates"] == 0


class TestOddsAreNotConfusedWithPriceHistory:
    """The distinction the whole odds half of this agent turns on."""

    def _match(self, db_conn):
        league = make_league(db_conn)
        home, away = make_team(db_conn, "A", league), make_team(db_conn, "B", league)
        return make_match(db_conn, league, home, away, "2026-01-01T15:00:00")

    def test_the_same_price_at_a_later_time_is_history_not_duplication(self, db_conn):
        match = self._match(db_conn)
        _odds(db_conn, match, 2.10, "2026-01-01 09:00:00")
        _odds(db_conn, match, 2.10, "2026-01-01 12:00:00")
        db_conn.commit()

        assert _by_key(db_conn)["odds_identical"]["duplicates"] == 0

    def test_a_moving_price_is_history_not_duplication(self, db_conn):
        match = self._match(db_conn)
        _odds(db_conn, match, 2.10, "2026-01-01 09:00:00")
        _odds(db_conn, match, 1.95, "2026-01-01 12:00:00")
        db_conn.commit()

        assert _by_key(db_conn)["odds_identical"]["duplicates"] == 0
        assert _by_key(db_conn)["odds_lost_line"]["duplicates"] == 0

    def test_a_byte_identical_row_in_one_snapshot_is_a_duplicate(self, db_conn):
        match = self._match(db_conn)
        _odds(db_conn, match, 2.10, "2026-01-01 09:00:00")
        _odds(db_conn, match, 2.10, "2026-01-01 09:00:00")
        db_conn.commit()

        assert _by_key(db_conn)["odds_identical"]["duplicates"] == 1

    def test_many_prices_on_one_selection_in_one_snapshot_is_a_lost_line(self, db_conn):
        """29 rows for "Corners Totals / over" are 29 handicap lines.

        Not duplication - but indistinguishable from it until you look at the
        prices, and worse than duplication, because nothing records WHICH line
        each price belongs to.
        """
        match = self._match(db_conn)
        for price in (1.80, 1.90, 2.00):
            _odds(db_conn, match, price, "2026-01-01 09:00:00",
                  market="Corners Totals", selection="over")
        db_conn.commit()

        assert _by_key(db_conn)["odds_lost_line"]["duplicates"] == 2
        assert _by_key(db_conn)["odds_identical"]["duplicates"] == 0


def test_the_agent_reports_and_never_deletes(db_conn):
    """A guard that quietly deleted data would be worse than the problem."""
    make_league(db_conn, country="Italy", name="Serie A", normalized_key="italy|serie a")
    make_league(db_conn, country="Italy", name="Serie A", normalized_key="italy|serie-a-2")
    db_conn.commit()
    before = db_conn.execute("SELECT COUNT(*) FROM leagues").fetchone()[0]

    result = agent.run({"conn": db_conn})

    assert result.ok and result.findings
    assert db_conn.execute("SELECT COUNT(*) FROM leagues").fetchone()[0] == before


def test_every_finding_names_a_remedy(db_conn):
    """A count with no next step is a complaint, not a finding."""
    make_league(db_conn, country="Italy", name="Serie A", normalized_key="italy|serie a")
    make_league(db_conn, country="Italy", name="Serie A", normalized_key="italy|serie-a-2")
    db_conn.commit()

    for finding in agent.run({"conn": db_conn}).findings:
        assert "Remedy:" in finding.content
        assert finding.source_provider == "duplicate_guard"


def test_it_does_not_run_per_fixture(db_conn):
    """Duplication is a property of the database, not of one match - running it
    per fixture would repeat identical work 40 times a sweep."""
    assert agent.should_run({"match_id": 1}) is False
