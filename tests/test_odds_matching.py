"""Matching an odds provider's event names onto our fixtures.

Exact normalized equality on both names was the only test, and it is why odds
coverage sat at 13% of the prediction window while odds_api_io's 2,000/day
budget went completely unused. Quota was never the constraint - we were
discarding events because "Man Utd" is not the string "Manchester United".

The opposite error is worse than the one being fixed. A wrong fixture match does
not lose information, it invents it: confident, specific prices belonging to a
different game, which /value-bets would then turn into a recommended bet. So
most of these assert a refusal.
"""

import sqlite3

import pytest

from ingestion.odds_ingestion import (
    MAX_ODDSAPI_IO_ODDS_CALLS,
    ODDS_HORIZON_DAYS,
    ODDS_MAX_WINDOW_DAYS,
    _fuzzy_find_match,
)


def rows(*fixtures):
    """(id, home, away) tuples as sqlite3.Row-alikes."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE f (id INTEGER, home_name TEXT, away_name TEXT, match_date TEXT)")
    for fid, home, away in fixtures:
        conn.execute("INSERT INTO f VALUES (?,?,?,?)", (fid, home, away, "2026-08-05T15:00:00"))
    return conn.execute("SELECT * FROM f").fetchall()


class TestMatchesTheNamesItShould:
    def test_broadcast_short_form(self):
        candidates = rows((1, "Manchester United", "Liverpool FC"),
                          (2, "Manchester City", "Everton"))
        assert _fuzzy_find_match(candidates, "Man United", "Liverpool") == 1

    def test_accented_and_official_forms(self):
        candidates = rows((7, "FC Bayern München", "Borussia Dortmund"))
        assert _fuzzy_find_match(candidates, "Bayern Munich", "Dortmund") == 7

    def test_picks_the_right_fixture_among_several_that_day(self):
        candidates = rows((1, "Arsenal FC", "Chelsea FC"),
                          (2, "Tottenham Hotspur", "Chelsea FC"),
                          (3, "Arsenal FC", "Everton FC"))
        assert _fuzzy_find_match(candidates, "Arsenal", "Chelsea") == 1


class TestRefusesWhenItShould:
    def test_refuses_a_distinctive_word_left_unaccounted(self):
        # Cercle Brugge's prices must never land on Club Brugge's fixture.
        candidates = rows((1, "Cercle Brugge", "Anderlecht"))
        assert _fuzzy_find_match(candidates, "Club Brugge", "Anderlecht") is None

    def test_refuses_when_only_one_side_matches(self):
        # Right home team, wrong opponent - this is a DIFFERENT match, and
        # attaching its prices would be worse than having none.
        candidates = rows((1, "Arsenal FC", "Chelsea FC"))
        assert _fuzzy_find_match(candidates, "Arsenal", "Tottenham") is None

    def test_refuses_a_tie(self):
        # Two fixtures fit equally well; guessing would be a coin flip on which
        # game's odds we store.
        candidates = rows((1, "Racing Club", "Boca Juniors"),
                          (2, "Racing Club", "Boca Juniors"))
        assert _fuzzy_find_match(candidates, "Racing", "Boca") is None

    def test_never_crosses_a_gender_boundary(self):
        candidates = rows((1, "Arsenal Women", "Chelsea Women"))
        assert _fuzzy_find_match(candidates, "Arsenal", "Chelsea") is None

    def test_reserve_and_senior_sides_are_different_fixtures(self):
        candidates = rows((1, "Bayern Munich II", "Dortmund II"))
        assert _fuzzy_find_match(candidates, "Bayern Munich", "Dortmund") is None

    def test_no_candidates(self):
        assert _fuzzy_find_match([], "Arsenal", "Chelsea") is None

    @pytest.mark.parametrize("home,away", [("", "Chelsea"), ("Arsenal", ""), ("", "")])
    def test_blank_names(self, home, away):
        assert _fuzzy_find_match(rows((1, "Arsenal FC", "Chelsea FC")), home, away) is None


class TestHorizon:
    def test_odds_horizon_covers_the_prediction_window(self):
        """Fetching 3 days of odds for a 14-day prediction window left most
        fixtures unpriced regardless of provider coverage or quota."""
        from scheduler.jobs import PREDICTION_LOOKAHEAD_DAYS
        assert ODDS_HORIZON_DAYS >= PREDICTION_LOOKAHEAD_DAYS

    def test_the_request_window_stays_inside_what_the_provider_accepts(self):
        """Covering the horizon is not enough if the request is refused.

        Odds-API.io rejects a range wider than about ten days: measured live, 10
        days returned 1,825 fixtures and 12 days errored. Asking for the full
        14-day horizon in one call failed on every scheduled run and ingested
        nothing, which is why fixtures beyond three days out had no odds at all -
        a hard zero rather than a taper, because the request never succeeded.

        The horizon and the per-request window are therefore separate numbers,
        and this is the one that must stay small.
        """
        assert ODDS_MAX_WINDOW_DAYS <= 10
        assert ODDS_MAX_WINDOW_DAYS < ODDS_HORIZON_DAYS, (
            "a single request covering the whole horizon is exactly the bug")


class TestMeteredBudget:
    """Odds-API.io allows 250 requests/month per key - 1,000 across four."""

    def test_one_run_cannot_exhaust_the_month(self):
        """Fixing the date range made the fetch work, which made the spend real.

        191 of the fixtures offered match ours; calling for all of them once a
        day would be 5,730 requests a month against a budget of 1,000.
        """
        runs_per_month = 30  # ingest_odds_metered is a daily cron
        monthly_budget = 250 * 4
        chunk_calls = -(-ODDS_HORIZON_DAYS // ODDS_MAX_WINDOW_DAYS)  # ceil
        per_run = MAX_ODDSAPI_IO_ODDS_CALLS + chunk_calls
        assert per_run * runs_per_month <= monthly_budget, (
            f"{per_run} calls/run x {runs_per_month} runs exceeds {monthly_budget}/month")


class TestDuplicatePrevention:
    """Stopping the second copy at the write, not finding it later.

    943 byte-identical odds rows had accumulated. Detection is useful, but the
    cheap fix is upstream: a price already written in this run is not new
    information, and a season file re-imported is not a new price history.
    """

    def test_every_odds_entrypoint_resets_the_run_state(self):
        """Enforced rather than remembered.

        _WRITTEN_THIS_RUN is keyed WITHOUT a timestamp, so if an entrypoint
        forgets to reset it in the long-lived scheduler process, the set
        outlives its run and suppresses a genuinely new price the next day.
        ingest_the_odds_api was exactly that case.
        """
        import inspect

        from ingestion import odds_ingestion

        missing = [
            name for name in dir(odds_ingestion)
            if name.startswith("ingest_")
            and "reset_fixture_cache()" not in inspect.getsource(getattr(odds_ingestion, name))
        ]
        assert not missing, f"odds entrypoints that never reset run state: {missing}"

    def test_the_same_price_twice_in_one_run_is_written_once(self, db_conn):
        from ingestion.odds_ingestion import _store_odds, reset_fixture_cache
        from tests.conftest import make_league, make_match, make_team

        league = make_league(db_conn)
        home, away = make_team(db_conn, "A", league), make_team(db_conn, "B", league)
        match = make_match(db_conn, league, home, away, "2026-01-01T15:00:00")
        db_conn.commit()

        reset_fixture_cache()
        for _ in range(3):
            _store_odds(db_conn, match, "Bet365", "1x2", "1", 2.10, "test")
        db_conn.commit()

        assert db_conn.execute("SELECT COUNT(*) FROM odds").fetchone()[0] == 1

    def test_a_different_price_in_one_run_is_still_written(self, db_conn):
        """Same selection, different price, one snapshot = a different handicap
        line. Dropping those would destroy real prices."""
        from ingestion.odds_ingestion import _store_odds, reset_fixture_cache
        from tests.conftest import make_league, make_match, make_team

        league = make_league(db_conn)
        home, away = make_team(db_conn, "A", league), make_team(db_conn, "B", league)
        match = make_match(db_conn, league, home, away, "2026-01-01T15:00:00")
        db_conn.commit()

        reset_fixture_cache()
        for price in (1.80, 1.90, 2.00):
            _store_odds(db_conn, match, "Bet365", "Corners Totals", "over", price, "test")
        db_conn.commit()

        assert db_conn.execute("SELECT COUNT(*) FROM odds").fetchone()[0] == 3

    def test_a_new_run_may_write_the_same_price_again(self, db_conn):
        """Across runs the identical price is a legitimate new snapshot."""
        from ingestion.odds_ingestion import _store_odds, reset_fixture_cache
        from tests.conftest import make_league, make_match, make_team

        league = make_league(db_conn)
        home, away = make_team(db_conn, "A", league), make_team(db_conn, "B", league)
        match = make_match(db_conn, league, home, away, "2026-01-01T15:00:00")
        db_conn.commit()

        for _ in range(2):
            reset_fixture_cache()
            _store_odds(db_conn, match, "Bet365", "1x2", "1", 2.10, "test")
        db_conn.commit()

        assert db_conn.execute("SELECT COUNT(*) FROM odds").fetchone()[0] == 2
