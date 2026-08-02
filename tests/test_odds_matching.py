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

from ingestion.odds_ingestion import ODDS_HORIZON_DAYS, _fuzzy_find_match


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
