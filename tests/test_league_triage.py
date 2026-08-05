"""Triage must not retire a league that is actually reachable.

The first version of this classified by name alone and would have retired all 56
empty women's competitions as "no free provider carries it". The data says
otherwise: 6 women's leagues are already ingesting, 470 matches. Same for youth
(7 leagues) and regional (3). Only playoff fragments are categorically empty -
0 of 52 have ever held a match.

So these tests pin the restraint, not the reach.
"""

from scripts.triage_empty_leagues import MIN_FAILURES_TO_RETIRE, classify


class TestFragmentsAreRetired:
    """A stage of a parent competition is not a league, and no provider lists
    one separately."""

    def test_playoff_and_group_stages(self):
        for name in ("Brazil: Copa Espirito Santo - Play Offs",
                     "Cameroon: Elite Two - Relegation Group",
                     "DR CONGO: Ligue 1 - Championship Group",
                     "Aruba: Division di Honor - Final Group",
                     "Italy: SERIE D:Group A promotion Play off"):
            verdict, reason = classify(name, failures=0)
            assert verdict == "retire", name
            assert "fragment" in reason

    def test_a_fragment_is_retired_even_with_no_failure_history(self):
        """Structural, not evidential - waiting for it to fail would be waiting
        for something that cannot succeed."""
        assert classify("Some League - Play Offs", failures=0)[0] == "retire"


class TestReachableCompetitionsAreKept:
    def test_womens_football_is_not_retired_wholesale(self):
        """6 women's leagues are already ingesting 470 matches."""
        for name in ("Canada: NSL Women", "Estonia: Meistriliiga Women",
                     "Sweden: Elitettan Women", "Japan: Women's we league"):
            assert classify(name, failures=3)[0] == "keep", name

    def test_youth_competitions_are_not_retired_wholesale(self):
        for name in ("Brazil: Acreano U20", "England: Premier League 2"):
            assert classify(name, failures=3)[0] == "keep", name

    def test_top_flights_are_kept(self):
        for name in ("Georgia: Crystalbet Erovnuli Liga", "Estonia: Meistriliiga",
                     "Hungary: NB I", "Latvia: Virsliga"):
            assert classify(name, failures=3)[0] == "keep", name


class TestNameAloneIsNotEnough:
    """A name is a guess; three regional leagues are ingesting fine. Only name
    AND repeated failure together may condemn one."""

    def test_regional_without_failures_is_kept(self):
        verdict, reason = classify("Germany: Oberliga Westfalen", failures=0)
        assert verdict == "keep"
        assert "not yet failed enough" in reason

    def test_regional_with_failures_is_retired(self):
        verdict, _ = classify("Germany: Oberliga Westfalen", failures=MIN_FAILURES_TO_RETIRE)
        assert verdict == "retire"

    def test_failures_alone_do_not_condemn(self):
        """A top flight that keeps coming back empty is a bug to investigate,
        not a league to retire."""
        assert classify("Georgia: Crystalbet Erovnuli Liga", failures=9)[0] == "keep"
