"""The markets unlocked by football-data.co.uk, and the machinery change they needed.

Cards, half-time goals, clean sheets and double chance were all unreachable
before: `MarketDefinition.outcome` accepted exactly four values (goals and
corners) and `_finished_matches` took a boolean that could only ever mean
corners. These tests pin both the new expressions and the generalisation.
"""

import pytest

from models import coherence
from models.market_registry import registry


class TestCardsMarkets:
    def test_yellow_card_thresholds(self):
        cards = {"yellow_cards_home": 2, "yellow_cards_away": 2, "red_cards_home": 0, "red_cards_away": 0}
        assert registry.get("cards_25").outcome(1, 0, **cards) is True     # 4 >= 3
        assert registry.get("cards_35").outcome(1, 0, **cards) is True     # 4 >= 4
        assert registry.get("cards_45").outcome(1, 0, **cards) is False    # 4 < 5

    def test_red_card_market_reads_reds_not_yellows(self):
        many_yellows = {"yellow_cards_home": 5, "yellow_cards_away": 5,
                        "red_cards_home": 0, "red_cards_away": 0}
        assert registry.get("red_card").outcome(0, 0, **many_yellows) is False
        one_red = {"yellow_cards_home": 0, "yellow_cards_away": 0,
                   "red_cards_home": 0, "red_cards_away": 1}
        assert registry.get("red_card").outcome(0, 0, **one_red) is True

    def test_cards_market_ignores_the_score(self):
        cards = {"yellow_cards_home": 3, "yellow_cards_away": 3, "red_cards_home": 0, "red_cards_away": 0}
        assert registry.get("cards_45").outcome(0, 0, **cards) is True
        assert registry.get("cards_45").outcome(9, 9, **cards) is True

    def test_missing_card_data_raises_so_the_row_is_skipped(self):
        # A match with no match_stats row must not silently count as "no cards".
        with pytest.raises(TypeError):
            registry.get("cards_25").outcome(1, 0)

    def test_declares_the_table_it_needs(self):
        for name in ("cards_25", "cards_35", "cards_45", "red_card"):
            assert registry.get(name).requires_table == "match_stats"


class TestHalfTimeMarkets:
    def test_first_half(self):
        assert registry.get("fh_over_05").outcome(2, 1, home_score_ht=1, away_score_ht=0) is True
        assert registry.get("fh_over_05").outcome(2, 1, home_score_ht=0, away_score_ht=0) is False
        assert registry.get("fh_over_15").outcome(3, 0, home_score_ht=2, away_score_ht=0) is True

    def test_second_half_is_derived_from_the_difference(self):
        # 3-1 full time, 1-1 at the break -> two second-half goals.
        sh15 = registry.get("sh_over_15")
        assert sh15.outcome(3, 1, home_score_ht=1, away_score_ht=1) is True
        # 1-1 full time, 1-1 at the break -> a goalless second half.
        assert registry.get("sh_over_05").outcome(1, 1, home_score_ht=1, away_score_ht=1) is False

    def test_needs_no_extra_table(self):
        # Half-time scores live on `matches`, so these must not demand a join
        # that would shrink the training set.
        for name in ("fh_over_05", "fh_over_15", "sh_over_05", "sh_over_15"):
            assert registry.get(name).requires_table is None


class TestCleanSheetAndDoubleChance:
    def test_clean_sheet_is_about_the_opponent(self):
        assert registry.get("clean_sheet_home").outcome(3, 0) is True
        assert registry.get("clean_sheet_home").outcome(0, 0) is True
        assert registry.get("clean_sheet_home").outcome(3, 1) is False
        assert registry.get("clean_sheet_away").outcome(0, 2) is True

    @pytest.mark.parametrize("home,away,one_x,x_two,one_two", [
        (2, 0, True, False, True),
        (1, 1, True, True, False),
        (0, 2, False, True, True),
    ])
    def test_double_chance(self, home, away, one_x, x_two, one_two):
        assert registry.get("dc_home_or_draw").outcome(home, away) is one_x
        assert registry.get("dc_away_or_draw").outcome(home, away) is x_two
        assert registry.get("dc_home_or_away").outcome(home, away) is one_two


class TestOutcomeNamespace:
    def test_positional_calls_still_work(self):
        """Every pre-existing caller passes goals and corners positionally."""
        assert registry.get("over_25").outcome(2, 1) is True
        assert registry.get("corners_95").outcome(0, 0, 6, 4) is True

    def test_undeclared_names_are_not_reachable_from_config(self):
        """A market expression sees only declared facts, never arbitrary kwargs.

        Asserted against an expression that names an undeclared fact, rather
        than by passing a stray kwarg to a real market - a stray kwarg would be
        dropped and the expression would then fail on something else, which
        proves nothing about the filter.
        """
        from models.market_registry import MarketDefinition
        sneaky = MarketDefinition(
            name="sneaky", category="test", display_name="test",
            outcome_fn_src="attendance > 100",
        )
        with pytest.raises(NameError):
            sneaky.outcome(1, 0, attendance=50_000)

    def test_declared_facts_absent_from_the_call_are_none_not_missing(self):
        """None gives a TypeError the caller can skip on; a missing name gives
        a NameError that reads like a broken definition. The distinction is what
        lets the trainer tell 'this match lacks the stat' from 'this market is
        wrong'."""
        from models.market_registry import MarketDefinition
        needs_shots = MarketDefinition(
            name="shots", category="test", display_name="test",
            outcome_fn_src="(shots_home + shots_away) >= 20",
        )
        with pytest.raises(TypeError):
            needs_shots.outcome(1, 0)


class TestCoherenceForNewMarkets:
    def test_cards_ladder_is_monotone(self):
        out = coherence.apply({"cards_25": 0.40, "cards_35": 0.62, "cards_45": 0.30})
        assert out["cards_25"] >= out["cards_35"] >= out["cards_45"]

    def test_red_card_is_not_on_the_cards_ladder(self):
        # A sending-off is a different event, not a higher rung, so it must not
        # be dragged below cards_45.
        for ladder in coherence.LADDERS:
            assert "red_card" not in ladder

    def test_double_chance_is_forced_to_complement_1x2(self):
        out = coherence.apply({
            "home_win": 0.50, "draw": 0.30, "away_win": 0.20,
            "dc_home_or_draw": 0.65,   # inconsistent: should be 1 - away_win
        })
        assert out["dc_home_or_draw"] == pytest.approx(1.0 - out["away_win"])

    def test_double_chance_survives_a_missing_1x2_leg(self):
        # No 1X2 model for this match - the double chance keeps its own estimate
        # rather than being blanked or forced to 1.
        out = coherence.apply({"dc_home_or_draw": 0.65})
        assert out["dc_home_or_draw"] == pytest.approx(0.65)

    def test_half_goal_ladders_are_monotone(self):
        out = coherence.apply({"fh_over_05": 0.50, "fh_over_15": 0.70})
        assert out["fh_over_05"] >= out["fh_over_15"]
