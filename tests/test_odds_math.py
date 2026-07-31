"""Covers the shared bookmaker maths, and specifically the three ways this
code has already produced fabricated value on live data:

1. Comparing against a RAW implied probability, which embeds the house margin
   and biased every edge negative.
2. Taking whichever book quoted the highest price, which turned one broken
   feed into a +624% expected value.
3. De-vigging a market whose quotes were bimodal - two different things filed
   under one label - where the median lands in whichever cluster held more
   books, which is luck rather than analysis.
"""

import pytest

from models.odds_math import (
    KELLY_FRACTION_CAP,
    arbitrage,
    consensus_price,
    devigged_probability,
    expected_value,
    fair_odds,
    implied_prob,
    kelly_fraction,
    market_coherence,
    price_outliers,
)


def test_implied_prob_and_fair_odds_are_inverses():
    assert implied_prob(2.0) == pytest.approx(0.5)
    assert fair_odds(0.5) == pytest.approx(2.0)


def test_implied_prob_rejects_nonsense_prices():
    assert implied_prob(0) == 0.0
    assert implied_prob(-3) == 0.0


def test_consensus_is_the_median_not_the_mean():
    """One stale quote must not drag the consensus with it."""
    assert consensus_price([1.5, 1.52, 1.48, 99.0]) == pytest.approx(1.51)


def test_devig_removes_the_margin():
    # A fair coin priced 1.90/1.90 implies 52.6% each - 105.3% total.
    prices = {"over": [1.90] * 8, "under": [1.90] * 8}
    assert devigged_probability(prices, "over", ("under",)) == pytest.approx(0.5)


def test_devigged_legs_sum_to_one():
    prices = {"1": [2.10] * 8, "x": [3.40] * 8, "2": [3.60] * 8}
    total = sum(
        devigged_probability(prices, s, tuple(o for o in ("1", "x", "2") if o != s))
        for s in ("1", "x", "2")
    )
    assert total == pytest.approx(1.0)


def test_devig_refuses_an_incomplete_market():
    assert devigged_probability({"1": [2.0], "x": [3.0]}, "1", ("x", "2")) is None


def test_devig_refuses_an_incoherent_leg():
    """The live failure: `over 2.5` returned ~60% of books at 1.29-1.48 and 40%
    at 2.85-4.75 under one label."""
    bimodal = [1.29, 1.39, 1.39, 1.43, 1.45, 1.48, 2.85, 4.0, 4.15, 4.5]
    assert devigged_probability({"over": bimodal, "under": [2.0] * 10}, "over", ("under",)) is None


def test_coherence_accepts_a_normal_market():
    prices = [1.44, 1.45, 1.46, 1.48, 1.50, 1.52, 1.44, 1.47]
    assert market_coherence(prices)["coherent"] is True


def test_coherence_rejects_a_bimodal_market():
    prices = [1.29, 1.39, 1.39, 1.43, 1.45, 1.48, 2.85, 4.0, 4.15, 4.5]
    result = market_coherence(prices)
    assert result["coherent"] is False
    assert result["quartile_ratio"] > 1.5


def test_coherence_abstains_on_thin_markets():
    """Too few quotes to judge - the overround band does the filtering there."""
    assert market_coherence([1.5, 4.0])["coherent"] is True


def test_outliers_flag_a_broken_quote():
    """Polymarket quoted 1.111 on Over 5.5 while others sat near 9-13."""
    quotes = [("polymarket", 1.111), ("williamhill", 10.0), ("admiral", 13.5),
              ("vave", 7.6), ("pame", 9.35), ("bet365", 9.0), ("unibet", 8.8), ("betway", 9.4)]
    flagged = {o["bookmaker"] for o in price_outliers(quotes)}
    assert "polymarket" in flagged
    assert "williamhill" not in flagged


def test_outliers_ignore_ordinary_variation():
    quotes = [("a", 1.90), ("b", 1.95), ("c", 1.88), ("d", 1.92),
              ("e", 1.91), ("f", 1.94), ("g", 1.89), ("h", 1.93)]
    assert price_outliers(quotes) == []


def test_outliers_need_a_minimum_sample():
    assert price_outliers([("a", 1.0), ("b", 50.0)]) == []


def test_expected_value_sign_matches_the_edge():
    # True 50%, priced at 2.50 - clearly positive.
    assert expected_value(0.5, 2.5) > 0
    # True 50%, priced at 1.50 - clearly negative.
    assert expected_value(0.5, 1.5) < 0


def test_expected_value_is_zero_at_fair_odds():
    assert expected_value(0.4, 2.5) == pytest.approx(0.0)


def test_kelly_is_zero_on_a_negative_edge():
    """A negative Kelly means 'do not bet', never 'bet the other side' - the
    other side carries its own price and its own margin."""
    assert kelly_fraction(0.3, 2.0) == 0.0


def test_kelly_is_capped():
    """Full Kelly assumes the model is exactly right; ours carries real
    calibration error."""
    assert kelly_fraction(0.99, 10.0) == pytest.approx(KELLY_FRACTION_CAP)


def test_kelly_rejects_unbettable_prices():
    assert kelly_fraction(0.6, 1.0) == 0.0


def test_arbitrage_detected_when_best_prices_undercut_100pct():
    arb = arbitrage({"home": 2.20, "away": 2.20})
    assert arb is not None
    assert arb["margin"] > 0
    assert sum(arb["stakes"].values()) == pytest.approx(1.0)


def test_no_arbitrage_on_a_normal_market():
    assert arbitrage({"home": 1.90, "away": 1.90}) is None
