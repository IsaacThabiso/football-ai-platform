"""Covers the two bugs that made /value-bets useless.

1. It looked odds up by the INTERNAL market key ("over_25") while the odds
   table stores provider vocabulary ("totals" / "Over 2.5"), so the lookup
   missed on all 412,252 rows and the page was structurally always empty.
2. Once mapped, it took whichever book was written last and compared against a
   RAW implied probability - surfacing a Polymarket quote of 1.111 on Over 5.5
   (a fabricated 85pp edge) and biasing every edge negative by the house margin.
"""

import pytest

from app.routes.value_bets import _devigged_probability, _implied_prob_from_odds
from models.market_registry import registry as market_registry
from models.odds_market_map import OddsCandidate
from models.odds_market_map import registry as odds_map


def test_every_mapped_market_is_a_real_market():
    """A typo in the YAML would silently disable that market forever."""
    known = {m.name for m in market_registry.all()}
    for market_key in odds_map.mapped_markets:
        assert market_key in known, f"{market_key} is not a real market"


def test_core_markets_are_mapped():
    for key in ("home_win", "draw", "away_win", "btts", "over_25", "over_35", "over_45", "over_55"):
        assert odds_map.has_bookmaker_equivalent(key), f"{key} lost its bookmaker mapping"


def test_markets_with_no_bookmaker_equivalent_stay_unmapped():
    """These must report honestly as 'no market to compare', not silently vanish."""
    for key in ("team_5plus", "team_7plus", "team_10plus", "both_10plus", "combined_10plus"):
        assert not odds_map.has_bookmaker_equivalent(key)


def test_candidates_are_lowercased_for_matching():
    """Providers are inconsistent: 'bothteamsscore' ships Yes/No while
    'Both Teams To Score' ships yes/no."""
    for candidate in odds_map.candidates_for("btts"):
        assert candidate.market == candidate.market.lower()
        assert candidate.selection == candidate.selection.lower()


def test_every_candidate_carries_devig_partners():
    """Without the rest of the exclusive set the margin can't be removed."""
    for market_key in odds_map.mapped_markets:
        for candidate in odds_map.candidates_for(market_key):
            assert candidate.devig_with, f"{market_key}/{candidate.market} has no devig_with"
            assert candidate.selection not in candidate.devig_with


def test_over_under_maps_to_the_matching_line():
    """The old lookup dropped `selection` entirely and would return whatever
    goal line happened to sort first."""
    for key, line in (("over_25", "over 2.5"), ("over_35", "over 3.5"),
                      ("over_45", "over 4.5"), ("over_55", "over 5.5")):
        selections = {c.selection for c in odds_map.candidates_for(key)}
        assert selections == {line}


def test_devig_removes_the_house_margin():
    # A fair coin priced at 1.90/1.90 implies 52.6% each - 105.3% total.
    # De-vigged, each leg must come back to exactly 50%.
    candidate = OddsCandidate(market="totals", selection="over 2.5", devig_with=("under 2.5",))
    prices = {"over 2.5": [1.90], "under 2.5": [1.90]}
    assert _devigged_probability(prices, candidate) == pytest.approx(0.5)


def test_devig_preserves_asymmetry():
    candidate = OddsCandidate(market="totals", selection="over 2.5", devig_with=("under 2.5",))
    prices = {"over 2.5": [1.50], "under 2.5": [2.50]}
    devigged = _devigged_probability(prices, candidate)
    raw = _implied_prob_from_odds(1.50)
    assert devigged < raw           # margin stripped out
    assert 0.55 < devigged < 0.65   # still clearly the favourite


def test_devig_uses_median_not_an_arbitrary_book():
    """The real failure: Polymarket quoted 1.111 on Over 5.5 while William Hill
    had 10.00. Taking whichever row sorted first invented an 85pp edge."""
    candidate = OddsCandidate(market="totals", selection="over 5.5", devig_with=("under 5.5",))
    prices = {"over 5.5": [1.111, 10.0, 9.35, 7.6, 13.5], "under 5.5": [1.02, 1.04, 1.03, 1.04, 1.02]}
    devigged = _devigged_probability(prices, candidate)
    # Median over-price is 9.35 -> ~10.7% raw, nowhere near the 90% the
    # outlier alone implied.
    assert devigged is not None
    assert devigged < 0.20


def test_devig_returns_none_when_the_set_is_incomplete():
    """A partial market can't be normalized without inventing the missing leg."""
    candidate = OddsCandidate(market="1x2", selection="1", devig_with=("x", "2"))
    assert _devigged_probability({"1": [2.0], "x": [3.0]}, candidate) is None


def test_devig_rejects_an_implausible_overround():
    """Junk data (here every leg at 1.01) would otherwise normalize to a
    confident-looking number built on nothing."""
    candidate = OddsCandidate(market="1x2", selection="1", devig_with=("x", "2"))
    assert _devigged_probability({"1": [1.01], "x": [1.01], "2": [1.01]}, candidate) is None


def test_devig_handles_a_three_way_market():
    candidate = OddsCandidate(market="1x2", selection="1", devig_with=("x", "2"))
    prices = {"1": [2.10], "x": [3.40], "2": [3.60]}
    devigged = _devigged_probability(prices, candidate)
    assert devigged is not None
    assert 0.42 < devigged < 0.50


def test_devigged_legs_sum_to_one():
    prices = {"1": [2.10], "x": [3.40], "2": [3.60]}
    total = sum(
        _devigged_probability(prices, OddsCandidate(market="1x2", selection=s, devig_with=tuple(o for o in ("1", "x", "2") if o != s)))
        for s in ("1", "x", "2")
    )
    assert total == pytest.approx(1.0)


def test_zero_or_negative_price_is_rejected():
    candidate = OddsCandidate(market="totals", selection="over 2.5", devig_with=("under 2.5",))
    assert _devigged_probability({"over 2.5": [0.0], "under 2.5": [1.9]}, candidate) is None
