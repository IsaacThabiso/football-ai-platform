"""Bookmaker-price maths, shared by /value-bets and the odds agent.

Extracted so the route and the agent cannot drift apart - two implementations
of de-vigging that disagree would produce two different "fair" prices for the
same match, and there would be no way to tell which page was lying.

Everything here operates on a single multi-bookmaker snapshot. That is a real
limitation, stated plainly: steam, reverse line movement and closing-line value
all need repeated intra-day snapshots, and odds ingestion currently runs once a
day. Those metrics are therefore absent rather than approximated.
"""

from statistics import median

# A complete market should de-vig to an overround a little above 1. Outside this
# band we are either missing legs or looking at junk, and a "true" probability
# derived from it would be meaningless.
MIN_OVERROUND = 1.0
MAX_OVERROUND = 1.60

# A book this far from consensus is treated as an outlier rather than as a
# price. Not hypothetical: Polymarket quoted 1.111 on Over 5.5 goals (implying
# 90%) while William Hill had 10.00 on the same line, and taking whichever row
# sorted first invented an 85pp edge out of nothing.
OUTLIER_RATIO = 2.0

# Kelly is capped at a quarter. Full Kelly assumes the model's probability is
# exactly right; ours carries real calibration error, and full-Kelly staking on
# a slightly-wrong edge is how bankrolls die.
KELLY_FRACTION_CAP = 0.25


def implied_prob(decimal_odds: float) -> float:
    return 1.0 / decimal_odds if decimal_odds and decimal_odds > 0 else 0.0


def consensus_price(prices: list[float]) -> float | None:
    """Median across books - robust to one stale or illiquid quote in a way the
    mean and the best price are not."""
    valid = [p for p in prices if p and p > 0]
    return median(valid) if valid else None


def devigged_probability(prices_by_selection: dict[str, list[float]], selection: str,
                          others: tuple[str, ...]) -> float | None:
    """The bookmaker's true probability for `selection`, house margin removed.

    Returns None when the mutually-exclusive set isn't fully priced - a partial
    set cannot be normalized without inventing the missing legs.
    """
    implied: dict[str, float] = {}
    for name in (selection,) + tuple(others):
        prices = prices_by_selection.get(name)
        if not prices:
            return None
        # A leg whose quotes disagree beyond what a real market does is not
        # safe to de-vig - the median would land in whichever cluster held more
        # books. Better to price nothing than to price the wrong thing.
        if not market_coherence(prices)["coherent"]:
            return None
        consensus = consensus_price(prices)
        if consensus is None:
            return None
        p = implied_prob(consensus)
        if p <= 0:
            return None
        implied[name] = p

    overround = sum(implied.values())
    if not (MIN_OVERROUND <= overround <= MAX_OVERROUND):
        return None
    return implied[selection] / overround


def fair_odds(probability: float) -> float | None:
    """Decimal price at which a bet on `probability` breaks even."""
    return 1.0 / probability if probability and probability > 0 else None


def expected_value(model_probability: float, decimal_odds: float) -> float:
    """EV per 1 unit staked. Positive means the price is better than our
    estimate of the true chance."""
    if not decimal_odds or decimal_odds <= 0:
        return 0.0
    return model_probability * (decimal_odds - 1.0) - (1.0 - model_probability)


def kelly_fraction(model_probability: float, decimal_odds: float,
                    cap: float = KELLY_FRACTION_CAP) -> float:
    """Fraction of bankroll by the Kelly criterion, capped and floored at 0.

    Sizing guidance only. A negative Kelly means "don't bet", not "bet the
    other side" - the opposite side has its own price and its own margin.
    """
    b = (decimal_odds or 0.0) - 1.0
    if b <= 0:
        return 0.0
    q = 1.0 - model_probability
    raw = (b * model_probability - q) / b
    return max(0.0, min(raw, cap))


# Books shade a line against each other, but they are pricing the SAME event,
# so their quotes should sit close together. Beyond this ratio between the
# upper and lower quartile, the quotes are not describing one market.
#
# This is not hypothetical. On a live fixture, `totals / over 2.5` returned a
# bimodal set - roughly 60% of books at 1.29-1.48 and 40% at 2.85-4.75, all
# under the identical label. Two different things are pooled there (the second
# cluster implies ~23%, nowhere near Over 2.5 in a match priced at 1.45). No
# outlier rule can repair that: a fixed ratio clipped the tail arbitrarily and
# an IQR fence just widened to swallow both clusters. The only honest response
# is to refuse to price the market and say why.
MAX_QUARTILE_RATIO = 1.5


def _quartiles(values: list[float]) -> tuple[float, float]:
    ordered = sorted(values)
    n = len(ordered)
    lower, upper = ordered[: n // 2], ordered[(n + 1) // 2:]
    return median(lower), median(upper)


def market_coherence(prices: list[float]) -> dict:
    """Are these quotes plausibly all pricing the same outcome?

    Returns the quartile ratio and a verdict. An incoherent market must not be
    de-vigged or bet into - the median would land in whichever cluster happens
    to hold more books, which is luck, not analysis.
    """
    values = [p for p in prices if p and p > 0]
    if len(values) < 6:
        # Too few quotes to judge; treat as coherent and let the outlier rule
        # and the overround band do the filtering.
        return {"coherent": True, "quartile_ratio": None, "n": len(values)}
    q1, q3 = _quartiles(values)
    ratio = (q3 / q1) if q1 > 0 else float("inf")
    return {
        "coherent": ratio <= MAX_QUARTILE_RATIO,
        "quartile_ratio": round(ratio, 3),
        "n": len(values),
    }


def price_outliers(prices: list[tuple[str, float]]) -> list[dict]:
    """Books whose price is implausibly far from where the market sits.

    Uses Tukey's IQR fence when there are enough quotes, falling back to a
    fixed ratio for thin markets. A fixed ratio alone is the wrong tool because
    it is scale-dependent: 2x is absurd on a 1.50 favourite but entirely normal
    on a 9.00 longshot. Measured live on a fixture with 100+ books, the ratio
    rule let a 3.00 quote through against a 1.51 consensus (1.98x, just under
    the cut) which alone produced a +68% expected value.

    Returned rather than silently dropped, because an outlier is occasionally
    the genuine best price and often a broken feed - but callers must not bet
    into one, which is why the agent excludes them from best-price selection.
    """
    values = [p for _, p in prices if p and p > 0]
    if len(values) < 3:
        return []
    mid = median(values)
    if mid <= 0:
        return []

    if len(values) >= 8:
        q1, q3 = _quartiles(values)
        iqr = q3 - q1
        # A market where every book agrees exactly has zero IQR; fall back to a
        # proportional band so identical quotes don't make every deviation an
        # outlier.
        spread = iqr if iqr > 0 else mid * 0.10
        low, high = q1 - 1.5 * spread, q3 + 1.5 * spread
    else:
        low, high = mid / OUTLIER_RATIO, mid * OUTLIER_RATIO

    out = []
    for bookmaker, price in prices:
        if not price or price <= 0:
            continue
        if price < low or price > high:
            out.append({
                "bookmaker": bookmaker, "price": price,
                "consensus": round(mid, 3), "ratio": round(price / mid, 2),
            })
    return out


def arbitrage(best_prices: dict[str, float]) -> dict | None:
    """Cross-book arbitrage over one mutually-exclusive set.

    Genuinely computable from a single snapshot, unlike steam: take the best
    price each outcome has anywhere, and if their implied probabilities sum to
    under 1 the set is bettable for a guaranteed return. Real ones are rare and
    usually vanish before they can be taken - reported as information, not as
    a recommendation.
    """
    if len(best_prices) < 2:
        return None
    total = sum(implied_prob(p) for p in best_prices.values())
    if total <= 0 or total >= 1.0:
        return None
    return {
        "implied_total": round(total, 4),
        "margin": round(1.0 - total, 4),
        "stakes": {k: round(implied_prob(v) / total, 4) for k, v in best_prices.items()},
    }
