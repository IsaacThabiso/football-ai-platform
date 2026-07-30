"""Model-vs-bookmaker edge detection. Honestly shows 'no market to compare'
for markets with no bookmaker equivalent (team_Nplus, both_10plus) rather than
hiding them or pretending they're comparable.

Two things this deliberately does NOT do, both of which produced fake edges
when it did:

  * It does not take whichever bookmaker's price happened to be written last.
    A single line carries ~15 books, and picking arbitrarily surfaced a
    Polymarket quote of 1.111 on Over 5.5 goals (implying 90%) while William
    Hill had 10.00 on the same line - a fabricated 85pp "edge" that was purely
    an artifact of which row won the sort. The median across books is used
    instead: robust to one stale or illiquid quote, and it represents what the
    market as a whole actually thinks.

  * It does not compare against raw implied probability. Bookmaker prices
    embed the house margin, so a full market's implied probabilities sum to
    well over 1 - which biases every edge negative by roughly that margin
    (12 of the first 14 edges were negative before this was fixed).
    Normalizing the mutually-exclusive set back to 1 recovers the bookmaker's
    genuine probability estimate, which is the fair thing to disagree with.
"""

from statistics import median

from flask import Blueprint, render_template

from core.db import get_connection
from models.market_registry import registry as market_registry
from models.odds_market_map import registry as odds_map

bp = Blueprint("value_bets", __name__)

EDGE_THRESHOLD = 0.10
MIN_HISTORY_MATCHES = 3
# A complete market should de-vig to an overround a little above 1. Anything
# outside this band means we're missing legs or looking at junk data, and a
# "true" probability derived from it would be meaningless.
MIN_OVERROUND = 1.0
MAX_OVERROUND = 1.60


def _implied_prob_from_odds(decimal_odds: float) -> float:
    return 1.0 / decimal_odds if decimal_odds and decimal_odds > 0 else 0.0


def _devigged_probability(prices: dict[str, list[float]], candidate) -> float | None:
    """Bookmaker's true probability for `candidate.selection`, with the house
    margin removed. Returns None when the exclusive set isn't fully priced -
    a partial set can't be normalized without inventing the missing legs.
    """
    implied: dict[str, float] = {}
    for selection in candidate.full_set:
        book_prices = prices.get(selection)
        if not book_prices:
            return None
        consensus = median(book_prices)
        p = _implied_prob_from_odds(consensus)
        if p <= 0:
            return None
        implied[selection] = p

    overround = sum(implied.values())
    if not (MIN_OVERROUND <= overround <= MAX_OVERROUND):
        return None
    return implied[candidate.selection] / overround


@bp.route("/value-bets")
def value_bets():
    conn = get_connection()
    try:
        latest_preds = conn.execute(
            """
            SELECT p.match_id, p.market, p.predicted_probability, m.match_date,
                   ht.name AS home_name, at.name AS away_name, ht.id AS home_id, at.id AS away_id
            FROM (
                SELECT *, ROW_NUMBER() OVER (PARTITION BY match_id, market ORDER BY created_at DESC) AS rn
                FROM predictions
            ) p
            JOIN matches m ON m.id = p.match_id
            JOIN teams ht ON ht.id = m.home_team_id JOIN teams at ON at.id = m.away_team_id
            WHERE p.rn = 1 AND m.status='SCHEDULED' AND date(m.match_date) BETWEEN date('now') AND date('now', '+14 days')
            """
        ).fetchall()

        # One aggregate query for every team's FINISHED-match count, instead of
        # up to 2 COUNT(*) queries per prediction row below - confirmed live
        # that EXPLAIN QUERY PLAN can't use the composite home/away indexes for
        # an (home_team_id=? OR away_team_id=?) condition, so at real
        # prediction volume (~9,700 rows in the 14-day window) the per-row
        # version made this route hang for minutes instead of loading.
        team_history_counts: dict[int, int] = {}
        for row in conn.execute(
            "SELECT team_id, COUNT(*) AS c FROM ("
            "  SELECT home_team_id AS team_id FROM matches WHERE status='FINISHED'"
            "  UNION ALL"
            "  SELECT away_team_id AS team_id FROM matches WHERE status='FINISHED'"
            ") GROUP BY team_id"
        ):
            team_history_counts[row["team_id"]] = row["c"]

        # Same fix, same reason, for odds: batch the latest odds_value per
        # (match_id, market) in one query scoped to just this window's ~500-900
        # matches, instead of one indexed-but-still-a-separate-round-trip query
        # per prediction row (odds is an append-only time series, 288k+ rows
        # and growing, so this must stay scoped rather than scan the whole table).
        # Latest price per BOOKMAKER (not per market) so the median across
        # books can be taken below. Keyed on (match_id, market) -> selection ->
        # [price per book]; `selection` is part of the key because the previous
        # version dropped it and would return an arbitrary goal line rather
        # than the 2.5 line specifically.
        match_ids = list({row["match_id"] for row in latest_preds})
        odds_lookup: dict[tuple[int, str], dict[str, list[float]]] = {}
        if match_ids:
            placeholders = ",".join("?" * len(match_ids))
            # Restrict to markets we can actually map. The odds table carries
            # 30+ market types (Asian handicaps, corner races, half-time
            # variants); pulling them all across ~500 matches meant fetching
            # hundreds of thousands of rows to then discard most of them.
            # Original casing, so this is a plain indexed equality rather than
            # LOWER(market) - the function form defeats idx_odds_latest_price
            # and measured twice as slow.
            wanted_markets = odds_map.provider_market_names
            market_ph = ",".join("?" * len(wanted_markets))

            # GROUP BY + MAX(fetched_at) rather than a ROW_NUMBER() window -
            # SQLite's bare-column rule returns the remaining columns from the
            # row that supplied the MAX, served straight from
            # idx_odds_latest_price. Measured 6x faster on the live table for
            # byte-identical rows.
            for row in conn.execute(
                f"SELECT match_id, market, selection, odds_value, MAX(fetched_at) AS fetched_at"
                f"  FROM odds WHERE match_id IN ({placeholders})"
                f"    AND market IN ({market_ph})"
                f" GROUP BY match_id, bookmaker, market, selection",
                match_ids + wanted_markets,
            ):
                if not row["odds_value"] or row["odds_value"] <= 0:
                    continue
                key = (row["match_id"], (row["market"] or "").lower())
                selection = (row["selection"] or "").lower()
                odds_lookup.setdefault(key, {}).setdefault(selection, []).append(row["odds_value"])

        edges = []
        skipped_no_odds_market = 0
        skipped_no_price = 0
        for row in latest_preds:
            market = market_registry.get(row["market"])
            if market.exclude_from_value_bets or market.ui_treatment == "novelty_longshot":
                skipped_no_odds_market += 1
                continue

            candidates = odds_map.candidates_for(row["market"])
            if not candidates:
                # No bookmaker publishes this market at all (team_Nplus etc) -
                # honestly a different thing from "we have odds but not for
                # this fixture", so it's counted separately.
                skipped_no_odds_market += 1
                continue

            thin_history = any(
                team_history_counts.get(team_id, 0) < MIN_HISTORY_MATCHES
                for team_id in (row["home_id"], row["away_id"])
            )
            if thin_history:
                continue

            implied = None
            n_books = 0
            for candidate in candidates:
                prices = odds_lookup.get((row["match_id"], candidate.market))
                if not prices:
                    continue
                implied = _devigged_probability(prices, candidate)
                if implied is not None:
                    n_books = len(prices.get(candidate.selection, []))
                    break
            if implied is None:
                skipped_no_price += 1
                continue

            edge = row["predicted_probability"] - implied
            if abs(edge) >= EDGE_THRESHOLD:
                edges.append({
                    "match_date": row["match_date"], "home_name": row["home_name"], "away_name": row["away_name"],
                    "market": market.display_name, "model_prob": row["predicted_probability"],
                    "implied_prob": implied, "edge": edge, "n_books": n_books,
                })

        edges.sort(key=lambda e: abs(e["edge"]), reverse=True)
        edges = edges[:50]
    finally:
        conn.close()

    return render_template(
        "value_bets.html", edges=edges,
        skipped_no_odds_market=skipped_no_odds_market,
        skipped_no_price=skipped_no_price,
    )
