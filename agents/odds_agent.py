"""Odds Intelligence: turn a multi-bookmaker snapshot into decision-grade numbers.

For each market on a fixture it produces fair odds, edge, expected value, a
capped Kelly stake, the spread of disagreement between books, any price far
enough from consensus to be suspect, and a cross-book arbitrage check.

**What this deliberately does not produce, and why.** Steam, reverse line
movement and closing-line value all require repeated intra-day snapshots of the
same line. Odds ingestion runs once a day, so those signals do not exist in the
data. Emitting them would mean inventing them - so they are absent, and the UI
should say so rather than show a fabricated "sharp money" indicator.

Reads odds and predictions already in the database, so it costs no provider
quota at all and can run on every fixture that has prices.
"""

import logging

from agents.base import Agent, AgentResult, Finding
from models.market_registry import registry as market_registry
from models.odds_market_map import registry as odds_map
from models.odds_math import (
    arbitrage,
    consensus_price,
    devigged_probability,
    expected_value,
    fair_odds,
    kelly_fraction,
    market_coherence,
    price_outliers,
)

logger = logging.getLogger(__name__)

# Only surface a market when the model and the book actually disagree. Below
# this the "edge" is well inside our own calibration error and reporting it
# would be noise dressed as signal.
MIN_EDGE_TO_REPORT = 0.05


class OddsAgent(Agent):
    name = "odds_intel"
    description = "Fair odds, EV, Kelly, book disagreement, outliers and arbitrage from one snapshot."
    # Reads the local database only - no external call, so no capability gate.
    requires_capabilities = ()

    def should_run(self, context: dict) -> bool:
        return bool(context.get("has_odds"))

    def run(self, context: dict) -> AgentResult:
        conn = context.get("conn")
        if conn is None:
            from core.db import get_connection
            conn = get_connection()
            own_conn = True
        else:
            own_conn = False
        match_id = context["match_id"]

        try:
            prices = self._latest_prices(conn, match_id)
            if not prices:
                return AgentResult(agent=self.name, ok=False, reason="no bookmaker prices for this fixture")
            model_probs = self._model_probabilities(conn, match_id)
            if not model_probs:
                return AgentResult(agent=self.name, ok=False, reason="no model predictions for this fixture")
        finally:
            if own_conn:
                conn.close()

        assessments = []
        for market_key, model_p in model_probs.items():
            for candidate in odds_map.candidates_for(market_key):
                by_selection = prices.get(candidate.market)
                if not by_selection:
                    continue
                assessment = self._assess(market_key, model_p, candidate, by_selection)
                if assessment:
                    assessments.append(assessment)
                    break  # first provider spelling that prices this market wins

        if not assessments:
            return AgentResult(
                agent=self.name, ok=False,
                reason="prices exist but no market could be fully de-vigged against a model probability",
            )

        flagged = [a for a in assessments if abs(a["edge"]) >= MIN_EDGE_TO_REPORT]
        arbs = [a for a in assessments if a.get("arbitrage")]
        outliers = sum(len(a["outliers"]) for a in assessments)

        # Persist the assessment so it survives the run and is inspectable
        # later - otherwise this agent's entire output existed only in memory
        # and the ledger recorded "0 findings" for work it had actually done.
        findings = [Finding(
            kind=self.name,
            title=f"{a['market_display']} - {a['selection']}",
            content=(
                f"model={a['model_probability']:.3f} book={a['book_probability']:.3f} "
                f"edge={a['edge']:+.3f} fair={a['fair_odds']:.2f} "
                f"consensus={a['consensus_odds']:.2f} best={a['best_odds']:.2f} "
                f"({a['best_bookmaker']}, {a['n_books']} books) "
                f"EV={a['expected_value']:+.3f} kelly={a['kelly_fraction']:.3f}"
                + (f" OUTLIERS={a['outliers']}" if a["outliers"] else "")
                + (f" ARBITRAGE={a['arbitrage']}" if a.get("arbitrage") else "")
            ),
            source_provider="model+bookmakers",
            # match_research is unique on (match_id, kind, source_url); these
            # rows have no URL, so a synthetic key keeps one row per market
            # rather than collapsing them all onto a single NULL.
            source_url=f"internal://odds_intel/{a['market']}/{a['selection']}",
        ) for a in assessments]

        return AgentResult(
            agent=self.name, ok=True, findings=findings,
            summary=(
                f"{len(assessments)} markets priced; {len(flagged)} with edge >= "
                f"{MIN_EDGE_TO_REPORT:.0%}; {outliers} outlier prices; {len(arbs)} arbitrage"
            ),
            data={
                "assessments": assessments,
                "flagged": flagged,
                "arbitrage": arbs,
                # Named so a consumer cannot mistake absence for "no movement".
                "unavailable": ["steam", "line_movement", "closing_line_value"],
                "unavailable_reason": "requires intra-day odds snapshots; ingestion runs daily",
            },
        )

    def _latest_prices(self, conn, match_id: int) -> dict[str, dict[str, list[tuple[str, float]]]]:
        """market -> selection -> [(bookmaker, price)], latest per book.

        GROUP BY + MAX(fetched_at) rather than a ROW_NUMBER() window: SQLite's
        bare-column rule returns the other columns from the row supplying the
        MAX and reads straight from idx_odds_latest_price - measured 6x faster
        on this table for identical rows.
        """
        out: dict[str, dict[str, list[tuple[str, float]]]] = {}
        for row in conn.execute(
            "SELECT bookmaker, market, selection, odds_value, MAX(fetched_at) AS fetched_at "
            "FROM odds WHERE match_id=? GROUP BY bookmaker, market, selection",
            (match_id,),
        ):
            if not row["odds_value"] or row["odds_value"] <= 0:
                continue
            market = (row["market"] or "").lower()
            selection = (row["selection"] or "").lower()
            out.setdefault(market, {}).setdefault(selection, []).append(
                (row["bookmaker"], row["odds_value"])
            )
        return out

    def _model_probabilities(self, conn, match_id: int) -> dict[str, float]:
        rows = conn.execute(
            "SELECT market, predicted_probability FROM ("
            "  SELECT market, predicted_probability,"
            "         ROW_NUMBER() OVER (PARTITION BY market ORDER BY created_at DESC) AS rn"
            "  FROM predictions WHERE match_id=?"
            ") WHERE rn=1",
            (match_id,),
        ).fetchall()
        return {r["market"]: r["predicted_probability"] for r in rows}

    def _assess(self, market_key: str, model_p: float, candidate, by_selection: dict) -> dict | None:
        price_lists = {sel: [p for _, p in quotes] for sel, quotes in by_selection.items()}
        book_prob = devigged_probability(price_lists, candidate.selection, candidate.devig_with)
        if book_prob is None:
            return None

        quotes = by_selection.get(candidate.selection, [])
        if not quotes:
            return None

        # Refuse markets whose quotes aren't all pricing the same thing. Seen
        # live: `totals / over 2.5` came back bimodal, ~60% of books at
        # 1.29-1.48 and 40% at 2.85-4.75 under one label. De-vigging that
        # yields whichever cluster happened to hold more books.
        coherence = market_coherence([p for _, p in quotes])
        if not coherence["coherent"]:
            logger.info(
                f"{market_key}/{candidate.selection}: incoherent quotes "
                f"(Q3/Q1={coherence['quartile_ratio']} across {coherence['n']} books) - skipping"
            )
            return None

        consensus = consensus_price([p for _, p in quotes])
        if consensus is None:
            return None

        # Take the best price among quotes that are NOT outliers. Using the raw
        # maximum re-created the exact bug that broke value-bets: with 105 books
        # on a line, one quoted 51.00 on Over 4.5 while consensus sat at 5.00,
        # which yielded a fake +624% EV and a positive Kelly stake. Flagging an
        # outlier while still betting into it is worse than not detecting it.
        outliers = price_outliers(quotes)
        outlier_books = {o["bookmaker"] for o in outliers}
        usable = [q for q in quotes if q[0] not in outlier_books] or quotes
        best_bookmaker, best_price = max(usable, key=lambda q: q[1])

        market = market_registry.get(market_key)
        # EV and Kelly use the BEST available price - that is the bet you could
        # actually place - while the edge is measured against de-vigged
        # consensus, which is the market's honest opinion.
        return {
            "market": market_key,
            "market_display": getattr(market, "display_name", market_key),
            "selection": candidate.selection,
            "model_probability": round(model_p, 4),
            "book_probability": round(book_prob, 4),
            "edge": round(model_p - book_prob, 4),
            "fair_odds": round(fair_odds(model_p) or 0.0, 3),
            "consensus_odds": round(consensus, 3),
            "best_odds": round(best_price, 3),
            "best_bookmaker": best_bookmaker,
            "expected_value": round(expected_value(model_p, best_price), 4),
            "kelly_fraction": round(kelly_fraction(model_p, best_price), 4),
            "n_books": len(quotes),
            # How much books disagree. A wide spread is where value hides - and
            # also where a stale line hides, which is why outliers ride along.
            "book_spread": round((best_price / consensus) - 1.0, 4) if consensus else 0.0,
            "outliers": outliers,
            "arbitrage": arbitrage({
                sel: max((p for _, p in q), default=0.0)
                for sel, q in by_selection.items()
                if sel in candidate.full_set
            }),
        }


agent = OddsAgent()
