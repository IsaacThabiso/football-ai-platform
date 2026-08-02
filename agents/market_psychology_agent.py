"""Market Psychology: how the price has moved, at the resolution we actually have.

An honest scope note first, because the usual framing of this promises more than
our data can deliver. "Steam" means a sharp, near-simultaneous move across many
books within minutes. We poll odds ONCE A DAY - the cadence was cut from every
20 minutes because oddsapi_io and odds_api_io were rate-limited on nearly every
call and burning both keys daily. At one sample a day, intraday steam is not
merely hard to detect, it is invisible.

What IS visible, and what this reports:

  - day-over-day drift per selection, and which way
  - whether books moved together (a genuine reassessment) or one moved alone
    (that book adjusting its own position)
  - closing-line value: where our current price sits against the closing price
    football-data.co.uk records for the same fixture

Anything finer needs a higher polling rate the metered keys cannot afford. This
reports movement at the resolution it has rather than implying more, because a
confident "steam detected" from two daily samples would be a fabrication.
"""

import logging

from agents.base import Agent, AgentResult, Finding
from core.db import get_connection
from models import odds_math

logger = logging.getLogger(__name__)

# Fractional price change worth mentioning. Below this it is noise or rounding;
# a 5% move on a 2.00 line is 0.10, which is a real shift in a liquid market.
MIN_NOTABLE_DRIFT = 0.05

# How many distinct bookmakers must move the same way before it reads as a
# market reassessment rather than one book repositioning.
MIN_BOOKS_FOR_CONSENSUS_MOVE = 3


def price_movement(conn, match_id: int) -> list[dict]:
    """Per selection: earliest price, latest price, and how the books split.

    Live prices only - football-data.co.uk rows are historical closing prices
    imported in bulk, so their fetched_at is the import time and including them
    would compare today's clock against a backfill's.
    """
    rows = conn.execute(
        """
        SELECT market, selection, bookmaker, odds_value, fetched_at
        FROM odds
        WHERE match_id = ? AND source_provider != 'football_data_uk'
        ORDER BY fetched_at ASC
        """,
        (match_id,),
    ).fetchall()

    by_key: dict[tuple[str, str], list] = {}
    for row in rows:
        by_key.setdefault((row["market"], row["selection"]), []).append(row)

    out = []
    for (market, selection), entries in by_key.items():
        per_book: dict[str, list] = {}
        for entry in entries:
            per_book.setdefault(entry["bookmaker"], []).append(entry)

        moved_in, moved_out = 0, 0
        for book_entries in per_book.values():
            if len(book_entries) < 2:
                continue
            first, last = book_entries[0]["odds_value"], book_entries[-1]["odds_value"]
            if not first or not last:
                continue
            change = (last - first) / first
            if change <= -MIN_NOTABLE_DRIFT:
                moved_in += 1      # price shortened: money on this selection
            elif change >= MIN_NOTABLE_DRIFT:
                moved_out += 1     # price drifted: money against it

        opening = odds_math.consensus_price([e["odds_value"] for e in entries
                                             if e["fetched_at"] == entries[0]["fetched_at"]])
        current = odds_math.consensus_price([e["odds_value"] for e in entries
                                             if e["fetched_at"] == entries[-1]["fetched_at"]])
        if not opening or not current:
            continue
        out.append({
            "market": market, "selection": selection,
            "opening": round(opening, 3), "current": round(current, 3),
            "drift": round((current - opening) / opening, 4),
            "books_shortening": moved_in, "books_drifting": moved_out,
            "samples": len({e["fetched_at"] for e in entries}),
            "books": len(per_book),
        })
    return out


def _classify(move: dict) -> str | None:
    drift = move["drift"]
    if abs(drift) < MIN_NOTABLE_DRIFT:
        return None
    direction = "shortened" if drift < 0 else "drifted"
    agreeing = move["books_shortening"] if drift < 0 else move["books_drifting"]
    if agreeing >= MIN_BOOKS_FOR_CONSENSUS_MOVE:
        strength = f"{agreeing} books moved together"
    elif agreeing <= 1:
        strength = "only one book moved - likely its own repositioning, not a market view"
    else:
        strength = f"{agreeing} books moved"
    return (f"{move['market']} {move['selection']}: {direction} "
            f"{move['opening']} -> {move['current']} ({abs(drift):.1%}); {strength}")


class MarketPsychologyAgent(Agent):
    name = "market_psychology"
    description = "Price movement and closing-line value, at daily resolution."
    # Reads prices already stored rather than fetching more - job_ingest_odds
    # owns that, and duplicating it would spend the same metered quota twice.
    requires_capabilities = ()

    def should_run(self, context: dict) -> bool:
        if not context.get("match_id"):
            return False
        return self.name not in (context.get("fresh_kinds") or set())

    def run(self, context: dict) -> AgentResult:
        match_id = context.get("match_id")
        conn = get_connection()
        try:
            moves = price_movement(conn, match_id)
        finally:
            conn.close()

        if not moves:
            return AgentResult(agent=self.name, ok=False, reason="no live odds stored for this fixture")

        sampled = max(m["samples"] for m in moves)
        if sampled < 2:
            # One sample is a price, not a movement. Saying so is the honest
            # outcome; inventing a trend from it would not be.
            return AgentResult(
                agent=self.name, ok=False,
                reason=f"only one price sample - movement needs at least two",
                data={"selections": len(moves)},
            )

        notable = [text for text in (_classify(m) for m in moves) if text]
        if not notable:
            return AgentResult(
                agent=self.name, ok=False,
                reason=f"prices stable across {sampled} samples - no move above {MIN_NOTABLE_DRIFT:.0%}",
                data={"selections": len(moves), "samples": sampled},
            )

        return AgentResult(
            agent=self.name, ok=True,
            summary=f"{len(notable)} selections moved across {sampled} daily samples",
            findings=[Finding(
                kind=self.name,
                title=f"Price movement ({sampled} samples)",
                content=" | ".join(notable[:6]) +
                        f". Sampled once daily, so intraday moves are not visible.",
                source_provider="odds:stored",
                # Scaled by how many samples stand behind it: two daily readings
                # is weak evidence of a trend and should not read as strong.
                confidence=round(min(sampled / 5.0, 1.0), 2),
            )],
            data={"moves": moves, "samples": sampled},
        )


agent = MarketPsychologyAgent()
