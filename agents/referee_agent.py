"""Referee Intelligence: who is officiating, and what that historically means.

Measured across 286 referees with 50+ matches in our own history:

    highest   B Atkinson   4.67 cards/match
    median    S Reid       3.20
    lowest    G Cain       1.20 cards/match

A 3.9x spread that no feature in the model captures. That is the case for this
agent existing.

It has to RETRIEVE before it can compute. All 63,891 refereed matches we hold
are FINISHED ones - for a fixture that has not kicked off, the appointed
official is not in the database at all, so an agent that only read tables would
have nothing to say about precisely the matches we predict. It asks
API-Football first (one date-scoped call covers every fixture that day), falls
back to web search when that quota is spent, and writes what it finds to
matches.referee so the column it depends on fills in over time.

It reports a tendency and a sample size. It never reports a probability - per
CLAUDE.md, and the miscalibration that rule was written after.
"""

import logging
import re

from agents.base import Agent, AgentResult, Finding
from core.db import get_connection
from core.orchestrator import call
from ingestion.common import normalize
from ingestion.research_ingestion import _search_snippets

logger = logging.getLogger(__name__)

# Shrinkage constant for the empirical-Bayes pull toward the league mean. At
# n = k the reported rate sits halfway between this referee and the league; at
# n = 60 it is ~86% the referee's own. Chosen so a referee needs roughly a
# season before their reputation outweighs the baseline - without it, an
# official with eight matches and a couple of bad-tempered derbies would be
# reported as extreme with total confidence.
SHRINKAGE_K = 10

# Below this a referee's own history says nothing at all and only the league
# mean is worth reporting.
MIN_MATCHES_TO_REPORT = 5


def _clean_name(raw: str) -> str:
    """Strip country suffixes and honorifics providers append."""
    name = re.sub(r"\s*\((?:[^)]*)\)\s*$", "", (raw or "").strip())
    name = name.split(",")[0].strip()
    return re.sub(r"^(mr\.?|referee)\s+", "", name, flags=re.IGNORECASE).strip()


def referee_profile(conn, referee: str) -> dict | None:
    """Card, foul and discipline rates for one official, shrunk to the mean.

    The raw average is kept alongside the shrunk one so a reader can see how
    much of the reported figure is this referee and how much is the baseline.
    """
    rows = conn.execute(
        """
        SELECT s.yellow_cards_home + s.yellow_cards_away AS cards,
               s.red_cards_home + s.red_cards_away AS reds,
               s.fouls_home + s.fouls_away AS fouls,
               s.yellow_cards_home AS home_cards, s.yellow_cards_away AS away_cards
        FROM matches m JOIN match_stats s ON s.match_id = m.id
        WHERE m.referee = ? AND s.yellow_cards_home IS NOT NULL
        """,
        (referee,),
    ).fetchall()
    if not rows:
        return None

    baseline = conn.execute(
        "SELECT AVG(s.yellow_cards_home + s.yellow_cards_away) AS cards, "
        "       AVG(s.red_cards_home + s.red_cards_away) AS reds, "
        "       AVG(s.fouls_home + s.fouls_away) AS fouls "
        "FROM match_stats s WHERE s.yellow_cards_home IS NOT NULL"
    ).fetchone()

    n = len(rows)
    raw_cards = sum(r["cards"] for r in rows) / n
    raw_reds = sum(r["reds"] for r in rows) / n
    fouls_rows = [r["fouls"] for r in rows if r["fouls"] is not None]
    raw_fouls = sum(fouls_rows) / len(fouls_rows) if fouls_rows else None

    weight = n / (n + SHRINKAGE_K)
    league_cards = baseline["cards"] or raw_cards
    league_reds = baseline["reds"] or raw_reds

    home_cards = sum(r["home_cards"] for r in rows)
    away_cards = sum(r["away_cards"] for r in rows)
    total_cards = home_cards + away_cards

    return {
        "referee": referee,
        "matches": n,
        "cards_per_match_raw": round(raw_cards, 2),
        "cards_per_match": round(weight * raw_cards + (1 - weight) * league_cards, 2),
        "league_cards_per_match": round(league_cards, 2),
        "reds_per_match": round(weight * raw_reds + (1 - weight) * league_reds, 3),
        "fouls_per_match": round(raw_fouls, 1) if raw_fouls is not None else None,
        # Fouls per card separates a strict referee (many fouls called, few
        # cards) from a card-happy one (cards for fewer fouls).
        "fouls_per_card": round(raw_fouls / raw_cards, 1) if raw_fouls and raw_cards else None,
        "home_card_share": round(home_cards / total_cards, 3) if total_cards else None,
        "shrinkage_weight": round(weight, 2),
    }


def _describe(profile: dict) -> str:
    delta = profile["cards_per_match"] - profile["league_cards_per_match"]
    if abs(delta) < 0.25:
        tendency = "around the league average"
    elif delta > 0:
        tendency = f"{delta:.2f} cards/match ABOVE the league average"
    else:
        tendency = f"{abs(delta):.2f} cards/match BELOW the league average"
    parts = [
        f"{profile['referee']}: {profile['cards_per_match']} cards/match ({tendency}), "
        f"from {profile['matches']} matches"
    ]
    if profile["matches"] < 25:
        parts.append(f"raw rate {profile['cards_per_match_raw']} pulled toward the "
                     f"{profile['league_cards_per_match']} baseline on thin evidence")
    if profile["fouls_per_card"]:
        parts.append(f"{profile['fouls_per_card']} fouls per card")
    if profile["reds_per_match"] and profile["reds_per_match"] > 0.15:
        parts.append(f"sends someone off in {profile['reds_per_match']:.0%} of matches")
    return "; ".join(parts) + "."


class RefereeAgent(Agent):
    name = "referee_intel"
    description = "Appointed official and their historical card and foul tendencies."
    # fixtures for the appointment, web_search as the fallback when API-Football's
    # 100/day is spent. Declared so the coordinator's budget guard can see them.
    requires_capabilities = ("fixtures",)

    def should_run(self, context: dict) -> bool:
        if not (context.get("home_name") and context.get("away_name")):
            return False
        return self.name not in (context.get("fresh_kinds") or set())

    # -- retrieve --------------------------------------------------------

    def _from_stored(self, conn, match_id: int) -> str | None:
        row = conn.execute("SELECT referee FROM matches WHERE id=?", (match_id,)).fetchone()
        return _clean_name(row["referee"]) if row and row["referee"] else None

    def _from_provider(self, home: str, away: str, match_date: str | None) -> tuple[str | None, str]:
        """(referee, how). Empty referee with how='none_appointed' is a real
        answer; how='unavailable' means we could not ask."""
        if not match_date:
            return None, "unavailable"
        result = call("referee", date=match_date[:10])
        if not result.ok:
            return None, "unavailable"
        target_home, target_away = normalize(home), normalize(away)
        for entry in result.data or []:
            if normalize(entry.get("home") or "") == target_home and \
                    normalize(entry.get("away") or "") == target_away:
                return _clean_name(entry.get("referee")), "provider"
        return None, "none_appointed"

    def _from_search(self, home: str, away: str) -> str | None:
        """Last resort. Only accepts a name that we already have history for -
        a search snippet is far too loose to invent an official from."""
        snippets = _search_snippets(f"{home} vs {away} referee appointed")
        if not snippets:
            return None
        conn = get_connection()
        try:
            known = {r["referee"] for r in conn.execute(
                "SELECT DISTINCT referee FROM matches WHERE referee IS NOT NULL") if r["referee"]}
        finally:
            conn.close()
        blob = " ".join(f"{s.get('title', '')} {s.get('content', '')}" for s in snippets)
        for name in known:
            if len(name) >= 6 and name.lower() in blob.lower():
                return name
        return None

    # -- run -------------------------------------------------------------

    def run(self, context: dict) -> AgentResult:
        home, away = context.get("home_name"), context.get("away_name")
        match_id = context.get("match_id")
        if not home or not away:
            return self._skip("missing team names")

        conn = get_connection()
        try:
            referee = self._from_stored(conn, match_id) if match_id else None
        finally:
            conn.close()

        source = "stored"
        if not referee:
            # Connection closed before the network call - holding a write
            # transaction across a request is what produced "database is
            # locked" five separate times in this codebase.
            referee, how = self._from_provider(home, away, context.get("match_date"))
            source = how
            if not referee and how != "none_appointed":
                referee = self._from_search(home, away)
                source = "search" if referee else how

        if not referee:
            return AgentResult(
                agent=self.name, ok=False,
                reason=("no official appointed yet" if source == "none_appointed"
                        else "could not retrieve the appointed official"),
                data={"retrieval": source},
            )

        conn = get_connection()
        try:
            if match_id and source != "stored":
                # Backfill the column this agent depends on, so the next run for
                # this fixture costs no quota at all.
                conn.execute("UPDATE matches SET referee=? WHERE id=? AND referee IS NULL",
                             (referee, match_id))
                conn.commit()
            profile = referee_profile(conn, referee)
        finally:
            conn.close()

        if profile is None or profile["matches"] < MIN_MATCHES_TO_REPORT:
            return AgentResult(
                agent=self.name, ok=False,
                reason=f"{referee} appointed, but we hold "
                       f"{profile['matches'] if profile else 0} matches of their history",
                data={"referee": referee, "retrieval": source},
            )

        return AgentResult(
            agent=self.name, ok=True,
            summary=f"{referee}, {profile['cards_per_match']} cards/match over {profile['matches']} matches",
            findings=[Finding(
                kind=self.name,
                title=f"Referee: {referee}",
                content=_describe(profile),
                source_provider=f"referee:{source}",
                # Confidence is about how much evidence stands behind the
                # tendency, NOT how likely any outcome is.
                confidence=round(profile["shrinkage_weight"], 3),
            )],
            data=profile | {"retrieval": source},
        )


agent = RefereeAgent()
