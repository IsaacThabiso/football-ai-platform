"""Expected lineup and availability.

This closes the half of the goalscorer model that measured data cannot supply.
The model is:

    lambda = goals_per_90 * (expected_minutes / 90) * opponent_adjustment

`goals_per_90` now comes from real season scorer tables. `expected_minutes`
was falling back to a flat per-position constant for everyone - so a suspended
striker and a nailed-on starter were treated identically. Whether a player is
injured, suspended or benched is genuinely reported in team news and nowhere
in a stats API's historical rows, which makes search the right source for it.

Critically, this agent does NOT invent a scoring rate. It only adjusts how
much of a match a player is expected to be on the pitch, and it will only
lower that figure below the default, never raise it - so a bad retrieval can
make the model more conservative but never manufacture confidence.
"""

import logging
import re

from agents.base import Agent, AgentResult, Finding
from ingestion.research_ingestion import _news_snippets, _search_snippets

logger = logging.getLogger(__name__)

# Ordered most-severe first: a player described as both "doubtful" and "out"
# should be treated as out.
_AVAILABILITY_PATTERNS: tuple[tuple[str, str, float], ...] = (
    ("out", r"\b(?:ruled out|sidelined|will miss|out for|suspended|banned|red card|injured)\b", 0.0),
    ("doubtful", r"\b(?:doubt|doubtful|fitness test|assessed|race against time|questionable)\b", 0.35),
    ("returning", r"\b(?:returns?|back in (?:the )?squad|fit again|available again|recovered)\b", 0.9),
)


class LineupAgent(Agent):
    name = "lineup"
    description = "Expected lineup, injuries and suspensions for an upcoming fixture."

    requires_capabilities = ("web_search",)

    def should_run(self, context: dict) -> bool:
        if not (context.get("home_name") and context.get("away_name")):
            return False
        # Skip when this fixture already has fresh lineup findings. Without
        # this the agent re-ran its searches on every coordinator pass and
        # re-fetched identical results - pure quota waste, caught by running
        # two passes back to back and seeing 8 findings written twice.
        return self.name not in (context.get("fresh_kinds") or set())

    def run(self, context: dict) -> AgentResult:
        home, away = context.get("home_name"), context.get("away_name")
        if not home or not away:
            return self._skip("missing team names")

        findings: list[Finding] = []
        for team in (home, away):
            query = f"{team} expected lineup injuries suspensions team news"
            for snippet in _search_snippets(query) + _news_snippets(f"{team} injury team news"):
                findings.append(Finding(
                    kind="lineup",
                    title=snippet.get("title") or f"{team} team news",
                    content=snippet.get("content") or "",
                    source_provider=snippet.get("provider"),
                    source_url=snippet.get("url"),
                ))

        if not findings:
            return AgentResult(
                agent=self.name, ok=False,
                reason="no lineup or team-news results returned by any search/news provider",
            )

        availability = self._extract_availability(findings, context.get("player_names") or [])
        return AgentResult(
            agent=self.name, ok=True,
            summary=f"{len(findings)} lineup/news snippets for {home} vs {away}; "
                    f"{len(availability)} player availability signals",
            findings=findings,
            data={"availability": availability},
        )

    def _extract_availability(self, findings: list[Finding], player_names: list[str]) -> dict[str, dict]:
        """Match known squad names against availability language in the text.

        Deliberately keyed on players we already hold rather than on names
        pulled out of prose. Extracting names from snippets is exactly what
        produced "League History" and "Stadion Widzewa" as players in the old
        squad scraper - so this only ever annotates a roster we already trust.
        """
        if not player_names:
            return {}
        blob = "\n".join(f"{f.title} {f.content}" for f in findings)
        sentences = re.split(r"(?<=[.!?])\s+|\n+", blob)

        out: dict[str, dict] = {}
        for name in player_names:
            # Surname is what match reports actually use.
            surname = name.split()[-1] if name.split() else name
            if len(surname) < 4:
                continue
            for sentence in sentences:
                if not re.search(rf"\b{re.escape(surname)}\b", sentence, re.I):
                    continue
                for status, pattern, factor in _AVAILABILITY_PATTERNS:
                    if re.search(pattern, sentence, re.I):
                        prior = out.get(name)
                        # Keep the most pessimistic reading.
                        if prior is None or factor < prior["minutes_factor"]:
                            out[name] = {
                                "status": status,
                                "minutes_factor": factor,
                                "evidence": sentence.strip()[:240],
                            }
                        break
        return out


agent = LineupAgent()
