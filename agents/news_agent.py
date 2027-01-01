"""News Intelligence: retrieve pre-match reporting and score how much it's worth.

The existing research sweep already fetches snippets. What this adds is
*discrimination* - a fixture query returns the club's own injury announcement
next to a tipster site recycling last week's rumour, and treating those as equal
evidence is how an analyst ends up confidently wrong.

Every article is scored on three independent axes, combined into one confidence:

  source_tier   who published it       (config/news_sources.yaml)
  recency       how old it is          (a week-old injury note is near worthless)
  relevance     does it actually concern this fixture

Runs through the generic call("web_search") / call("news") chains, so it
inherits provider fallback across exa / tavily / serpstack / currentsapi /
newsdata_io without implementing any of it.

It classifies and scores retrieved text. It does not emit a probability - per
CLAUDE.md an LLM may phrase an already-computed number, never supply one.
"""

import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import yaml

from agents.base import Agent, AgentResult, Finding
from ingestion.research_ingestion import _news_snippets, _search_snippets

logger = logging.getLogger(__name__)

SOURCES_PATH = Path(__file__).resolve().parent.parent / "config" / "news_sources.yaml"

# Below this, an article is retrieved but not stored - it is noise, and storing
# it would only dilute the prompt the analyst later builds.
#
# Calibrated against live scores rather than picked: an unlisted-but-legitimate
# regional outlet naming one of the two clubs lands near 0.20, an established
# outlet naming both lands near 0.60, and an off-topic result scores exactly
# 0.0 because relevance is multiplicative. 0.18 therefore admits real local
# coverage - which is most of what exists for smaller clubs - while still
# rejecting everything about the wrong match. Set at 0.30 initially, which
# discarded 100% of articles across two live fixtures.
MIN_CONFIDENCE_TO_STORE = 0.18

# Half-life in days for recency decay. Team news moves fast; two days old is
# already worth roughly half of fresh.
RECENCY_HALF_LIFE_DAYS = 2.0

_TOPIC_QUERIES = (
    "{team} injury news",
    "{team} manager press conference",
    "{team} suspension squad news",
)


def _load_sources() -> tuple[dict[str, tuple[str, float]], str, float]:
    with open(SOURCES_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    host_map: dict[str, tuple[str, float]] = {}
    for tier_name, tier in (cfg.get("tiers") or {}).items():
        weight = float(tier.get("weight", 0.5))
        for host in tier.get("hosts", []) or []:
            host_map[str(host).lower()] = (tier_name, weight)
    return host_map, cfg.get("default_tier", "unknown"), float(cfg.get("default_weight", 0.4))


class NewsAgent(Agent):
    name = "news_intel"
    description = "Pre-match reporting, scored by source reliability, recency and relevance."
    requires_capabilities = ("web_search",)
    # Class attribute rather than only a module constant, so a subclass on a
    # different retrieval path (agents/rss_agent.py) inherits the calibrated
    # value instead of declaring a second one that can drift.
    min_confidence = MIN_CONFIDENCE_TO_STORE

    def __init__(self):
        self._hosts, self._default_tier, self._default_weight = _load_sources()

    def should_run(self, context: dict) -> bool:
        if not (context.get("home_name") and context.get("away_name")):
            return False
        # Already have fresh news for this fixture - don't re-spend quota.
        return self.name not in (context.get("fresh_kinds") or set())

    def classify_source(self, url: str | None) -> tuple[str, float]:
        """Reliability tier for a URL. Suffix match, so subdomains resolve to
        their parent (www.bbc.co.uk -> bbc.co.uk)."""
        if not url:
            return self._default_tier, self._default_weight
        host = (urlparse(url).hostname or "").lower().lstrip(".")
        if not host:
            return self._default_tier, self._default_weight
        if host in self._hosts:
            return self._hosts[host]
        for known, value in self._hosts.items():
            if host.endswith("." + known):
                return value
        return self._default_tier, self._default_weight

    def recency_weight(self, published: str | None, now: datetime | None = None) -> float:
        """Exponential decay by age. Unknown dates get a middling score rather
        than 0 or 1 - absent metadata is not evidence either way."""
        if not published:
            return 0.5
        parsed = self._parse_date(published)
        if parsed is None:
            return 0.5
        now = now or datetime.now(timezone.utc)
        age_days = max((now - parsed).total_seconds() / 86400.0, 0.0)
        return float(0.5 ** (age_days / RECENCY_HALF_LIFE_DAYS))

    @staticmethod
    def _parse_date(value: str) -> datetime | None:
        text = str(value).strip().replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            m = re.match(r"(\d{4})-(\d{2})-(\d{2})", text)
            if not m:
                return None
            dt = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)

    def relevance(self, text: str, teams: tuple[str, str], player_names: list[str]) -> float:
        """Does this actually concern the fixture?

        Search engines happily return a different club's injury report for a
        fixture query - one did exactly that on the first live run, returning
        FC Dallas for a Finnish tie. That case must score 0.

        One team named scores highly, not half. Team-news pieces are written
        about a single club and usually never mention the opponent; measured on
        live results, requiring both teams pushed every genuine article
        ("Eintracht Frankfurt squad news") below the storage threshold while
        adding no protection the zero-match case doesn't already give.
        """
        blob = (text or "").lower()
        if not blob:
            return 0.0
        matched = 0
        for team in teams:
            # Match the most distinctive word, so "Manchester United FC" still
            # hits "Man United" coverage without demanding an exact string.
            tokens = re.findall(r"[a-z]{4,}", team.lower())
            if any(t in blob for t in tokens):
                matched += 1
        if matched == 0:
            return 0.0
        score = 1.0 if matched == 2 else 0.7
        if any(p.split()[-1].lower() in blob for p in player_names if len(p.split()[-1]) >= 4):
            score = min(score + 0.15, 1.0)
        return score

    def score_article(self, article: dict, teams: tuple[str, str], player_names: list[str]) -> dict:
        tier, tier_weight = self.classify_source(article.get("url"))
        recency = self.recency_weight(article.get("published"))
        text = f"{article.get('title', '')} {article.get('content', '')}"
        relevance = self.relevance(text, teams, player_names)
        # Relevance is multiplicative: an impeccably-sourced article about the
        # wrong match is worth nothing, however well it scores elsewhere.
        confidence = tier_weight * (0.4 + 0.6 * recency) * relevance
        return {
            "source_tier": tier,
            "tier_weight": round(tier_weight, 3),
            "recency": round(recency, 3),
            "relevance": round(relevance, 3),
            "confidence": round(confidence, 3),
        }

    def run(self, context: dict) -> AgentResult:
        home, away = context.get("home_name"), context.get("away_name")
        if not home or not away:
            return self._skip("missing team names")
        players = context.get("player_names") or []

        articles: list[dict] = []
        for team in (home, away):
            for template in _TOPIC_QUERIES:
                query = template.format(team=team)
                articles.extend(_search_snippets(query))
            articles.extend(_news_snippets(f"{team} football"))

        if not articles:
            return AgentResult(
                agent=self.name, ok=False,
                reason="no results from any search or news provider",
            )

        seen: set[str] = set()
        findings: list[Finding] = []
        dropped = 0
        for article in articles:
            url = article.get("url")
            if url and url in seen:
                continue
            if url:
                seen.add(url)
            scores = self.score_article(article, (home, away), players)
            if scores["confidence"] < self.min_confidence:
                dropped += 1
                continue
            findings.append(Finding(
                kind=self.name,
                title=(article.get("title") or "")[:300],
                # Source tier stays in the text because it is context a reader
                # (and the analyst LLM) benefits from seeing. The numeric score
                # goes in its own column so ranking happens in SQL rather than
                # by parsing it back out of prose.
                content=f"[source: {scores['source_tier']}] {article.get('content') or ''}"[:1200],
                source_provider=article.get("provider"),
                source_url=url,
                confidence=scores["confidence"],
            ))

        if not findings:
            return AgentResult(
                agent=self.name, ok=False,
                reason=f"all {dropped} articles scored below {self.min_confidence} confidence",
            )

        best = max(findings, key=lambda f: f.content)
        return AgentResult(
            agent=self.name, ok=True,
            summary=f"{len(findings)} scored articles kept, {dropped} dropped as low-confidence",
            findings=findings,
            data={"kept": len(findings), "dropped": dropped, "top_title": best.title},
        )


agent = NewsAgent()
