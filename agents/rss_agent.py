"""Team news from RSS - the same judgement as NewsAgent, on free retrieval.

Every other news path spends a metered key, and news is what exhausts them
first: on a busy day the search and news providers hit their caps before the
fixture list is covered, so the fixtures scored last get no team news at all.
RSS costs nothing, so this agent runs for every fixture regardless of how much
quota is left.

It SUBCLASSES NewsAgent rather than reimplementing it. Source tiering, recency
decay and relevance were calibrated against live results - the 0.18 threshold
came from watching a 0.30 guess discard 100% of real articles - and having two
scoring schemes drift apart would be worse than the duplication it saves.
Only retrieval changes.

The other difference is shape. A search is per-fixture, so NewsAgent queries
once per team. A feed is a firehose covering every fixture at once, so it is
fetched ONCE per cycle and cached; the per-fixture work is filtering, which is
free. Without that cache, forty fixtures in one sweep would mean forty
identical downloads of the BBC feed.
"""

import logging
import time
from pathlib import Path

import yaml

from agents.base import AgentResult, Finding
from agents.news_agent import NewsAgent
from core.orchestrator import call_specific

logger = logging.getLogger(__name__)

FEEDS_PATH = Path(__file__).resolve().parent.parent / "config" / "rss_feeds.yaml"

# One refresh per coordinator sweep. Feeds update every few minutes at best, and
# a sweep covers up to 40 fixtures, so anything shorter re-downloads the same
# bytes for no new information.
FEED_CACHE_SECONDS = 15 * 60

_cache: dict[str, object] = {"fetched_at": 0.0, "items": []}


def _config() -> dict:
    with open(FEEDS_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def fetch_all_feeds(force: bool = False) -> list[dict]:
    """Every item from every configured feed, deduplicated by url."""
    now = time.time()
    if not force and _cache["items"] and now - float(_cache["fetched_at"]) < FEED_CACHE_SECONDS:
        return list(_cache["items"])

    cfg = _config()
    limit = int(cfg.get("MAX_ITEMS_PER_FEED", 60))
    items: list[dict] = []
    seen: set[str] = set()
    for feed in cfg.get("feeds") or []:
        result = call_specific("rss", "news", feed_url=feed["url"], limit=limit)
        if not result.ok or not result.data:
            # A dead feed must be visible. Silently returning nothing is
            # indistinguishable from a quiet news day, and that is precisely how
            # a broken source survives unnoticed for weeks.
            # CallResult carries `reason`, not `error`. Attribute access here
            # raised AttributeError on the very first dead feed, which aborted
            # fetch_all_feeds and took the whole agent down with it - so the
            # diagnostic written to make a broken feed visible was itself what
            # made rss_news fail every single run since it was added. Nothing
            # caught it because the failure looked like an agent error, not a
            # feed error.
            logger.warning("rss: %s returned nothing (%s)", feed["name"], result.reason)
            continue
        for item in result.data:
            url = item.get("url")
            if not url or url in seen:
                continue
            seen.add(url)
            items.append({**item, "provider": f"rss:{feed['name']}", "content": item.get("snippet", "")})
    _cache["fetched_at"] = now
    _cache["items"] = items
    logger.info("rss: %d items across %d feeds", len(items), len(cfg.get("feeds") or []))
    return list(items)


class RssAgent(NewsAgent):
    name = "rss_news"
    description = "Team news from keyless RSS feeds, scored like any other source."
    # Deliberately empty: the coordinator blocks an agent when every provider for
    # its capabilities is over budget, and RSS has no quota to be over. This
    # agent's whole purpose is to keep working once the metered ones are spent.
    requires_capabilities = ()

    def run(self, context: dict) -> AgentResult:
        home, away = context.get("home_name"), context.get("away_name")
        if not home or not away:
            return self._skip("missing team names")

        articles = fetch_all_feeds()
        if not articles:
            return AgentResult(agent=self.name, ok=False, reason="no items from any configured feed")

        players = context.get("player_names") or []
        findings: list[Finding] = []
        dropped = 0
        for article in articles:
            scores = self.score_article(article, (home, away), players)
            if scores["confidence"] < self.min_confidence:
                dropped += 1
                continue
            findings.append(Finding(
                kind=self.name,
                title=(article.get("title") or "")[:300],
                content=f"[source: {scores['source_tier']}] {article.get('content') or ''}"[:1200],
                source_provider=article.get("provider"),
                source_url=article.get("url"),
                confidence=scores["confidence"],
            ))

        if not findings:
            # Expected for most fixtures: a national feed covers a fraction of
            # the fixture list, so "nothing about this match today" is the
            # normal case and not a failure worth alarming about.
            return AgentResult(
                agent=self.name, ok=False,
                reason=f"none of {dropped} feed items concern this fixture",
            )

        findings.sort(key=lambda f: f.confidence or 0.0, reverse=True)
        return AgentResult(
            agent=self.name, ok=True,
            summary=f"{len(findings)} relevant items from {len(articles)} scanned",
            findings=findings,
            data={"kept": len(findings), "scanned": len(articles), "top_title": findings[0].title},
        )


agent = RssAgent()
