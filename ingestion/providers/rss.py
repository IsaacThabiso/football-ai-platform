"""RSS/Atom feeds - keyless, unmetered football news.

Every other news path here spends a metered key, and news retrieval is what
exhausts them first. This one costs nothing, so it raises the floor on team-news
coverage for every fixture rather than only the ones worth spending quota on.

Parsed with stdlib xml.etree rather than feedparser. The format needed here is
title/link/date/summary out of RSS 2.0 and Atom, which is a dozen lines - and
this project runs without pandas, so adding a dependency for that would be out
of character with the rest of it.

`fetch_news` returns the same snippet shape as the search/news adapters
(title/url/snippet/published), so agents.news_agent's scoring works on these
items unchanged.
"""

import logging
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from xml.etree import ElementTree

import yaml

from ingestion.providers.base import BaseProviderAdapter, repair_mojibake

logger = logging.getLogger(__name__)

_ATOM = "{http://www.w3.org/2005/Atom}"

# The feed list lives in config/, not in the agent, so the adapter can read it
# without importing from agents/ - a provider depending on an agent would invert
# the layering described in CLAUDE.md.
_FEEDS_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "rss_feeds.yaml"


def _configured_feed_urls() -> list[str]:
    try:
        with open(_FEEDS_PATH, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
    except (OSError, yaml.YAMLError) as e:
        logger.warning("rss: could not read %s: %s", _FEEDS_PATH, e)
        return []
    return [f["url"] for f in (cfg.get("feeds") or []) if f.get("url")]


def _text(element, *names) -> str:
    """First non-empty child among `names`, checked bare and Atom-namespaced."""
    for name in names:
        for tag in (name, f"{_ATOM}{name}"):
            found = element.find(tag)
            if found is not None:
                if (found.text or "").strip():
                    return found.text.strip()
                # Atom links carry the url in an attribute, not as text.
                href = found.get("href")
                if href:
                    return href.strip()
    return ""


def _parse_date(raw: str) -> str | None:
    """RFC 822 (RSS) or ISO 8601 (Atom) -> ISO 8601 UTC."""
    raw = (raw or "").strip()
    if not raw:
        return None
    try:
        parsed = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        try:
            parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return None
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat()


def parse_feed(xml_text: str, limit: int = 60) -> list[dict]:
    xml_text = repair_mojibake(xml_text)
    try:
        root = ElementTree.fromstring(xml_text)
    except ElementTree.ParseError as exc:
        logger.warning("rss: unparseable feed (%s)", exc)
        return []

    items = root.findall(".//item") or root.findall(f".//{_ATOM}entry")
    out = []
    for item in items[:limit]:
        title = _text(item, "title")
        link = _text(item, "link", "id", "guid")
        if not title or not link:
            continue
        out.append({
            "title": title,
            "url": link,
            "snippet": _text(item, "description", "summary", "content")[:1000],
            "published": _parse_date(_text(item, "pubDate", "published", "updated")),
        })
    return out


class RssAdapter(BaseProviderAdapter):
    provider_name = "rss"

    def fetch_news(self, feed_url: str | None = None, limit: int = 60, **_) -> list[dict]:
        """One feed when given a url, otherwise every configured feed.

        `feed_url` used to be required, which made this adapter unusable through
        the generic capability chain: core/orchestrator.py's `call("news")` has
        no feed to name, so it selected this provider and then failed on the
        signature. Measured at 80 such selections a day against 25 successful
        ones - and every one of those failures skipped a keyless, unmetered news
        source in favour of a metered one, which is precisely backwards for the
        capability that exhausts quota first.

        No quota is spent on a signature mismatch, so this was not costing
        money; it was costing news, and making a working provider read as broken
        on the admin page.
        """
        if feed_url:
            # base_url is empty for this provider, so the full URL is the path -
            # each feed lives on a different host and there is no single API root.
            text = self._request("GET", feed_url, timeout=20)
            if not isinstance(text, str):
                return []
            return parse_feed(text, limit=limit)

        items: list[dict] = []
        seen: set[str] = set()
        for url in _configured_feed_urls():
            try:
                text = self._request("GET", url, timeout=20)
            except Exception as e:  # noqa: BLE001 - one dead feed must not end the sweep
                logger.warning("rss: feed %s failed: %s", url, e)
                continue
            if not isinstance(text, str):
                continue
            for item in parse_feed(text, limit=limit):
                # Aggregators republish each other, so the same story arrives on
                # several feeds; the news agent scores by host and would
                # otherwise count one story repeatedly.
                if item.get("url") and item["url"] not in seen:
                    seen.add(item["url"])
                    items.append(item)
        return items
