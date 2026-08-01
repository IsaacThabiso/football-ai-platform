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
from xml.etree import ElementTree

from ingestion.providers.base import BaseProviderAdapter, repair_mojibake

logger = logging.getLogger(__name__)

_ATOM = "{http://www.w3.org/2005/Atom}"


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

    def fetch_news(self, feed_url: str, limit: int = 60, **_) -> list[dict]:
        # base_url is empty for this provider, so the full URL is the path -
        # each feed lives on a different host and there is no single API root.
        text = self._request("GET", feed_url, timeout=20)
        if not isinstance(text, str):
            return []
        return parse_feed(text, limit=limit)
