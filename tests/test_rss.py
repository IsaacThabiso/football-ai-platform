"""RSS parsing and the agent's use of it.

The parser has to cope with two feed dialects and with bodies that arrive
mis-decoded, both of which were hit on the live feeds this config points at.
"""

import pytest

from agents.rss_agent import RssAgent
from ingestion.providers.rss import parse_feed

RSS_2 = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
  <title>BBC Sport - Football</title>
  <item>
    <title>Chelsea confirm Welbeck signing</title>
    <link>https://www.bbc.co.uk/sport/football/1</link>
    <description>Chelsea have signed Danny Welbeck from Brighton.</description>
    <pubDate>Sat, 01 Aug 2026 16:22:18 GMT</pubDate>
  </item>
  <item>
    <title>No link here</title>
    <description>should be skipped</description>
  </item>
</channel></rss>"""

ATOM = """<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <title>Arsenal injury latest</title>
    <link href="https://example.com/a"/>
    <summary>Arsenal report two doubts.</summary>
    <updated>2026-08-01T10:00:00Z</updated>
  </entry>
</feed>"""


class TestParseFeed:
    def test_rss_two_point_zero(self):
        items = parse_feed(RSS_2)
        assert len(items) == 1                       # the link-less item is dropped
        assert items[0]["title"] == "Chelsea confirm Welbeck signing"
        assert items[0]["url"] == "https://www.bbc.co.uk/sport/football/1"
        assert items[0]["published"].startswith("2026-08-01T16:22:18")

    def test_atom(self):
        items = parse_feed(ATOM)
        assert len(items) == 1
        # Atom carries the url in an attribute rather than as element text.
        assert items[0]["url"] == "https://example.com/a"
        assert items[0]["published"].startswith("2026-08-01T10:00:00")

    def test_repairs_mojibake(self):
        # The Bundesliga feed served "Kovač" as "KovaÄ" - same ISO-8859-1
        # fallback that mangled the football-data.co.uk CSVs.
        clean = "Niko Kovač talks up Mathis Albert"
        xml = RSS_2.replace("Chelsea confirm Welbeck signing", clean)
        mangled = xml.encode("utf-8").decode("latin-1")
        assert parse_feed(mangled)[0]["title"] == clean

    def test_malformed_feed_returns_empty_not_raise(self):
        # One live feed returns HTTP 200 with a mismatched tag. A scheduled job
        # must not die because one source is broken.
        assert parse_feed("<rss><channel><item><title>x</chanel></rss>") == []

    def test_limit_is_respected(self):
        many = "".join(
            f"<item><title>t{i}</title><link>https://e.com/{i}</link></item>" for i in range(20))
        assert len(parse_feed(f"<rss><channel>{many}</channel></rss>", limit=5)) == 5

    @pytest.mark.parametrize("body", ["", "not xml at all"])
    def test_junk_is_survivable(self, body):
        assert parse_feed(body) == []


class TestRssAgentScoring:
    """The agent inherits NewsAgent's scoring; these pin the inheritance."""

    def setup_method(self):
        self.agent = RssAgent()

    def test_uses_the_calibrated_threshold(self):
        # 0.18 was calibrated against live scores after 0.30 discarded 100% of
        # real articles. A subclass silently choosing its own would undo that.
        from agents.news_agent import MIN_CONFIDENCE_TO_STORE
        assert self.agent.min_confidence == MIN_CONFIDENCE_TO_STORE

    def test_never_budget_blocked(self):
        # The whole point of RSS is to keep working when metered providers are
        # spent, so it must declare no quota-bearing capability.
        assert self.agent.requires_capabilities == ()

    def test_irrelevant_article_scores_zero(self):
        scores = self.agent.score_article(
            {"title": "FC Dallas injury report", "content": "", "url": "https://bbc.co.uk/x",
             "published": "2026-08-01T00:00:00+00:00"},
            ("Arsenal", "Chelsea"), [])
        assert scores["relevance"] == 0.0
        assert scores["confidence"] == 0.0

    def test_relevant_article_clears_the_threshold(self):
        scores = self.agent.score_article(
            {"title": "Arsenal injury news ahead of Chelsea clash",
             "content": "Arsenal report two doubts before facing Chelsea.",
             "url": "https://www.bbc.co.uk/sport/football/1",
             "published": "2026-08-01T00:00:00+00:00"},
            ("Arsenal", "Chelsea"), [])
        assert scores["relevance"] == 1.0
        assert scores["confidence"] >= self.agent.min_confidence
