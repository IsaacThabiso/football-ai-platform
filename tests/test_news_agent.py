"""Covers the News agent's scoring, which exists so that a club's own injury
announcement is not weighed the same as a tipster site recycling a rumour.

The thresholds here were calibrated against live results, not chosen: an
initial 0.30 storage cut discarded 100% of articles across two real fixtures,
because the source list was English-only and relevance demanded both clubs be
named in a snippet that is usually about one.
"""

import pytest

from agents.news_agent import MIN_CONFIDENCE_TO_STORE, NewsAgent

agent = NewsAgent()
TEAMS = ("Liverpool FC", "Leeds United")


def test_official_club_domain_outranks_everything():
    tier, weight = agent.classify_source("https://www.arsenal.com/news/injury-update")
    assert tier == "official"
    assert weight == 1.0


def test_tier_ordering_is_official_established_regional_aggregator_preview():
    weights = [
        agent.classify_source(u)[1] for u in (
            "https://www.liverpoolfc.com/news",
            "https://www.bbc.co.uk/sport",
            "https://www.liverpoolecho.co.uk/sport",
            "https://www.goal.com/en/news",
            "https://forebet.com/en/predictions",
        )
    ]
    assert weights == sorted(weights, reverse=True), weights


def test_subdomains_resolve_to_their_parent_host():
    assert agent.classify_source("https://sport.bbc.co.uk/x")[0] == "established"


def test_unknown_host_is_weak_not_disqualified():
    """An unrecognised host is often a perfectly good local outlet."""
    tier, weight = agent.classify_source("https://some-local-paper.example/a")
    assert tier == "unknown"
    assert 0 < weight < 0.85


def test_non_anglophone_outlets_are_recognised():
    """The list was English-only at first, so live German-league queries scored
    the national broadcaster's sports desk as 'unknown'."""
    assert agent.classify_source("https://www.sportschau.de/regional/hr/x")[0] == "established"
    assert agent.classify_source("https://www.op-online.de/sport/x")[0] == "regional"


def test_missing_url_falls_back_to_default_tier():
    assert agent.classify_source(None)[0] == "unknown"


def test_recency_halves_every_two_days():
    from datetime import datetime, timedelta, timezone
    now = datetime(2026, 7, 30, tzinfo=timezone.utc)
    fresh = agent.recency_weight(now.isoformat(), now)
    two_days = agent.recency_weight((now - timedelta(days=2)).isoformat(), now)
    assert fresh == pytest.approx(1.0)
    assert two_days == pytest.approx(0.5, abs=0.01)


def test_unknown_publish_date_is_neutral_not_penalised():
    """Search providers rarely date their results; absent metadata is not
    evidence the article is stale."""
    assert agent.recency_weight(None) == 0.5


def test_unparseable_date_is_neutral():
    assert agent.recency_weight("last Tuesday-ish") == 0.5


def test_offtopic_article_scores_zero_relevance():
    """The live failure: a query for a Finnish tie returned an FC Dallas
    injury report."""
    assert agent.relevance("FC Dallas injury report vs San Diego FC", TEAMS, []) == 0.0


def test_one_team_named_still_scores_highly():
    """Team-news pieces are written about a single club and usually never
    mention the opponent."""
    assert agent.relevance("Liverpool injury latest ahead of the weekend", TEAMS, []) >= 0.7


def test_both_teams_named_scores_higher_than_one():
    one = agent.relevance("Liverpool injury latest", TEAMS, [])
    both = agent.relevance("Liverpool host Leeds United on Saturday", TEAMS, [])
    assert both > one


def test_named_player_adds_relevance():
    base = agent.relevance("Liverpool team news", TEAMS, [])
    with_player = agent.relevance("Liverpool team news: Salah trained", TEAMS, ["Mohamed Salah"])
    assert with_player > base


def test_relevance_is_multiplicative_so_offtopic_scores_zero_overall():
    """An impeccably-sourced article about the wrong match is worth nothing."""
    article = {"url": "https://www.bbc.co.uk/sport/x", "title": "FC Dallas injury report",
               "content": "San Diego FC travel to Texas", "published": None}
    assert agent.score_article(article, TEAMS, [])["confidence"] == 0.0


def test_official_source_beats_preview_site_on_identical_text():
    text = {"title": "Liverpool team news", "content": "Liverpool injury update", "published": None}
    official = agent.score_article({**text, "url": "https://www.liverpoolfc.com/news"}, TEAMS, [])
    preview = agent.score_article({**text, "url": "https://forebet.com/x"}, TEAMS, [])
    assert official["confidence"] > preview["confidence"]


def test_a_real_regional_article_clears_the_storage_threshold():
    """Regression on the calibration: at 0.30 this scored below the cut and was
    dropped, which discarded every article for smaller clubs."""
    article = {"url": "https://www.op-online.de/sport/eintracht-frankfurt/x",
               "title": "Eintracht Frankfurt squad news",
               "content": "Eintracht Frankfurt injury update ahead of the match", "published": None}
    assert agent.score_article(article, ("SV Waldhof Mannheim", "Eintracht Frankfurt"), [])["confidence"] \
        >= MIN_CONFIDENCE_TO_STORE


def test_agent_skips_when_fresh_news_already_held():
    """Re-fetching news we already have is pure quota waste."""
    ctx = {"home_name": "A", "away_name": "B", "fresh_kinds": {"news_intel"}}
    assert agent.should_run(ctx) is False
    ctx["fresh_kinds"] = set()
    assert agent.should_run(ctx) is True
