"""Regression tests for the Bzzoiro field-mapping bug: the adapter/normalizer
were written blind (key never live) and guessed several fields wrong. These
lock in the shapes confirmed against a real live Bzzoiro response so the bug
can't silently come back.
"""

from unittest.mock import patch

from ingestion.fixtures_ingestion import _normalize_bzzoiro
from ingestion.providers.bzzoiro import BzzoiroAdapter

REAL_EVENT = {
    "id": 5153,
    "league_id": 18,
    "home_team": "Portland Timbers",
    "home_team_id": 294,
    "away_team": "FC Dallas",
    "away_team_id": 286,
    "event_date": "2026-07-23T02:30:00+00:00",
    "status": "finished",
    "home_score": 2,
    "away_score": 2,
    "home_score_ht": 0,
    "away_score_ht": 1,
}

LEAGUE_CATALOG = {18: {"name": "MLS", "country": "USA"}}

REAL_STATS_RESPONSE = {
    "event_id": 5153,
    "stats": {
        "home": {"corner_kicks": 5, "ball_possession": 62},
        "away": {"corner_kicks": 3, "ball_possession": 38},
        "first_half": {},
        "second_half": {},
    },
}


def test_normalize_bzzoiro_uses_real_field_names():
    out = _normalize_bzzoiro([REAL_EVENT], league_catalog=LEAGUE_CATALOG)
    assert len(out) == 1
    item = out[0]
    assert item["provider_match_id"] == 5153
    assert item["match_date"] == "2026-07-23T02:30:00+00:00"
    assert item["status"] == "finished"
    assert item["league_name"] == "MLS"
    assert item["league_country"] == "USA"
    assert item["league_provider_id"] == 18
    assert item["home_name"] == "Portland Timbers"
    assert item["home_provider_id"] == 294
    assert item["away_name"] == "FC Dallas"
    assert item["home_score"] == 2
    assert item["away_score"] == 2
    assert item["home_score_ht"] == 0
    assert item["away_score_ht"] == 1


def test_normalize_bzzoiro_skips_unknown_league_instead_of_defaulting():
    """The old guessed normalizer defaulted an unresolved league to "Unknown",
    which would merge every distinct Bzzoiro league into one fake bucket and
    permanently pin that bad mapping. Confirm it's skipped instead."""
    out = _normalize_bzzoiro([REAL_EVENT], league_catalog={})  # empty catalog
    assert out == []


def test_normalize_bzzoiro_skips_events_missing_required_fields():
    incomplete = {**REAL_EVENT, "home_team": None}
    out = _normalize_bzzoiro([incomplete], league_catalog=LEAGUE_CATALOG)
    assert out == []


def test_fetch_corners_parses_real_stats_shape():
    with patch.object(BzzoiroAdapter, "_request", return_value=REAL_STATS_RESPONSE):
        adapter = BzzoiroAdapter()
        result = adapter.fetch_corners(event_id="5153")
    assert result == {"home_corners": 5, "away_corners": 3}


def test_fetch_corners_returns_none_when_stats_missing_corner_kicks():
    incomplete_stats = {"stats": {"home": {"ball_possession": 60}, "away": {"ball_possession": 40}}}
    with patch.object(BzzoiroAdapter, "_request", return_value=incomplete_stats):
        adapter = BzzoiroAdapter()
        result = adapter.fetch_corners(event_id="999")
    assert result is None


def test_fetch_corners_returns_none_on_empty_response():
    with patch.object(BzzoiroAdapter, "_request", return_value=None):
        adapter = BzzoiroAdapter()
        result = adapter.fetch_corners(event_id="999")
    assert result is None
