"""Confirms fixtures_ingestion._try_fixtures_fallback and
standings_ingestion._try_standings_fallback correctly consult the generic,
priority-ordered call() when a primary source fails, and behave safely
whether or not a normalizer has been registered for whichever provider
answers - since none of the currently-dormant fallback-tier providers
(sportmonks/sportsapi360/sportsdataio/sportscore_io) have a live-confirmed
response shape yet, "no normalizer registered" must be the safe default, not
a crash or a silent wrong-shape insert.
"""

from unittest.mock import patch

import ingestion.fixtures_ingestion as fixtures_ingestion
import ingestion.standings_ingestion as standings_ingestion
from core.orchestrator import CallResult
from tests.conftest import make_league


def test_fixtures_fallback_skips_cleanly_when_no_normalizer(db_conn):
    results = {}
    with patch.object(fixtures_ingestion, "call", return_value=CallResult(ok=True, data=[{"x": 1}], provider="sportsdataio")):
        fixtures_ingestion._try_fixtures_fallback(db_conn, results, "2026-08-01")
    assert results == {}  # nothing inserted - sportsdataio has no registered normalizer


def test_fixtures_fallback_noop_when_call_fails(db_conn):
    results = {}
    with patch.object(fixtures_ingestion, "call", return_value=CallResult(ok=False, reason="no_provider_available")):
        fixtures_ingestion._try_fixtures_fallback(db_conn, results, "2026-08-01")
    assert results == {}


def test_fixtures_fallback_dispatches_when_normalizer_registered(db_conn):
    results = {}
    fake_items = [{
        "provider_match_id": 1, "match_date": "2026-08-01T15:00:00+00:00", "status": "notstarted",
        "league_name": "Test League", "league_country": "Testland", "league_provider_id": 1,
        "home_name": "Home FC", "home_provider_id": 1, "away_name": "Away FC", "away_provider_id": 2,
        "home_score": None, "away_score": None,
    }]
    fake_normalizer = lambda raw: fake_items
    with patch.dict(fixtures_ingestion._FIXTURES_FALLBACK_NORMALIZERS, {"sportsdataio": fake_normalizer}), \
         patch.object(fixtures_ingestion, "call", return_value=CallResult(ok=True, data="raw", provider="sportsdataio")):
        fixtures_ingestion._try_fixtures_fallback(db_conn, results, "2026-08-01")
    assert results == {"sportsdataio": 1}
    row = db_conn.execute("SELECT COUNT(*) AS c FROM matches").fetchone()
    assert row["c"] == 1


def test_standings_fallback_skips_cleanly_when_no_normalizer(db_conn):
    league_id = make_league(db_conn)
    with patch.object(standings_ingestion, "call", return_value=CallResult(ok=True, data=[{"x": 1}], provider="sportsdataio")):
        count = standings_ingestion._try_standings_fallback(db_conn, league_id, "2026", "2026-07-29")
    assert count == 0
    row = db_conn.execute("SELECT COUNT(*) AS c FROM standings").fetchone()
    assert row["c"] == 0


def test_standings_fallback_dispatches_when_normalizer_registered(db_conn):
    league_id = make_league(db_conn)
    fake_rows = [{
        "provider_team_id": 1, "team_name": "Home FC", "rank": 1, "played": 5, "won": 4, "drawn": 1,
        "lost": 0, "goals_for": 10, "goals_against": 2, "goal_difference": 8, "points": 13, "form": "WWWDW",
    }]
    fake_normalizer = lambda raw: fake_rows
    with patch.dict(standings_ingestion._STANDINGS_FALLBACK_NORMALIZERS, {"sportsdataio": fake_normalizer}), \
         patch.object(standings_ingestion, "call", return_value=CallResult(ok=True, data="raw", provider="sportsdataio")):
        count = standings_ingestion._try_standings_fallback(db_conn, league_id, "2026", "2026-07-29")
    assert count == 1
    row = db_conn.execute("SELECT COUNT(*) AS c FROM standings WHERE source_provider='sportsdataio'").fetchone()
    assert row["c"] == 1
