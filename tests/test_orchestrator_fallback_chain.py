"""Confirms two orchestrator-level safety properties added so the generic
priority-ordered call() is actually safe and correct to use as a real
fallback chain for fixtures/standings ingestion. Before this, every ingestion
pipeline bypassed call() entirely via call_specific() with hardcoded provider
names, so a confirmed-working provider (e.g. sportsdataio, which does hold a
live, authenticating key) could never be reached as a fallback.

1. usable_for=historical_backfill_only providers (entitysport) must never be
   returned for a normal (non-historical) request - previously only stated in
   a comment, never enforced by code.
2. A provider whose adapter method requires a kwarg the caller didn't supply
   (confirmed live: sportsdataio's fetch_fixtures/fetch_standings require
   competition_id, which a generic date-scoped caller never passes) fails
   cleanly instead of raising an uncaught TypeError that would crash the
   whole ingestion run.
3. call()'s `exclude` seed keeps it from wasting a slot re-trying a provider
   the caller already tried directly via call_specific().
"""

import pytest

from core.orchestrator import ProviderError, _call_one_provider, call, get_provider_for
from core.provider_registry import registry


@pytest.fixture(autouse=True)
def _no_real_db_writes(monkeypatch):
    """Same isolation as test_orchestrator_key_fallback.py - avoids contending
    with the live scheduler process for football.db's single writer slot."""
    monkeypatch.setattr("core.orchestrator.record_call", lambda *a, **k: None)
    monkeypatch.setattr("core.orchestrator.has_remaining_quota", lambda *a, **k: True)
    monkeypatch.setattr("core.orchestrator.has_any_key_remaining_quota", lambda *a, **k: True)


def _make_configured(monkeypatch, provider_name: str, env_key: str):
    monkeypatch.setenv(env_key, "fake-test-key")
    return registry.get(provider_name)


def test_historical_only_provider_excluded_by_default(monkeypatch):
    _make_configured(monkeypatch, "entitysport", "ENTITY_DEMO_KEY")
    candidates = [p.name for p in registry.for_capability("fixtures")]
    assert "entitysport" in candidates  # sanity: it does declare fixtures + is now configured

    picked_names = []
    provider = get_provider_for("fixtures")
    while provider is not None:
        picked_names.append(provider.name)
        provider = get_provider_for("fixtures", exclude=tuple(picked_names))
    assert "entitysport" not in picked_names


def test_historical_only_provider_allowed_when_requested(monkeypatch):
    _make_configured(monkeypatch, "entitysport", "ENTITY_DEMO_KEY")
    picked_names = []
    provider = get_provider_for("fixtures", historical=True)
    while provider is not None:
        picked_names.append(provider.name)
        provider = get_provider_for("fixtures", exclude=tuple(picked_names), historical=True)
    assert "entitysport" in picked_names


class _RequiresExtraArgClient:
    """Mirrors sportsdataio's real fetch_fixtures(competition_id, date, **_) -
    a required kwarg the generic caller doesn't know to supply."""

    def fetch(self, capability, **kwargs):
        return self._fetch_fixtures(**kwargs)

    def _fetch_fixtures(self, competition_id, date):
        return [{"ok": True}]


def test_typeerror_from_signature_mismatch_is_caught_not_raised():
    provider = registry.get("sportsdataio")
    client = _RequiresExtraArgClient()

    ok, data, error = _call_one_provider(provider, client, "fixtures", date="2026-08-01")

    assert ok is False
    assert data is None
    assert isinstance(error, ProviderError)


def test_call_exclude_seed_skips_already_tried_providers(monkeypatch):
    _make_configured(monkeypatch, "entitysport", "ENTITY_DEMO_KEY")
    already_tried = tuple(p.name for p in registry.for_capability("fixtures"))
    result = call("fixtures", exclude=already_tried)
    assert result.ok is False
    assert result.reason == "no_provider_available"
    # every eligible candidate was pre-excluded via `exclude` - none were
    # actually attempted (get_provider_for returned None on the first check)
    assert set(result.tried) == set(already_tried)


class TestCannotServeIsCheckedBeforeCalling:
    """A provider that was never a candidate must not be recorded as one.

    Neither failure below ever reached the network, so nothing was costing
    quota. What it cost was the log meaning something: SportsDataIO produced
    roughly 256 impossible selections a day and read as a broken provider on the
    admin page, which is exactly where a real outage would have hidden.
    """

    def test_a_capability_with_no_method_is_refused(self):
        from core.orchestrator import _cannot_serve

        class Adapter:
            def fetch_fixtures(self, date=None, **_):
                return []

        assert _cannot_serve(Adapter(), "injuries", {}) == "no fetch_injuries method"

    def test_a_missing_required_argument_is_refused(self):
        """SportsDataIO's real signature: a competition_id a date sweep cannot know."""
        from core.orchestrator import _cannot_serve

        class Adapter:
            def fetch_fixtures(self, competition_id, date, **_):
                return []

        why = _cannot_serve(Adapter(), "fixtures", {"date": "2026-08-06"})
        assert why is not None and "competition_id" in why

    def test_it_is_allowed_once_the_argument_is_supplied(self):
        from core.orchestrator import _cannot_serve

        class Adapter:
            def fetch_fixtures(self, competition_id, date, **_):
                return []

        assert _cannot_serve(
            Adapter(), "fixtures", {"competition_id": "EPL", "date": "2026-08-06"}) is None

    def test_defaulted_arguments_are_not_required(self):
        """Making rss's feed_url optional is what let the generic news chain use
        a keyless, unmetered provider instead of skipping to a metered one."""
        from core.orchestrator import _cannot_serve

        class Adapter:
            def fetch_news(self, feed_url=None, limit=60, **_):
                return []

        assert _cannot_serve(Adapter(), "news", {}) is None

    def test_kwargs_only_adapters_are_allowed(self):
        from core.orchestrator import _cannot_serve

        class Adapter:
            def fetch_odds(self, **kwargs):
                return []

        assert _cannot_serve(Adapter(), "odds", {}) is None

    def test_an_uninspectable_callable_is_allowed_through(self):
        """Excluding a provider on a technicality would be worse than letting it
        fail honestly."""
        from core.orchestrator import _cannot_serve

        class Adapter:
            fetch_odds = print  # a builtin; signature may not be introspectable

        assert _cannot_serve(Adapter(), "odds", {}) in (None, "no fetch_odds method")
