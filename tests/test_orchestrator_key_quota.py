"""Confirms _call_one_provider skips a key whose own quota is already
exhausted WITHOUT making a real network call for it, and tries the next
configured key instead. Regression test for the gap found live: api_football
had 2 unused fallback keys, but a single shared per-provider counter already
blocked every further call once it hit 100/day, regardless of which key
would have served it - this is what makes a fallback key add real daily
capacity rather than just resilience to a transient 401/429 mid-call.
"""

from core.db import get_connection, init_db
from core.orchestrator import _call_one_provider
from core.provider_registry import Provider, RateLimit
from core.quota_tracker import record_call


def _isolated_db(monkeypatch, tmp_path):
    """has_remaining_quota() is called inside _call_one_provider without a conn
    argument, so it always calls get_connection() itself and closes what it
    opened - a fixture that hands out one shared, already-open connection
    would get closed out from under a later call in the same test. Point
    get_connection() at a fresh connection to the same file each time instead,
    exactly like production (file-backed SQLite, safe for multiple connections)."""
    db_path = tmp_path / "quota_test.db"
    init_db(db_path)
    monkeypatch.setattr("core.quota_tracker.get_connection", lambda: get_connection(db_path))
    return db_path


def _two_key_provider(monkeypatch, max_requests=1):
    monkeypatch.setenv("QUOTA_TEST_KEY", "primary-value")
    monkeypatch.setenv("QUOTA_TEST_KEY_2", "fallback-value")
    return Provider(
        name="quota_test_provider", display_name="Quota Test", env_key="QUOTA_TEST_KEY",
        fallback_env_keys=["QUOTA_TEST_KEY_2"], base_url=None, auth={},
        limits=[RateLimit(window="day", max_requests=max_requests)],
    )


class _CountingClient:
    def __init__(self):
        self.calls = 0

    def fetch(self, capability, **kwargs):
        self.calls += 1
        return "ok"


def test_skips_quota_exhausted_key_without_network_call(monkeypatch, tmp_path):
    db_path = _isolated_db(monkeypatch, tmp_path)
    monkeypatch.setattr("core.orchestrator.record_call", lambda *a, **k: None)
    provider = _two_key_provider(monkeypatch, max_requests=1)
    record_call(provider.name, status="ok", key_index=0, conn=get_connection(db_path))  # key #0 now at its cap

    client = _CountingClient()
    ok, data, error = _call_one_provider(provider, client, "fixtures")

    assert ok is True
    assert data == "ok"
    assert client.calls == 1  # only key #1's attempt actually hit the network
    assert provider.active_key_index == 1


def test_returns_failure_without_any_network_call_when_all_keys_exhausted(monkeypatch, tmp_path):
    db_path = _isolated_db(monkeypatch, tmp_path)
    monkeypatch.setattr("core.orchestrator.record_call", lambda *a, **k: None)
    provider = _two_key_provider(monkeypatch, max_requests=1)
    record_call(provider.name, status="ok", key_index=0, conn=get_connection(db_path))
    record_call(provider.name, status="ok", key_index=1, conn=get_connection(db_path))

    client = _CountingClient()
    ok, data, error = _call_one_provider(provider, client, "fixtures")

    assert ok is False
    assert data is None
    assert client.calls == 0  # neither key was actually attempted over the network


def test_single_key_provider_unaffected(monkeypatch, tmp_path):
    """A provider with no fallback keys behaves exactly as before: once its
    one key hits quota, the call fails without ever reaching the network."""
    db_path = _isolated_db(monkeypatch, tmp_path)
    monkeypatch.setattr("core.orchestrator.record_call", lambda *a, **k: None)
    monkeypatch.setenv("SINGLE_QUOTA_TEST_KEY", "only-value")
    provider = Provider(
        name="single_quota_test_provider", display_name="Single Quota Test",
        env_key="SINGLE_QUOTA_TEST_KEY", base_url=None, auth={},
        limits=[RateLimit(window="day", max_requests=1)],
    )
    record_call(provider.name, status="ok", key_index=0, conn=get_connection(db_path))

    client = _CountingClient()
    ok, data, error = _call_one_provider(provider, client, "fixtures")

    assert ok is False
    assert client.calls == 0
