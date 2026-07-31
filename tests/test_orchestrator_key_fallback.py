"""Confirms the orchestrator rotates a provider's own fallback keys on an
auth/rate-limit-shaped failure (401/403/429) before ever trying a different
provider - and that it never logs a raw key value while doing so.
"""

import pytest

from core.orchestrator import ProviderError, RateLimitError, _call_one_provider
from core.provider_registry import registry


@pytest.fixture(autouse=True)
def _no_real_db_writes(monkeypatch):
    """_call_one_provider logs every attempt via quota_tracker.record_call,
    which writes to the real football.db by default (no DB is threaded through
    this call path). These tests exercise orchestration logic, not logging
    persistence, and the real DB may have a live scheduler process writing to
    it concurrently - contending for SQLite's single writer slot and failing
    with "database is locked" (confirmed reproducible, not just a timing fluke).
    """
    monkeypatch.setattr("core.orchestrator.record_call", lambda *a, **k: None)


class _FakeClient:
    """Fails a configured number of times with a given status, then succeeds."""

    def __init__(self, fail_times: int, fail_status: int, data="ok"):
        self.fail_times = fail_times
        self.fail_status = fail_status
        self.data = data
        self.calls = 0
        self.key_index_per_call: list[int] = []

    def fetch(self, capability, **kwargs):
        provider = registry.get("bzzoiro")
        self.key_index_per_call.append(provider.active_key_index)
        self.calls += 1
        if self.calls <= self.fail_times:
            if self.fail_status == 429:
                raise RateLimitError("rate limited")
            raise ProviderError("auth failed", http_status=self.fail_status)
        return self.data


def _bzzoiro_with_keys(monkeypatch, *values):
    """Configure bzzoiro with exactly `values` as its keys.

    The slot list is read from the registry rather than hardcoded - it was
    hardcoded to three names, so adding a fourth key to providers.yaml left the
    real .env value in slot 4 and silently broke every count-based assertion
    here (and printed a live key into the failure output).
    """
    provider = registry.get("bzzoiro")
    env_names = [provider.env_key] + list(provider.fallback_env_keys)
    for name, value in zip(env_names, values):
        monkeypatch.setenv(name, value)
    for name in env_names[len(values):]:
        monkeypatch.delenv(name, raising=False)
    return provider


def test_rotates_to_fallback_key_on_401_then_succeeds(monkeypatch):
    provider = _bzzoiro_with_keys(monkeypatch, "key-one", "key-two")
    client = _FakeClient(fail_times=1, fail_status=401)

    ok, data, error = _call_one_provider(provider, client, "fixtures")

    assert ok is True
    assert data == "ok"
    assert error is None
    assert client.calls == 2
    assert client.key_index_per_call == [0, 1]  # tried primary, then rotated to fallback


def test_rotates_to_fallback_key_on_rate_limit(monkeypatch):
    provider = _bzzoiro_with_keys(monkeypatch, "key-one", "key-two")
    client = _FakeClient(fail_times=1, fail_status=429)

    ok, data, error = _call_one_provider(provider, client, "fixtures")

    assert ok is True
    assert client.calls == 2


def test_gives_up_after_exhausting_all_keys(monkeypatch):
    provider = _bzzoiro_with_keys(monkeypatch, "key-one", "key-two")
    client = _FakeClient(fail_times=99, fail_status=401)

    ok, data, error = _call_one_provider(provider, client, "fixtures")

    assert ok is False
    assert data is None
    assert isinstance(error, ProviderError)
    assert client.calls == 2  # exactly one attempt per configured key, no more


def test_does_not_rotate_keys_on_a_non_auth_error(monkeypatch):
    """A generic 500 isn't a key problem - retrying with a different key of the
    same provider wouldn't help, so it should fail fast rather than burn keys."""
    provider = _bzzoiro_with_keys(monkeypatch, "key-one", "key-two")
    client = _FakeClient(fail_times=99, fail_status=500)

    ok, data, error = _call_one_provider(provider, client, "fixtures")

    assert ok is False
    assert client.calls == 1  # no rotation attempted for a non-key-shaped error


def test_never_logs_a_raw_key_value(monkeypatch, caplog):
    provider = _bzzoiro_with_keys(monkeypatch, "super-secret-primary", "super-secret-fallback")
    client = _FakeClient(fail_times=1, fail_status=401)

    with caplog.at_level("INFO"):
        _call_one_provider(provider, client, "fixtures")

    assert "super-secret-primary" not in caplog.text
    assert "super-secret-fallback" not in caplog.text
