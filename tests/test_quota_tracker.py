from core.provider_registry import Provider, RateLimit
from core.quota_tracker import has_any_key_remaining_quota, has_remaining_quota, record_call


def _fake_provider(name="fake", window="minute", max_requests=3):
    return Provider(
        name=name, display_name=name, env_key=None, base_url=None, auth={},
        limits=[RateLimit(window=window, max_requests=max_requests)],
    )


def _fake_multi_key_provider(monkeypatch, name="multi", max_requests=1):
    """Two real configured keys, so all_api_keys has length 2 - confirms
    per-key isolation rather than the two keys collapsing back to one bucket."""
    monkeypatch.setenv(f"{name.upper()}_KEY", "primary-value")
    monkeypatch.setenv(f"{name.upper()}_KEY_2", "fallback-value")
    return Provider(
        name=name, display_name=name, env_key=f"{name.upper()}_KEY",
        fallback_env_keys=[f"{name.upper()}_KEY_2"], base_url=None, auth={},
        limits=[RateLimit(window="day", max_requests=max_requests)],
    )


def test_quota_available_when_no_calls_logged(db_conn, monkeypatch):
    import core.quota_tracker as qt
    monkeypatch.setattr(qt, "get_connection", lambda: db_conn)
    provider = _fake_provider()
    assert has_remaining_quota(provider, conn=db_conn) is True


def test_quota_exhausted_after_max_calls(db_conn):
    provider = _fake_provider(max_requests=3)
    for _ in range(3):
        record_call(provider.name, capability="fixtures", status="ok", conn=db_conn)
    assert has_remaining_quota(provider, conn=db_conn) is False


def test_quota_recovers_outside_window(db_conn):
    provider = _fake_provider(window="minute", max_requests=1)
    db_conn.execute(
        "INSERT INTO api_usage_log (provider_name, called_at, status) VALUES (?, datetime('now', '-5 minutes'), 'ok')",
        (provider.name,),
    )
    assert has_remaining_quota(provider, conn=db_conn) is True


def test_provider_with_no_limits_always_has_quota(db_conn):
    provider = Provider(name="unlimited", display_name="Unlimited", env_key=None, base_url=None, auth={}, limits=[])
    for _ in range(100):
        record_call(provider.name, status="ok", conn=db_conn)
    assert has_remaining_quota(provider, conn=db_conn) is True


def test_key_index_isolates_quota_tracking(db_conn, monkeypatch):
    """Regression test for the gap found live: api_football had 2 unused
    fallback keys, but every call - regardless of which key served it - was
    counted into one shared bucket, so the fallback keys added zero real
    daily capacity once that shared counter hit the limit."""
    provider = _fake_multi_key_provider(monkeypatch, name="isoprov", max_requests=1)
    record_call(provider.name, status="ok", key_index=0, conn=db_conn)
    assert has_remaining_quota(provider, key_index=0, conn=db_conn) is False
    assert has_remaining_quota(provider, key_index=1, conn=db_conn) is True  # untouched


def test_has_any_key_remaining_quota_true_when_one_key_has_room(db_conn, monkeypatch):
    provider = _fake_multi_key_provider(monkeypatch, name="anykeyprov", max_requests=1)
    record_call(provider.name, status="ok", key_index=0, conn=db_conn)  # key #0 exhausted
    assert has_any_key_remaining_quota(provider, conn=db_conn) is True  # key #1 still fresh


def test_has_any_key_remaining_quota_false_when_every_key_exhausted(db_conn, monkeypatch):
    provider = _fake_multi_key_provider(monkeypatch, name="allexhprov", max_requests=1)
    record_call(provider.name, status="ok", key_index=0, conn=db_conn)
    record_call(provider.name, status="ok", key_index=1, conn=db_conn)
    assert has_any_key_remaining_quota(provider, conn=db_conn) is False


def test_has_any_key_remaining_quota_true_with_no_limits(db_conn):
    provider = Provider(name="unlimited2", display_name="Unlimited2", env_key=None, base_url=None, auth={}, limits=[])
    assert has_any_key_remaining_quota(provider, conn=db_conn) is True
