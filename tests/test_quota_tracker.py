from core.provider_registry import Provider, RateLimit
from core.quota_tracker import has_remaining_quota, record_call


def _fake_provider(name="fake", window="minute", max_requests=3):
    return Provider(
        name=name, display_name=name, env_key=None, base_url=None, auth={},
        limits=[RateLimit(window=window, max_requests=max_requests)],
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
