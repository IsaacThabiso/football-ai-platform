"""The retraining loop, which has to survive a deployed machine.

The failure this guards against is silent by nature: training that never runs
looks exactly like training that is not due yet. Nothing errors, no page
changes, and the models simply get older while continuing to serve.
"""

import time
from datetime import datetime, timedelta, timezone

import pytest

from scheduler import jobs


@pytest.fixture
def no_marker(tmp_path, monkeypatch):
    """Point the in-progress marker at a temp path, never the real one."""
    marker = tmp_path / "training_in_progress"
    monkeypatch.setattr(jobs, "_TRAINING_MARKER", marker)
    return marker


@pytest.fixture
def never_launches(monkeypatch):
    """Record whether a trainer WOULD have been launched, without launching."""
    launched = []

    class FakeChild:
        pid = 4242

    def fake_popen(*args, **kwargs):
        launched.append(args)
        return FakeChild()

    monkeypatch.setattr("subprocess.Popen", fake_popen)
    return launched


def _age(monkeypatch, hours):
    monkeypatch.setattr(jobs, "_hours_since_last_training", lambda: hours)


def test_does_not_retrain_while_models_are_fresh(monkeypatch, no_marker, never_launches):
    _age(monkeypatch, jobs.RETRAIN_INTERVAL_DAYS * 24 - 1)
    result = jobs.job_retrain_models()
    assert "skipped" in result
    assert not never_launches, "started training that was not due"
    assert not no_marker.exists()


def test_retrains_once_the_interval_has_passed(monkeypatch, no_marker, never_launches):
    _age(monkeypatch, jobs.RETRAIN_INTERVAL_DAYS * 24 + 1)
    result = jobs.job_retrain_models()
    assert result.get("training_pid") == 4242
    assert len(never_launches) == 1
    assert no_marker.exists(), "must mark the run so a second one cannot start"


def test_retrains_when_nothing_has_ever_been_trained(monkeypatch, no_marker, never_launches):
    """A fresh deployment has no models at all and must not wait two days."""
    _age(monkeypatch, None)
    assert jobs.job_retrain_models().get("training_pid") == 4242


def test_a_second_trainer_cannot_start_alongside_the_first(monkeypatch, no_marker, never_launches):
    """Two trainers would fight over the same model files."""
    _age(monkeypatch, jobs.RETRAIN_INTERVAL_DAYS * 24 + 1)
    jobs.job_retrain_models()
    never_launches.clear()

    result = jobs.job_retrain_models()
    assert "skipped" in result
    assert not never_launches


def test_a_dead_training_run_does_not_block_retraining_forever(monkeypatch, no_marker, never_launches):
    """The machine can be rebooted mid-run, leaving the marker behind.

    Without ageing it out, one crash would stop the platform ever retraining
    again - and it would look exactly like a healthy in-progress run.
    """
    _age(monkeypatch, jobs.RETRAIN_INTERVAL_DAYS * 24 + 1)
    no_marker.write_text("stale", encoding="utf-8")
    old = time.time() - (jobs.TRAINING_STALE_HOURS + 1) * 3600
    import os
    os.utime(no_marker, (old, old))

    assert jobs.job_retrain_models().get("training_pid") == 4242


def test_the_interval_is_two_days():
    """Stated explicitly because it is a deployment promise, not a detail."""
    assert jobs.RETRAIN_INTERVAL_DAYS == 2


def test_model_age_is_read_from_the_registry_not_the_clock(db_conn, monkeypatch):
    """Being due must depend on the data, not on how long this process has run.

    This is the whole reason the job polls instead of using a 2-day trigger:
    the scheduler restarts often, and an interval measured from process start
    would reset every time.
    """
    monkeypatch.setattr(jobs, "get_connection", lambda *a, **k: db_conn)
    # UTC, because model_registry.trained_at is written by SQLite's
    # datetime('now') and compared against julianday('now') - both UTC. Using
    # local time here read as 28 hours instead of 30 on a UTC+2 machine.
    trained = (datetime.now(timezone.utc) - timedelta(hours=30)).strftime("%Y-%m-%d %H:%M:%S")
    db_conn.execute(
        "INSERT INTO model_registry (market, model_path, trained_at, is_active, n_train) "
        "VALUES ('over_25', 'x.pkl', ?, 1, 100)",
        (trained,),
    )
    db_conn.commit()

    hours = jobs._hours_since_last_training()
    assert 29 < hours < 31, f"expected ~30 hours from the registry, got {hours}"
