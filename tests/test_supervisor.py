"""Supervisor: liveness detection and its own diagnostics.

The supervisor exists because a scheduler outage went unnoticed for ~8.5 hours.
A supervisor whose own log is silent reproduces that failure one level up, which
is exactly what happened on the first live run - it restarted processes
correctly while writing nothing at all.
"""

import logging

from scheduler import supervisor


class TestLogging:
    def test_the_supervisor_can_actually_log(self):
        """Its handlers must be on ITS logger, not obtained via basicConfig.

        supervisor.py imports scheduler_app, whose module-level
        logging.basicConfig runs first and claims the root logger. A second
        basicConfig call is then a silent no-op, so supervisor.log stayed at 0
        bytes through a working restart.
        """
        assert supervisor.logger.handlers, "supervisor logger has no handlers of its own"
        assert any(isinstance(h, logging.FileHandler) for h in supervisor.logger.handlers)

    def test_does_not_double_log_through_the_root(self):
        assert supervisor.logger.propagate is False


class TestThresholds:
    def test_stale_window_exceeds_the_heartbeat_interval(self):
        # Otherwise a single missed beat would kill a healthy scheduler.
        from scheduler.scheduler_app import HEARTBEAT_INTERVAL_MINUTES
        assert supervisor.STALE_AFTER_SECONDS > HEARTBEAT_INTERVAL_MINUTES * 60 * 5

    def test_stale_window_survives_the_slowest_job(self):
        # job_generate_predictions took 4.5 minutes over 367 fixtures and the
        # match table has since grown 2.5x, so a slow cycle is normal. Killing a
        # job that is merely working hard is worse than the hang it guards.
        assert supervisor.STALE_AFTER_SECONDS >= 30 * 60

    def test_backoff_is_bounded(self):
        # A child that dies instantly on a bad import must not spin the CPU,
        # but giving up entirely is not an option either.
        assert supervisor.BACKOFF_START_SECONDS >= 1
        assert supervisor.BACKOFF_MAX_SECONDS <= 3600
        assert supervisor.BACKOFF_MAX_SECONDS > supervisor.BACKOFF_START_SECONDS


class TestHeartbeatAge:
    def test_missing_heartbeat_reads_as_unknown_not_stale(self, tmp_path, monkeypatch):
        # None means "no beat yet" and must not be treated as an infinite age,
        # or a supervisor would kill every child during its startup imports.
        monkeypatch.setattr(supervisor, "HEARTBEAT_PATH", tmp_path / "absent")
        assert supervisor._heartbeat_age() is None

    def test_corrupt_heartbeat_is_survivable(self, tmp_path, monkeypatch):
        path = tmp_path / "hb"
        path.write_text("not-a-number", encoding="utf-8")
        monkeypatch.setattr(supervisor, "HEARTBEAT_PATH", path)
        assert supervisor._heartbeat_age() is None

    def test_fresh_heartbeat_is_young(self, tmp_path, monkeypatch):
        import time
        path = tmp_path / "hb"
        path.write_text(str(time.time()), encoding="utf-8")
        monkeypatch.setattr(supervisor, "HEARTBEAT_PATH", path)
        age = supervisor._heartbeat_age()
        assert age is not None and age < 5
