"""Supervisor liveness: telling a wedged queue from a busy one.

The supervisor exists because a scheduler outage went unnoticed for ~8.5 hours.
A supervisor whose own log is silent reproduces that failure one level up, which
is exactly what happened on the first live run - it restarted processes
correctly while writing nothing at all.

Then it developed the opposite fault. Liveness was a single timestamp written by
a queued job, so a job that was merely SLOW was indistinguishable from a job
that was stuck, and the supervisor killed the scheduler six times in 24 hours.
Every kill reset APScheduler's interval triggers, so the 4-hourly agent sweep
and the weekly Wikidata/Kaggle/OpenFootball jobs almost never reached their
first run - four data sources sat at zero rows because of it.

Most of what follows pins the restraint rather than the aggression: the cases
where the supervisor must do NOTHING are the ones that regressed.
"""

import logging
import time

from scheduler import liveness, supervisor
from scheduler.liveness import verdict


def _state(process_alive_age=0.0, running=None, last_completed_age=0.0, now=None):
    now = time.time() if now is None else now
    return {
        "process_alive": now - process_alive_age,
        "running": running or {},
        "last_completed_at": now - last_completed_age,
        "last_completed_job": "queue_beat",
    }


class TestLogging:
    def test_the_supervisor_can_actually_log(self):
        """Its handlers must be on ITS logger, not obtained via basicConfig.

        A second logging.basicConfig call is a silent no-op once the root logger
        has handlers, so supervisor.log stayed at 0 bytes through a working
        restart.
        """
        assert supervisor.logger.handlers, "supervisor logger has no handlers of its own"
        assert any(isinstance(h, logging.FileHandler) for h in supervisor.logger.handlers)

    def test_does_not_double_log_through_the_root(self):
        assert supervisor.logger.propagate is False


class TestThresholds:
    def test_process_stale_window_exceeds_the_ping_interval(self):
        # Otherwise a single missed ping would kill a healthy scheduler.
        assert liveness.PROCESS_STALE_SECONDS > liveness.PROCESS_ALIVE_INTERVAL_SECONDS * 5

    def test_queue_idle_limit_exceeds_the_beat_interval(self):
        assert liveness.QUEUE_IDLE_LIMIT_SECONDS > liveness.QUEUE_BEAT_INTERVAL_SECONDS * 5

    def test_backoff_is_bounded(self):
        # A child that dies instantly on a bad import must not spin the CPU,
        # but giving up entirely is not an option either.
        assert supervisor.BACKOFF_START_SECONDS >= 1
        assert supervisor.BACKOFF_MAX_SECONDS <= 3600
        assert supervisor.BACKOFF_MAX_SECONDS > supervisor.BACKOFF_START_SECONDS


class TestVerdictLeavesHealthyWorkAlone:
    def test_idle_but_beating_is_healthy(self):
        assert verdict(_state()) is None

    def test_a_long_job_inside_its_budget_is_NOT_killed(self):
        """The regression that mattered.

        job_generate_predictions runs ~5.5 minutes and grows with the match
        table. Under the old single-timestamp design that read as a hang,
        because the liveness write was queued behind it.
        """
        now = time.time()
        state = _state(running={"generate_predictions": {"started": now - 40 * 60,
                                                         "max_runtime": 45 * 60}},
                       last_completed_age=40 * 60, now=now)
        assert verdict(state, now) is None

    def test_a_multi_hour_job_inside_a_multi_hour_budget_is_NOT_killed(self):
        # run_agents is eight agents over forty fixtures, each doing its own
        # network calls in sequence. Two hours is normal, not a hang.
        now = time.time()
        state = _state(running={"run_agents": {"started": now - 100 * 60, "max_runtime": 2 * 3600}},
                       last_completed_age=100 * 60, now=now)
        assert verdict(state, now) is None

    def test_no_liveness_file_is_unknown_not_dead(self):
        # None means "nothing written yet" and must not read as an infinite age,
        # or every child dies during its startup imports.
        assert verdict(None) is None

    def test_a_corrupt_file_reads_as_unknown(self, tmp_path, monkeypatch):
        path = tmp_path / "liveness.json"
        path.write_text("{not json", encoding="utf-8")
        monkeypatch.setattr(liveness, "LIVENESS_PATH", path)
        assert liveness.read_state() is None


class TestVerdictCatchesRealFailures:
    def test_frozen_main_thread_is_caught(self):
        reason = verdict(_state(process_alive_age=liveness.PROCESS_STALE_SECONDS + 60))
        assert reason is not None and "frozen" in reason

    def test_a_job_over_its_own_budget_is_wedged(self):
        now = time.time()
        state = _state(running={"tier1_fixtures": {"started": now - 30 * 60, "max_runtime": 20 * 60}},
                       now=now)
        reason = verdict(state, now)
        assert reason is not None and "tier1_fixtures" in reason and "wedged" in reason

    def test_a_stalled_executor_with_nothing_running_is_caught(self):
        """The case the other two rules miss: process responsive, queue empty,
        and yet nothing has completed - the executor has stopped draining."""
        reason = verdict(_state(last_completed_age=liveness.QUEUE_IDLE_LIMIT_SECONDS + 60))
        assert reason is not None and "stopped draining" in reason

    def test_process_death_outranks_a_wedged_job(self):
        # Both true at once: report the more fundamental failure.
        now = time.time()
        state = _state(process_alive_age=liveness.PROCESS_STALE_SECONDS + 60,
                       running={"x": {"started": now - 9999, "max_runtime": 1}}, now=now)
        assert "frozen" in verdict(state, now)


class TestLivenessFile:
    def _isolate(self, tmp_path, monkeypatch, publishing=True):
        monkeypatch.setattr(liveness, "LIVENESS_PATH", tmp_path / "liveness.json")
        monkeypatch.setattr(liveness, "_publishing", publishing)
        monkeypatch.setattr(liveness, "_state",
                            {"process_alive": None, "running": {}, "last_completed_at": None,
                             "last_completed_job": None})

    def test_round_trips_through_disk(self, tmp_path, monkeypatch):
        self._isolate(tmp_path, monkeypatch)
        liveness.note_job_started("club_metadata", 5400)
        liveness.write_process_alive()

        state = liveness.read_state()
        assert state["running"]["club_metadata"]["max_runtime"] == 5400
        assert verdict(state) is None

        liveness.note_job_finished("club_metadata")
        liveness.write_process_alive()
        state = liveness.read_state()
        assert state["running"] == {}
        assert state["last_completed_job"] == "club_metadata"

    def test_the_budget_travels_in_the_file(self, tmp_path, monkeypatch):
        """So the supervisor needs no knowledge of the job table - it stays a
        light process that imports neither sklearn nor every provider adapter."""
        self._isolate(tmp_path, monkeypatch)
        liveness.note_job_started("kaggle_datasets", 3 * 3600)
        liveness.write_process_alive()
        assert liveness.read_state()["running"]["kaggle_datasets"]["max_runtime"] == 3 * 3600

    def test_a_non_publishing_process_writes_nothing(self, tmp_path, monkeypatch):
        """scheduler/run_job.py runs jobs in its OWN process. If it wrote here it
        would replace the scheduler's report with its own, and the supervisor
        would judge the scheduler's health from a different process's file."""
        self._isolate(tmp_path, monkeypatch, publishing=False)
        liveness.note_job_started("openfootball", 3600)
        liveness.write_process_alive()
        assert liveness.read_state() is None
        assert not (tmp_path / "liveness.json").exists()

    def test_a_failed_write_does_not_raise(self, tmp_path, monkeypatch):
        """A status write that fails must not fail the job it was reporting on.
        The report goes stale instead, which the supervisor already handles."""
        self._isolate(tmp_path, monkeypatch)
        monkeypatch.setattr(liveness, "LIVENESS_PATH", tmp_path / "no-such-dir" / "liveness.json")
        liveness.write_process_alive()  # must not raise

    def test_job_bookkeeping_never_touches_the_disk(self, tmp_path, monkeypatch):
        """Executor threads only mutate memory.

        The first version flushed inside the lock from every thread, so a
        blocked file write on an executor thread held the lock and the main
        thread froze behind it - the scheduler stopped responding four minutes
        after starting and stayed frozen for 71 minutes.
        """
        self._isolate(tmp_path, monkeypatch)
        liveness.note_job_started("run_agents", 7200)
        liveness.note_job_finished("run_agents")
        assert not (tmp_path / "liveness.json").exists(), \
            "job start/finish must not write to disk - only write_process_alive may"
