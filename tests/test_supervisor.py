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

import pytest

from scheduler import liveness, supervisor
from scheduler.liveness import verdict


#: Distinguishes "caller said nothing" from "caller explicitly said None", which
#: is a real state: last_completed_at is null until something first completes.
_UNSET = object()


def _state(process_alive_age=0.0, running=None, last_completed_age=0.0, now=None,
           suspend=None, started_age=None, last_completed_at=_UNSET):
    """A liveness report as the scheduler publishes one.

    `suspend` takes (resumed_age, seconds) and builds the record note_suspend
    writes. `last_completed_at=None` describes a process that has never
    completed anything, which is the state after every restart.
    """
    now = time.time() if now is None else now
    state = {
        "process_alive": now - process_alive_age,
        "running": running or {},
        "last_completed_at": (now - last_completed_age
                              if last_completed_at is _UNSET else last_completed_at),
        "last_completed_job": "queue_beat",
        "started_at": None if started_age is None else now - started_age,
    }
    if suspend is not None:
        resumed_age, seconds = suspend
        state["last_suspend"] = {"resumed_at": now - resumed_age, "seconds": seconds}
    return state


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

    def test_the_suspend_threshold_exceeds_both_loop_intervals(self):
        # Below either loop's own sleep, ordinary jitter would read as a suspend
        # and forgive a real freeze.
        assert liveness.SUSPEND_MIN_GAP_SECONDS > liveness.PROCESS_ALIVE_INTERVAL_SECONDS * 2
        assert liveness.SUSPEND_MIN_GAP_SECONDS > supervisor.POLL_SECONDS * 2

    def test_the_suspend_threshold_is_below_the_staleness_limit(self):
        # A gap it cannot notice until after the staleness rule has already
        # fired is no protection at all.
        assert liveness.SUSPEND_MIN_GAP_SECONDS < liveness.PROCESS_STALE_SECONDS

    def test_the_supervisor_grace_covers_several_pings_and_a_beat(self):
        # Long enough for the child to publish a corrected report before anyone
        # reads it.
        assert liveness.SUSPEND_GRACE_SECONDS > liveness.PROCESS_ALIVE_INTERVAL_SECONDS * 3
        assert liveness.SUSPEND_GRACE_SECONDS >= liveness.QUEUE_BEAT_INTERVAL_SECONDS

    def test_forgiveness_outlasts_the_supervisor_grace(self):
        # The two mechanisms overlap on purpose - one hands over to the other.
        assert liveness.SUSPEND_FORGIVENESS_SECONDS > liveness.SUSPEND_GRACE_SECONDS


class TestSleepGapDetection:
    """Telling "the machine went away" from "this loop was slow", using only the
    length a sleep asked for against the length it took."""

    def test_a_sleep_that_took_as_long_as_asked_is_not_a_suspend(self):
        now = time.time()
        assert liveness.measure_sleep_gap(now - 30, 30, now) == 0.0

    def test_scheduler_jitter_is_not_a_suspend(self):
        # A few seconds of overrun is a busy machine, not an absent one. If this
        # threshold were low every GC pause would forgive a real freeze.
        now = time.time()
        assert liveness.measure_sleep_gap(now - 34, 30, now) == 0.0

    def test_a_hundred_minute_gap_after_a_thirty_second_sleep_is_a_suspend(self):
        # The actual incident: time.sleep(30) returned 100 minutes later because
        # the laptop suspended on a critical-battery trigger.
        now = time.time()
        assert liveness.measure_sleep_gap(now - 6030, 30, now) > 0

    def test_the_gap_excludes_the_sleep_it_was_asked_for(self):
        # 130s elapsed on a 30s sleep is 100s missing, not 130s - otherwise
        # every measurement over-forgives by one whole interval.
        now = time.time()
        assert liveness.measure_sleep_gap(now - 130, 30, now) == pytest.approx(100.0)

    def test_a_backwards_clock_step_is_not_a_suspend(self):
        # NTP can step the clock backwards. That must read as zero rather than
        # as a suspend, and must not raise.
        now = time.time()
        assert liveness.measure_sleep_gap(now + 500, 30, now) == 0.0


class TestSuspendGivesRunningJobsTheirTimeBack:
    def _isolate(self, monkeypatch, running):
        monkeypatch.setattr(liveness, "_state",
                            {"process_alive": None, "running": running,
                             "last_completed_at": None, "last_completed_job": None,
                             "started_at": None, "last_suspend": None})

    def test_a_job_started_before_the_suspend_has_its_baseline_shifted(self, monkeypatch):
        """openfootball, 90 min into a 3-hour budget, sleeps through a 2-hour
        suspend. Afterwards it must read 90 minutes of WORK, not 210 of calendar."""
        now = time.time()
        running = {"openfootball": {"started": now - 90 * 60 - 2 * 3600, "max_runtime": 3 * 3600}}
        self._isolate(monkeypatch, running)
        liveness.note_suspend(2 * 3600, now=now)
        assert now - running["openfootball"]["started"] == pytest.approx(90 * 60)

    def test_a_job_started_after_the_resume_is_left_alone(self, monkeypatch):
        # An executor thread can start a job between the resume and the ping
        # loop's next tick. That job lost nothing and must not be credited.
        now = time.time()
        running = {"fresh": {"started": now - 10, "max_runtime": 600}}
        self._isolate(monkeypatch, running)
        liveness.note_suspend(2 * 3600, now=now)
        assert running["fresh"]["started"] == pytest.approx(now - 10)

    def test_a_suspend_of_zero_or_less_records_nothing(self, monkeypatch):
        self._isolate(monkeypatch, {})
        liveness.note_suspend(0)
        assert liveness._state["last_suspend"] is None

    def test_the_record_survives_for_verdict_to_read(self, monkeypatch):
        now = time.time()
        self._isolate(monkeypatch, {})
        liveness.note_suspend(600, now=now)
        assert liveness._state["last_suspend"] == {"resumed_at": now, "seconds": 600.0}


class TestVerdictForgivesASuspend:
    def test_a_stale_ping_that_spans_a_recorded_suspend_is_not_a_freeze(self):
        """The exact restart being fixed: silent for 100 minutes, 100 of which
        the machine was asleep, so zero minutes it could have been talking."""
        now = time.time()
        state = _state(process_alive_age=100 * 60, suspend=(5, 100 * 60), now=now)
        assert verdict(state, now) is None

    def test_a_freeze_after_the_resume_is_still_caught(self):
        # process_alive NEWER than resumed_at means the process pinged after the
        # machine came back and then stopped. This is the test that stops the
        # fix from becoming a blindfold.
        now = time.time()
        state = _state(process_alive_age=liveness.PROCESS_STALE_SECONDS + 120,
                       suspend=(liveness.PROCESS_STALE_SECONDS + 300, 100 * 60), now=now)
        assert "frozen" in verdict(state, now)

    def test_forgiveness_expires(self):
        # A suspend older than the forgiveness window excuses nothing, or one
        # nap would immunise the process for the rest of its life.
        now = time.time()
        state = _state(process_alive_age=100 * 60,
                       suspend=(liveness.SUSPEND_FORGIVENESS_SECONDS + 60, 100 * 60), now=now)
        assert "frozen" in verdict(state, now)

    def test_a_job_budget_is_not_forgiven_twice(self):
        # note_suspend already shifted `started`. If verdict subtracted the
        # suspended time again a genuinely wedged job would get a free hour.
        now = time.time()
        state = _state(running={"x": {"started": now - 3600, "max_runtime": 600}},
                       suspend=(5, 100 * 60), now=now)
        assert "wedged" in verdict(state, now)

    def test_a_file_with_no_suspend_record_behaves_exactly_as_before(self):
        # Backward compatibility: today's on-disk format, read by the new code,
        # must produce today's answers.
        now = time.time()
        assert verdict(_state(now=now), now) is None
        assert "frozen" in verdict(_state(process_alive_age=100 * 60, now=now), now)


class TestQueueBeatCannotBeStarved:
    def test_the_beat_has_a_lane_of_its_own(self):
        # It shared the single default thread with fifteen jobs, so it was
        # dropped whenever anything ran - which is whenever it mattered.
        from scheduler.job_table import BEAT_LANE, QUEUE_BEAT
        assert QUEUE_BEAT.lane == BEAT_LANE

    def test_the_beat_does_not_write_to_the_ledger(self):
        # 720 rows a day of infrastructure noise in the table job_self_check and
        # _overdue_job_ids read - and a third concurrent SQLite writer on a lane
        # that exists precisely to avoid one.
        from scheduler.job_table import QUEUE_BEAT
        assert QUEUE_BEAT.ledger is False

    def test_real_jobs_still_write_to_the_ledger(self):
        # The guard must be opt-out for infrastructure, never the default:
        # _overdue_job_ids reads this table to decide what to catch up.
        from scheduler.job_table import JOBS
        assert all(j.ledger for j in JOBS)

    def test_every_declared_lane_has_an_executor(self):
        # A job pointing at a lane build_scheduler() never created raises
        # KeyError at add_job time and the scheduler does not start at all.
        from scheduler import scheduler_app
        from scheduler.job_table import JOBS, QUEUE_BEAT
        declared = {j.lane for j in (*JOBS, QUEUE_BEAT)}
        assert declared <= set(scheduler_app.LANES), \
            f"lanes with no executor: {declared - set(scheduler_app.LANES)}"


class TestVerdictRuleThreeCanActuallyFire:
    def test_a_long_job_no_longer_suppresses_the_idle_rule(self):
        """The `if not running` gate meant one long job disabled the only rule
        designed to catch a stopped executor. The beat has its own lane now, so
        a completion is due every 2 minutes whatever else is in flight."""
        now = time.time()
        state = _state(last_completed_age=liveness.QUEUE_IDLE_LIMIT_SECONDS + 60,
                       running={"openfootball": {"started": now - 60, "max_runtime": 3 * 3600}},
                       now=now)
        assert "stopped draining" in verdict(state, now)

    def test_an_executor_that_never_drains_at_all_is_caught(self):
        # last_completed_at is null and stays null forever if the executor never
        # starts, so this process used to look healthy indefinitely: rule 1
        # satisfied by a fine main thread, rule 2 with nothing to judge, rule 3
        # disabled by its own null check.
        now = time.time()
        state = _state(last_completed_at=None,
                       started_age=liveness.QUEUE_IDLE_LIMIT_SECONDS + 60, now=now)
        assert "stopped draining" in verdict(state, now)
        assert "since the process started" in verdict(state, now)

    def test_a_fresh_process_is_not_judged_before_the_first_beat_could_land(self):
        # The beat fires 120s after start and startup imports are slow.
        now = time.time()
        assert verdict(_state(last_completed_at=None, started_age=120, now=now), now) is None

    def test_a_file_without_started_at_skips_the_rule(self):
        # Backward compatibility with a report written by the previous version.
        now = time.time()
        assert verdict(_state(last_completed_at=None, started_age=None, now=now), now) is None

    def test_an_idle_queue_that_spans_a_suspend_is_not_a_stalled_executor(self):
        now = time.time()
        state = _state(last_completed_age=100 * 60, suspend=(5, 100 * 60), now=now)
        assert verdict(state, now) is None


class TestVerdictLeavesHealthyWorkAlone:
    def test_idle_but_beating_is_healthy(self):
        assert verdict(_state()) is None

    def test_a_long_job_inside_its_budget_is_NOT_killed(self):
        """The regression that mattered.

        job_generate_predictions runs ~5.5 minutes and grows with the match
        table. Under the old single-timestamp design that read as a hang,
        because the liveness write was queued behind it.

        last_completed_age is now SMALL rather than as old as the job. That is
        the point of giving the beat its own lane: while a long job holds the
        default thread, the beat still completes every 2 minutes, so a healthy
        long run no longer looks like a stalled queue. Before the lane split
        this state was unreachable - the beat was dropped for the whole run.
        """
        now = time.time()
        state = _state(running={"generate_predictions": {"started": now - 40 * 60,
                                                         "max_runtime": 45 * 60}},
                       last_completed_age=60, now=now)
        assert verdict(state, now) is None

    def test_a_multi_hour_job_inside_a_multi_hour_budget_is_NOT_killed(self):
        # run_agents is eight agents over forty fixtures, each doing its own
        # network calls in sequence. Two hours is normal, not a hang - and the
        # beat keeps proving the executor drains throughout, from its own lane.
        now = time.time()
        state = _state(running={"run_agents": {"started": now - 100 * 60, "max_runtime": 2 * 3600}},
                       last_completed_age=60, now=now)
        assert verdict(state, now) is None

    def test_a_long_default_lane_job_does_not_starve_the_beat(self):
        """What marries the lane split to the rule-3 change.

        Removing the `if not running` gate WITHOUT the dedicated lane would kill
        a healthy 20-minute tier1_fixtures run: the beat would be dropped for
        the whole run, last_completed_at would go stale, and rule 3 would fire.
        That is the six-kills-a-day regression this module was built to end, so
        the two changes must never be separated.
        """
        from scheduler.job_table import BEAT_LANE, JOBS, QUEUE_BEAT
        assert QUEUE_BEAT.lane == BEAT_LANE
        # Nothing on this lane may hold it long enough to delay a 2-minute beat.
        # keep_awake is the only other occupant and is bounded by a 10s timeout;
        # anything slower belongs on default or bulk.
        slow = [j.id for j in JOBS if j.lane == BEAT_LANE and j.max_runtime > 2 * 60]
        assert not slow, f"these would starve the beat from its own lane: {slow}"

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
                             "last_completed_job": None, "started_at": None,
                             "last_suspend": None})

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
