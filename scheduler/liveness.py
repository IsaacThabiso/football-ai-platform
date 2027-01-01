"""What the scheduler tells the supervisor about its own health.

The previous design was a single timestamp written by a scheduled job. The
reasoning was sound - jobs run on one executor thread, so a heartbeat from the
main thread would keep reporting "alive" straight through a wedged queue - but
one timestamp cannot express the difference between:

    the queue is WEDGED       a job is blocked on a socket and nothing will
                              ever drain behind it
    the queue is BUSY         a job is doing exactly what it was asked to do
                              and is taking a while

and the supervisor had no choice but to treat both as failure. It killed the
scheduler six times in twenty-four hours. Every kill reset every IntervalTrigger,
which is why the 4-hourly agent sweep and the weekly Wikidata/Kaggle/OpenFootball
jobs went days without firing: the process almost never survived long enough to
reach their first run. Live proof of the mechanism, from scheduler.log:

    Running job "job_generate_predictions" ...
    Execution of job "_write_heartbeat" skipped: maximum number of running
        instances reached (1)
    Run time of job "_write_heartbeat" was missed by 0:05:16

Nothing was wrong. A healthy job held the thread for five minutes and the
liveness signal went quiet because it was queued behind it.

So this reports three facts instead of one, and lets the supervisor apply a
different rule to each:

    process_alive       main thread, every 30s. Answers "is the process
                        running at all" - the fast, unambiguous check.
    running             which jobs are executing right now, when each started,
                        and how long each is ALLOWED to take. A job over its
                        own budget is wedged; a job under it is working.
    last_completed_at   when anything last finished. Catches the case both
                        others miss: the process is fine, nothing is running,
                        and the queue has silently stopped draining.

The file is written atomically (temp + os.replace) because the main thread and
the executor threads both touch it, and the supervisor reads it from another
process entirely.
"""

import json
import logging
import os
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

LIVENESS_PATH = Path(__file__).resolve().parent.parent / "scheduler.liveness.json"

# Main-thread ping. Frequent and cheap - it does no work beyond a file write, so
# it cannot itself be the thing that goes slow.
PROCESS_ALIVE_INTERVAL_SECONDS = 30

# The cheap job that proves the EXECUTOR is still draining, as opposed to the
# process merely being alive. Kept as a real queued job for exactly that reason.
QUEUE_BEAT_INTERVAL_SECONDS = 120

_lock = threading.Lock()
_state: dict = {"process_alive": None, "running": {}, "last_completed_at": None,
                "last_completed_job": None, "started_at": None, "last_suspend": None}

# Only the scheduler process publishes a liveness report. Anything else that
# runs a job - scheduler/run_job.py, the admin trigger route - updates the
# in-memory state and writes nothing, because the file describes ONE process's
# queue and a second writer corrupts that. Left unset, a manual run that
# happened to overlap the scheduler would overwrite the scheduler's report with
# its own (process_alive: null, one job running), and the supervisor would be
# reading a different process's health while judging this one.
_publishing = False


def publish_from_this_process() -> None:
    """Declare this process the owner of the liveness file. Scheduler only.

    Also stamps started_at, which is what lets the idle rule in verdict() mean
    anything before the first job has ever completed. Called from
    scheduler_app.main AFTER scheduler.start(), so the clock runs from the
    moment the executor should already be dispatching rather than from the top
    of a slow import.
    """
    global _publishing
    _publishing = True
    with _lock:
        _state["started_at"] = time.time()


def _flush() -> None:
    """Write the report, atomically, and never raise.

    Two rules learned the hard way, in the first live run of this module:

    NEVER HOLD THE LOCK ACROSS I/O. The first version flushed inside the lock,
    so when a file write blocked - a security product scanning the file on
    every write is the likely culprit on this machine - the executor thread sat
    on the lock and the main thread blocked behind it on its next ping. The
    scheduler froze four minutes after starting and stayed frozen for 71
    minutes. The supervisor caught it and restarted correctly, but a liveness
    mechanism that can itself hang the process it measures is not one.

    NEVER RAISE. A failed status write is not a reason to fail a job. If the
    file cannot be written the report goes stale, and a stale report is exactly
    the signal the supervisor already knows how to act on.

    The temp name carries the pid so two processes can never race to replace
    each other's file - which produced a FileNotFoundError when one os.replace
    consumed the temp file the other was about to.
    """
    if not _publishing:
        return
    with _lock:
        snapshot = json.dumps({**_state, "running": dict(_state["running"])})
    tmp = LIVENESS_PATH.with_name(f"{LIVENESS_PATH.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(snapshot, encoding="utf-8")
        os.replace(tmp, LIVENESS_PATH)
    except OSError:
        logger.warning("could not write the liveness report", exc_info=True)


def write_process_alive() -> None:
    """Main thread only - and the ONLY caller that touches the disk.

    Job start/finish updates stay in memory, so an executor thread can never be
    the one holding up a file write. The report can therefore be up to one ping
    interval out of date on which jobs are running, which is immaterial against
    budgets measured in tens of minutes.
    """
    with _lock:
        _state["process_alive"] = time.time()
    _flush()


def note_job_started(job_id: str, max_runtime: float) -> None:
    with _lock:
        _state["running"][job_id] = {"started": time.time(), "max_runtime": max_runtime}


def note_job_finished(job_id: str) -> None:
    with _lock:
        _state["running"].pop(job_id, None)
        _state["last_completed_at"] = time.time()
        _state["last_completed_job"] = job_id


def queue_beat() -> None:
    """Deliberately does no work.

    Its only job is to COMPLETE. Completing updates last_completed_at through
    the same instrumentation every other job goes through, and that is what
    proves the executor is still draining rather than merely that the process is
    alive. Doing nothing is the point: a beat that did real work could go slow
    for real reasons and reintroduce the ambiguity this module exists to remove.
    """


def read_state() -> dict | None:
    """The scheduler's self-report, or None if it has not written one yet."""
    try:
        return json.loads(LIVENESS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# How long the main thread may go quiet before the process counts as dead or
# frozen. Six missed pings - generous for a file write, and far tighter than the
# 45 minutes the old single-signal design was forced into.
PROCESS_STALE_SECONDS = 5 * 60

# How long the queue may sit with nothing finishing. The queue beat fires every
# 2 minutes, so this is seven missed beats.
QUEUE_IDLE_LIMIT_SECONDS = 15 * 60

# --- Machine suspend ---------------------------------------------------------
#
# A laptop that sleeps is not a process that froze, and until this existed the
# two were indistinguishable. Measured, on this machine: Kernel-Power 524
# ("Critical Battery Trigger Met") then 42 ("entering sleep") at 16:52:49, resumed
# 18:33:03, and the supervisor immediately killed a perfectly healthy
# tier1_fixtures run for "main thread silent for 100 min". Every clock this
# module reads is a wall clock, so the whole nap was charged to the process.
#
# DETECTED BY COMPARING A SLEEP AGAINST THE LENGTH IT ASKED FOR, deliberately
# not by comparing time.time() against time.monotonic(). On Windows
# time.monotonic() is GetTickCount64, which is derived from biased interrupt
# time and on most machines DOES advance across S3 - so that comparison is
# firmware-dependent on the exact platform the bug was found on, and could not
# be honestly tested. A loop already knows how long it asked to sleep; if
# sleep(30) returns 100 minutes later, the process was not running. That needs
# no second clock, works identically in the scheduler and the supervisor, and
# is testable with two floats.

# The gap that means "the machine went away" rather than "this loop was slow".
# Both loops that use it sleep 30s and do nothing else, so this is three whole
# intervals of a thread that only sleeps: above ordinary jitter, GC and OS
# descheduling, and well below the staleness limit it protects, so genuine
# slowness is still caught. Deliberately not lower - a false "that was a
# suspend" excuses a real freeze, which is the one thing this file must not do.
SUSPEND_MIN_GAP_SECONDS = 90

# How long after a resume a recorded suspend still excuses a stale age.
# process_alive refreshes within 30s of resume and the beat within ~120s, so ten
# minutes is generous. Bounded on purpose: an unbounded record in a file that
# outlives the nap would excuse a genuine freeze forever.
SUSPEND_FORGIVENESS_SECONDS = 10 * 60

# How long the supervisor refuses to judge the child after noticing its OWN
# resume. Four ping intervals and one beat interval, so the child has had
# several chances to publish a post-resume report before anyone reads it.
SUSPEND_GRACE_SECONDS = 2 * 60


def measure_sleep_gap(started_at: float, expected_seconds: float,
                      now: float | None = None) -> float:
    """Wall-clock time a sleep of KNOWN length lost to something outside this process.

    Returns 0.0 when the sleep took roughly as long as it was asked to, and the
    size of the gap in seconds when it did not.

    Pure, so the scheduler's ping loop and the supervisor's poll loop share one
    rule, and so the rule can be tested with two floats instead of by suspending
    a laptop.

    Callers must time the SLEEP ALONE, not a whole loop iteration. _flush() can
    block for minutes - see its docstring - and a blocked write is a partly
    frozen process, not a suspend. Charging it as one would forgive exactly the
    failure the supervisor exists to catch.
    """
    now = time.time() if now is None else now
    gap = (now - started_at) - expected_seconds
    # A negative gap is not a short nap, it is NTP stepping the clock backwards.
    return gap if gap > SUSPEND_MIN_GAP_SECONDS else 0.0


def note_suspend(seconds: float, now: float | None = None) -> None:
    """Record that the machine was away, and give in-flight jobs the time back.

    Scheduler process only. Two corrections, because the two facts have
    different lifetimes:

      running[*].started   Shifted FORWARD, permanently. A job budget measures
                           how long a job has been able to WORK, not how much
                           calendar has passed. openfootball has a 3-hour
                           budget; a 2-hour suspend 90 minutes in must not spend
                           it. Corrected here at the source, so verdict() needs
                           no time-limited excuse for a job that may legitimately
                           still have hours left to run.

      last_suspend         Published so verdict() can forgive process_alive and
                           the idle age, both of which refresh within minutes of
                           a resume and so only need a short window.

    A job that started AFTER the suspend began is left alone: nothing ran while
    the machine was down, but an executor thread can start one between the
    resume and this call, and that job lost nothing.

    Does not flush. The caller writes immediately afterwards, so one atomic
    replace publishes the fresh ping, this record and the shifted baselines
    together - the supervisor can never read a half-corrected report.
    """
    if seconds <= 0:
        return
    now = time.time() if now is None else now
    began = now - seconds
    with _lock:
        _state["last_suspend"] = {"resumed_at": now, "seconds": float(seconds)}
        shifted = []
        for job_id, info in _state["running"].items():
            if info.get("started", now) < began:
                info["started"] = info.get("started", now) + seconds
                shifted.append(job_id)
    # The forensic line the last incident lacked: without it, the only trace of
    # a suspend was a restart that looked like an unexplained freeze.
    logger.warning("the machine was away for %.0f min - not counting it against %s",
                   seconds / 60, ", ".join(shifted) if shifted else "any job")


def _resumed_at(state: dict) -> float:
    """When the machine last came back, or 0.0 if it never recorded doing so."""
    return float((state.get("last_suspend") or {}).get("resumed_at") or 0.0)


def _suspended_seconds(state: dict, now: float) -> float:
    """Seconds of the recent past the machine spent not running, or 0.0.

    Expires after SUSPEND_FORGIVENESS_SECONDS. A suspend record read out of a
    file that outlived its usefulness must not excuse a process that is frozen
    now, which is the failure this whole module exists to catch.
    """
    record = state.get("last_suspend") or {}
    resumed = float(record.get("resumed_at") or 0.0)
    if not resumed or now - resumed > SUSPEND_FORGIVENESS_SECONDS:
        return 0.0
    return float(record.get("seconds") or 0.0)


def verdict(state: dict | None, now: float | None = None) -> str | None:
    """Why the scheduler should be restarted, or None if it is healthy.

    Pure and side-effect free so the rules can be tested directly rather than by
    running a scheduler and waiting.
    """
    if state is None:
        return None  # nothing written yet - startup grace, decided by the caller

    now = time.time() if now is None else now

    # A suspend is forgiven for the two AGES below, which refresh within minutes
    # of a resume. It is deliberately NOT applied to job budgets: note_suspend
    # already shifted those baselines at the source, and subtracting it twice
    # would hand a genuinely wedged job a free extra hour.
    excused = _suspended_seconds(state, now)
    resumed = _resumed_at(state)

    alive = state.get("process_alive")
    if alive is None:
        return None
    age = now - alive
    if alive < resumed:
        # This silence spans the nap, so most of it is time the process could
        # not have been talking. A ping AFTER the resume followed by silence is
        # a real freeze and keeps its full age - which is what stops this from
        # becoming a blindfold.
        age -= excused
    if age > PROCESS_STALE_SECONDS:
        return f"main thread silent for {age / 60:.0f} min (limit {PROCESS_STALE_SECONDS / 60:.0f}) - process is dead or frozen"

    # A job over its OWN budget. This is the only case where a long-running job
    # justifies a kill, and the budget travels in the file so the supervisor
    # needs no knowledge of the job table.
    for job_id, info in (state.get("running") or {}).items():
        elapsed = now - info.get("started", now)
        budget = info.get("max_runtime")
        if budget and elapsed > budget:
            return (f"job {job_id} has run {elapsed / 60:.0f} min against a budget of "
                    f"{budget / 60:.0f} min - wedged")

    # Nothing finishing: the executor has stopped draining even though the
    # process itself is responsive.
    #
    # No longer gated on "nothing running". The beat has a lane of its own now
    # (job_table.BEAT_LANE), so a completion is due every 2 minutes whatever
    # else is in flight - and the old gate meant a single stuck job disabled the
    # only rule designed to catch a stuck queue. That gate could only be removed
    # once the beat stopped sharing a thread with fifteen other jobs; before
    # that, any honest 20-minute run would have tripped this.
    #
    # last_completed_at is null until something first completes, and if the
    # executor never starts it stays null FOREVER - so a process whose queue
    # never drained at all was invisible here: rule 1 satisfied by a main thread
    # that is genuinely fine, rule 2 with nothing to judge, rule 3 disabled by
    # its own null check. Falling back to started_at closes that.
    baseline = state.get("last_completed_at")
    never_completed = baseline is None
    if never_completed:
        baseline = state.get("started_at")
    if baseline is not None:
        idle = now - baseline
        if baseline < resumed:
            idle -= excused
        if idle > QUEUE_IDLE_LIMIT_SECONDS:
            since = " since the process started" if never_completed else ""
            return (f"no job has completed in {idle / 60:.0f} min{since} - "
                    f"the executor has stopped draining")

    return None
