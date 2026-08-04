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
_state: dict = {"process_alive": None, "running": {}, "last_completed_at": None, "last_completed_job": None}

# Only the scheduler process publishes a liveness report. Anything else that
# runs a job - scheduler/run_job.py, the admin trigger route - updates the
# in-memory state and writes nothing, because the file describes ONE process's
# queue and a second writer corrupts that. Left unset, a manual run that
# happened to overlap the scheduler would overwrite the scheduler's report with
# its own (process_alive: null, one job running), and the supervisor would be
# reading a different process's health while judging this one.
_publishing = False


def publish_from_this_process() -> None:
    """Declare this process the owner of the liveness file. Scheduler only."""
    global _publishing
    _publishing = True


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

# How long the queue may sit with nothing running and nothing finishing. The
# queue beat fires every 2 minutes, so this is seven missed beats. Only applies
# when no job is running: a long job under its own budget is not idleness.
QUEUE_IDLE_LIMIT_SECONDS = 15 * 60


def verdict(state: dict | None, now: float | None = None) -> str | None:
    """Why the scheduler should be restarted, or None if it is healthy.

    Pure and side-effect free so the rules can be tested directly rather than by
    running a scheduler and waiting.
    """
    if state is None:
        return None  # nothing written yet - startup grace, decided by the caller

    now = time.time() if now is None else now

    alive = state.get("process_alive")
    if alive is None:
        return None
    age = now - alive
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

    # Process fine, nothing running, nothing finishing: the executor has stopped
    # draining even though the process itself is responsive.
    if not state.get("running"):
        last = state.get("last_completed_at")
        if last is not None and now - last > QUEUE_IDLE_LIMIT_SECONDS:
            return (f"no job has completed in {(now - last) / 60:.0f} min and none is running - "
                    f"the executor has stopped draining")

    return None
