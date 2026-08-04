"""APScheduler bootstrap - runs as its own process, separate from Flask.

Running the scheduler in-process with Flask's dev-server reloader would spawn
two competing BackgroundScheduler instances that double-fire every job, so
this is always `python -m scheduler.scheduler_app`, never imported by app/.

What runs, how often, on which lane and for how long is defined once in
scheduler/job_table.py. This module only builds a scheduler from it and wraps
each job so its start, finish and duration are recorded - see run_job() below.
"""

import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from apscheduler.events import EVENT_JOB_ERROR
from apscheduler.executors.pool import ThreadPoolExecutor
from apscheduler.schedulers.background import BackgroundScheduler

import ingestion.providers  # noqa: F401 - registers every provider adapter
from scheduler import liveness
from scheduler.job_table import BULK_LANE, DEFAULT_LANE, JOBS, QUEUE_BEAT, Job

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# Published so the supervisor can find a scheduler it did not start. That
# happens whenever a supervisor is killed outright: its child keeps running,
# unwatched, and the replacement supervisor would otherwise start a SECOND
# scheduler beside it - two schedulers double-firing all 26 jobs, which is the
# failure this module's docstring warns about, reached from the other end.
# Written with os.getpid() rather than the pid the supervisor's Popen returned,
# because in this virtualenv Scripts/python.exe re-launches the base
# interpreter, so those are two different processes and only this one is real.
LOCK_PATH = Path(__file__).resolve().parent.parent / "scheduler.lock"


def _record_start(job_id: str) -> int | None:
    """Open a job_runs row. Returns its id, or None if the ledger is unwritable.

    A failure here must never stop the job from running: this is bookkeeping,
    and losing a ledger row is a much smaller problem than skipping an ingest.
    """
    try:
        from core.db import get_connection
        conn = get_connection()
        try:
            cur = conn.execute("INSERT INTO job_runs (job_id) VALUES (?)", (job_id,))
            conn.commit()
            return cur.lastrowid
        finally:
            conn.close()
    except Exception:
        logger.exception("could not open a job_runs row for %s", job_id)
        return None


def _record_finish(row_id: int | None, ok: bool, duration_ms: float, detail: str | None) -> None:
    if row_id is None:
        return
    try:
        from core.db import get_connection
        conn = get_connection()
        try:
            conn.execute(
                "UPDATE job_runs SET finished_at=datetime('now'), ok=?, duration_ms=?, detail=? WHERE id=?",
                (int(ok), duration_ms, detail, row_id),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception:
        logger.exception("could not close the job_runs row for %s", row_id)


def run_job(job: Job):
    """Execute one job with liveness and ledger bookkeeping around it.

    Wrapping the callable rather than listening for APScheduler events, because
    an event listener only learns a job SUBMITTED (queued) or FINISHED - it
    never sees the moment execution actually begins. The supervisor's whole
    "has this job exceeded its budget" rule depends on a real start time, so it
    has to be taken here, inside the executor thread.

    Records both outcomes. agent_runs recorded only failures, which made "this
    job has been succeeding quietly" indistinguishable from "this job has not
    run in five days" - and four ingestion sources sat at zero rows for days
    inside exactly that blind spot.
    """
    started = time.monotonic()
    liveness.note_job_started(job.id, job.max_runtime)
    row_id = _record_start(job.id)
    try:
        result = job.func()
        _record_finish(row_id, True, (time.monotonic() - started) * 1000,
                       None if result is None else str(result)[:400])
        return result
    except Exception as exc:
        _record_finish(row_id, False, (time.monotonic() - started) * 1000,
                       f"{type(exc).__name__}: {exc}"[:400])
        raise
    finally:
        liveness.note_job_finished(job.id)


def _on_job_error(event):
    """APScheduler swallows job exceptions by default.

    A job that throws on every cycle is then indistinguishable in the log from a
    job that is simply quiet - which is how a broken ingest can run for hours
    looking healthy. run_job() already records the failure in job_runs; this
    adds the traceback, which the ledger's 400-character detail cannot hold.
    """
    if event.exception is None:
        return
    logger.error("job %s raised", event.job_id, exc_info=event.exception)


def build_scheduler() -> BackgroundScheduler:
    # Two lanes, deliberately one thread each. Every job shares one SQLite
    # writer, and running two at the same instant crashed live with "database is
    # locked" (job_ingest_tier1_tier2_fixtures against job_ingest_corners), so
    # unbounded concurrency is not on the table. But a single lane meant a
    # 90-minute Kaggle download also blocked the 15-minute fixture sweep queued
    # behind it. One lane for short frequent work, one for long network-bound
    # work; see scheduler/job_table.py for which is which.
    scheduler = BackgroundScheduler(
        timezone="UTC",
        executors={DEFAULT_LANE: ThreadPoolExecutor(1), BULK_LANE: ThreadPoolExecutor(1)},
    )
    # coalesce collapses a backlog of missed runs into one; misfire_grace_time
    # allows a run five minutes late rather than dropping it.
    common = {"max_instances": 1, "coalesce": True, "misfire_grace_time": 300}

    for job in (*JOBS, QUEUE_BEAT):
        scheduler.add_job(run_job, job.trigger, args=[job], id=job.id,
                          executor=job.lane, **common)
    return scheduler


def main():
    LOCK_PATH.write_text(str(os.getpid()), encoding="utf-8")
    scheduler = build_scheduler()
    scheduler.add_listener(_on_job_error, EVENT_JOB_ERROR)
    scheduler.start()
    # This process, and only this process, owns the liveness file - a manual
    # scheduler/run_job.py run must not overwrite the scheduler's report with
    # its own. Written once before the first scheduled run so a supervisor
    # starting alongside us does not read a stale file from the previous
    # process and immediately decide this one is already hung.
    liveness.publish_from_this_process()
    liveness.write_process_alive()
    logger.info("Scheduler started with %d jobs (%d on the bulk lane). Ctrl+C to stop.",
                len(scheduler.get_jobs()), sum(1 for j in JOBS if j.lane == BULK_LANE))
    try:
        # The main thread's only responsibility. It does no work, so if this
        # stops ticking the process itself is dead or frozen - which is a
        # different failure from a stuck queue, and the supervisor treats it as
        # one. See scheduler/liveness.py.
        while True:
            time.sleep(liveness.PROCESS_ALIVE_INTERVAL_SECONDS)
            liveness.write_process_alive()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Shutting down scheduler...")
        scheduler.shutdown()
    finally:
        if LOCK_PATH.exists() and LOCK_PATH.read_text(encoding="utf-8").strip() == str(os.getpid()):
            LOCK_PATH.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
