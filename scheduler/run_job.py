"""Run one scheduled job right now, by id.

    python -m scheduler.run_job --list
    python -m scheduler.run_job club_metadata

There was no way to do this. A job on a weekly or monthly trigger could only be
exercised by waiting for it, or by hand-importing whichever ingestion function
it happened to wrap - which is not the same code path and does not prove the
job works. Four sources (Wikidata, Kaggle, OpenFootball, RSS) were built,
tested, scheduled, and had delivered zero rows, and there was no way to find out
why short of leaving the scheduler up for a week.

It dispatches against scheduler/job_table.py, the same list build_scheduler()
iterates, so what runs here is exactly what runs on the schedule. It also goes
through the same run_job() wrapper, so a manual run lands in the job_runs ledger
and satisfies the freshness check like any other.

This does NOT start a scheduler and does not need one running - though it is
safe alongside one. Both processes share a single SQLite writer, so a long
manual job can make the scheduler's jobs wait; agents/coordinator.py's
_write_with_retry pattern covers the important writers.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

import ingestion.providers  # noqa: F401,E402 - registers every provider adapter
from scheduler import job_table  # noqa: E402
from scheduler.scheduler_app import run_job  # noqa: E402


def _fmt(seconds: int) -> str:
    if seconds >= 86400:
        return f"{seconds / 86400:g}d"
    if seconds >= 3600:
        return f"{seconds / 3600:g}h"
    return f"{seconds / 60:g}m"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("job_id", nargs="?", help="job to run; omit with --list")
    parser.add_argument("--list", action="store_true", help="show every job id and exit")
    args = parser.parse_args(argv)

    if args.list or not args.job_id:
        print(f"{'job id':24} {'lane':8} {'every':>7} {'budget':>7}")
        for job in job_table.JOBS:
            print(f"{job.id:24} {job.lane:8} {_fmt(job.expected_interval):>7} {_fmt(job.max_runtime):>7}")
        return 0 if args.list else 2

    try:
        job = job_table.get(args.job_id)
    except KeyError as exc:
        print(exc, file=sys.stderr)
        return 2

    print(f"running {job.id} (budget {_fmt(job.max_runtime)})...", flush=True)
    started = time.monotonic()
    try:
        result = run_job(job)
    except Exception as exc:
        print(f"{job.id} FAILED after {time.monotonic() - started:.1f}s: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 1
    print(f"{job.id} finished in {time.monotonic() - started:.1f}s")
    if result is not None:
        print(f"  -> {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
