"""Keeps the scheduler running without anyone watching it.

This exists because the scheduler died once and nothing noticed for roughly
eight and a half hours - no fixtures, odds, results or research ingested in that
window. It had been started as a plain background process, so when the shell
that owned it went away, so did it.

Three distinct failures have to be covered, and only one of them is "the
process exited":

  crashed / killed   the child returns an exit code -> relaunch
  frozen             the process stops responding entirely -> kill, relaunch
  WEDGED QUEUE       the process is fine but a job is blocked forever, so
                     nothing behind it will ever run -> kill, relaunch

The third is why liveness is more than a ping from the main thread. But the
first version of this went too far the other way: it watched a single timestamp
written by a queued job, so a job that was merely SLOW looked exactly like a job
that was stuck. It killed the scheduler six times in twenty-four hours, and
because every restart resets APScheduler's interval triggers, the 4-hourly agent
sweep and the weekly Wikidata/Kaggle/OpenFootball jobs almost never reached
their first run - four data sources sat at zero rows because of it.

The rules now live in scheduler/liveness.py::verdict, which reads three separate
facts and applies a different test to each. A long job that is inside its own
declared budget is healthy and is left alone. That restraint is the fix.

Run it detached:

    python -m scheduler.supervisor

There is one thing this deliberately does not do: survive a reboot. That needs
an entry the operating system owns, and by instruction this stays in code.
scheduler/watchdog.py restarts THIS process if it dies while the machine is up;
after a cold boot the platform stays down until something starts one of them.
"""

import logging
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scheduler.liveness import (LIVENESS_PATH, SUSPEND_GRACE_SECONDS, measure_sleep_gap,
                                read_state, verdict)

ROOT = Path(__file__).resolve().parent.parent
LOCK_PATH = ROOT / "scheduler.supervisor.lock"
# Written by the scheduler itself, and read here to find one this supervisor did
# not start. Not imported from scheduler_app: that module pulls in APScheduler,
# every provider adapter and sklearn, and the supervisor stays deliberately
# light so that its own startup cannot be what fails.
SCHEDULER_LOCK_PATH = ROOT / "scheduler.lock"

# Backoff between relaunches, so a child that dies instantly on a bad import
# cannot spin the CPU. Caps rather than growing forever - the failure may be a
# transient locked database, and giving up entirely is not an option.
BACKOFF_START_SECONDS = 5
BACKOFF_MAX_SECONDS = 300

POLL_SECONDS = 30

# Roll scheduler.log past this size. APScheduler logs every job submission and
# completion, so the file grows steadily and had no rotation at all - it was
# simply appended to forever.
LOG_ROTATE_BYTES = 20 * 1024 * 1024

# How long a freshly spawned child may go without writing any liveness file at
# all. Startup imports every provider adapter plus sklearn, which is slow.
STARTUP_GRACE_SECONDS = 5 * 60

# Handlers are attached to THIS logger rather than through logging.basicConfig.
# basicConfig does nothing when the root logger already has handlers, and
# importing scheduler_app used to run its own basicConfig first - so the
# supervisor's call was a silent no-op and supervisor.log stayed empty at 0
# bytes while it was restarting processes perfectly well. Its diagnostics were
# being discarded precisely when someone would need them: after a crash.
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    _formatter = logging.Formatter("%(asctime)s %(levelname)s supervisor: %(message)s")
    for _handler in (logging.FileHandler(ROOT / "supervisor.log", encoding="utf-8"),
                     logging.StreamHandler()):
        _handler.setFormatter(_formatter)
        logger.addHandler(_handler)


def _already_running() -> bool:
    """True if another supervisor holds the lock.

    Two supervisors mean two schedulers, and two schedulers double-fire every
    job - the exact failure scheduler_app.py's own docstring warns about. The
    lock stores a pid so a file left behind by a killed supervisor does not
    block the next one forever.
    """
    if not LOCK_PATH.exists():
        return False
    try:
        pid = int(LOCK_PATH.read_text(encoding="utf-8").strip())
    except (ValueError, OSError):
        return False
    if pid == os.getpid():
        return False
    return _pid_alive(pid)


def _pid_alive(pid: int) -> bool:
    if sys.platform == "win32":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                             capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def _kill_orphan_scheduler() -> None:
    """Stop a scheduler left running by a supervisor that was killed outright.

    Without this, the sequence is: supervisor is force-killed, its scheduler
    keeps running unwatched, watchdog starts a replacement supervisor, and that
    supervisor starts a SECOND scheduler beside the first. Two schedulers
    double-fire all 26 jobs against one SQLite writer - the exact failure
    scheduler_app.py's docstring warns about, reached from a direction nothing
    was guarding.

    Killing rather than adopting: a Popen handle cannot be recovered for a
    process this supervisor did not create, so it could never be waited on or
    restarted. A clean replacement is the honest option.
    """
    try:
        pid = int(SCHEDULER_LOCK_PATH.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return
    if not _pid_alive(pid):
        SCHEDULER_LOCK_PATH.unlink(missing_ok=True)
        return
    logger.warning("found an orphaned scheduler (pid %s) with no supervisor - stopping it before "
                   "starting a new one, so the two cannot double-fire every job", pid)
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
    else:
        os.kill(pid, 15)
    for _ in range(30):
        if not _pid_alive(pid):
            break
        time.sleep(1)
    SCHEDULER_LOCK_PATH.unlink(missing_ok=True)


def _rotate(path: Path) -> None:
    """Keep one previous generation of a log, so it cannot grow without bound.

    Rotated HERE rather than with logging.RotatingFileHandler because
    scheduler.log is not written through the logging module at all - it is the
    child's stdout, redirected at the OS level, and nothing inside the child can
    roll a handle the parent owns. Spawn time is the only moment the file is
    closed by everyone, which makes it the only safe moment to move it.
    """
    try:
        if not path.exists() or path.stat().st_size < LOG_ROTATE_BYTES:
            return
        previous = path.with_suffix(path.suffix + ".1")
        previous.unlink(missing_ok=True)
        path.rename(previous)
        logger.info("rotated %s at %.1fMB -> %s", path.name,
                    previous.stat().st_size / 1e6, previous.name)
    except OSError:
        # A log that cannot be rotated is a disk-space problem, not a reason to
        # refuse to start the scheduler.
        logger.warning("could not rotate %s", path, exc_info=True)


def _spawn() -> subprocess.Popen:
    _rotate(ROOT / "scheduler.log")
    # Same interpreter that is running the supervisor, so the child inherits the
    # virtualenv without depending on PATH.
    return subprocess.Popen(
        [sys.executable, "-m", "scheduler.scheduler_app"],
        cwd=str(ROOT),
        stdout=open(ROOT / "scheduler.log", "a", encoding="utf-8", buffering=1),
        stderr=subprocess.STDOUT,
    )


def _stop(child: subprocess.Popen) -> None:
    child.terminate()
    try:
        child.wait(timeout=30)
    except subprocess.TimeoutExpired:
        logger.warning("child %s ignored terminate, killing", child.pid)
        child.kill()
        child.wait(timeout=30)


def run() -> int:
    if _already_running():
        logger.error("another supervisor is already running (%s) - refusing to start a second, "
                     "which would double-fire every job", LOCK_PATH.read_text(encoding="utf-8").strip())
        return 1
    LOCK_PATH.write_text(str(os.getpid()), encoding="utf-8")
    _kill_orphan_scheduler()

    backoff = BACKOFF_START_SECONDS
    child = None
    spawned_at = 0.0
    resumed_at = 0.0
    try:
        while True:
            if child is None or child.poll() is not None:
                if child is not None:
                    logger.warning("scheduler exited with code %s - restarting in %ds",
                                   child.returncode, backoff)
                    time.sleep(backoff)
                    backoff = min(backoff * 2, BACKOFF_MAX_SECONDS)
                # A restart must not inherit the dead process's liveness file,
                # or the staleness check fires immediately against the new child.
                LIVENESS_PATH.unlink(missing_ok=True)
                child = _spawn()
                spawned_at = time.time()
                logger.info("scheduler started, pid %s", child.pid)

            slept_from = time.time()
            time.sleep(POLL_SECONDS)
            gap = measure_sleep_gap(slept_from, POLL_SECONDS)
            if gap:
                # The child corrects its own report when it wakes, but this
                # process suspended too and both sleeps expire at the resume.
                # Which of us gets there first is a coin flip, and if the read
                # wins, the report still on disk is the one written before the
                # lid closed - no fresh ping, no suspend record, unshifted job
                # baselines. Judging a healthy child on that is precisely how a
                # 100-minute battery suspend killed a working tier1_fixtures run.
                resumed_at = time.time()
                # The startup grace was not spent running either.
                spawned_at += gap
                logger.warning("the machine was away for %.0f min - not judging the "
                               "scheduler for the next %ds", gap / 60, SUSPEND_GRACE_SECONDS)

            if resumed_at and time.time() - resumed_at < SUSPEND_GRACE_SECONDS:
                # Everything readable in this window is stale by construction,
                # so skip the missing-file branch as well as the verdict.
                continue

            state = read_state()
            if state is None:
                # Nothing written yet. Allow for a slow start - importing every
                # provider adapter and sklearn takes real time - but do not wait
                # forever, or a child that dies before its first write is never
                # noticed.
                if time.time() - spawned_at > STARTUP_GRACE_SECONDS:
                    logger.error("no liveness file %.0f min after start - restarting pid %s",
                                 (time.time() - spawned_at) / 60, child.pid)
                    _stop(child)
                    child = None
                continue

            reason = verdict(state)
            if reason is not None:
                logger.error("restarting pid %s: %s", child.pid, reason)
                _stop(child)
                child = None
                continue

            # A child that is reporting healthy is healthy, so stop penalising
            # it for an earlier crash.
            backoff = BACKOFF_START_SECONDS
    except KeyboardInterrupt:
        logger.info("supervisor interrupted - stopping scheduler")
        if child is not None:
            _stop(child)
        return 0
    finally:
        if LOCK_PATH.exists() and LOCK_PATH.read_text(encoding="utf-8").strip() == str(os.getpid()):
            LOCK_PATH.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(run())
