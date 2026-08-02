"""Keeps the scheduler running without anyone watching it.

This exists because the scheduler died once and nothing noticed for roughly
eight and a half hours - no fixtures, odds, results or research ingested in that
window. It had been started as a plain background process, so when the shell
that owned it went away, so did it.

Two distinct failures have to be covered, and only one of them is "the process
exited":

  crashed / killed   the child returns an exit code -> relaunch
  HUNG               the child never returns at all -> the heartbeat goes
                     stale, so kill it and relaunch

The second is why liveness is a file written by a SCHEDULED JOB rather than a
ping from the child's main thread. Jobs run on a single-thread executor, so one
job blocking on a socket stops every other job while the main thread keeps
sleeping contentedly. A main-thread ping would report "alive" straight through
the outage that matters most.

Run it detached:

    python -m scheduler.supervisor

There is one thing this deliberately does not do: survive a reboot. That needs
an entry the operating system owns, and by instruction this stays in code. While
the machine is up, the platform heals itself; after a cold boot it stays down
until something starts this module.
"""

import logging
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scheduler.scheduler_app import HEARTBEAT_INTERVAL_MINUTES, HEARTBEAT_PATH

ROOT = Path(__file__).resolve().parent.parent
LOCK_PATH = ROOT / "scheduler.supervisor.lock"

# Generous on purpose. job_generate_predictions took 4.5 minutes over 367
# fixtures and the match table has since grown from 85k rows to 240k, so a slow
# cycle is normal and killing a job that is merely working hard would be worse
# than the hang it is meant to catch. The heartbeat itself fires every 2 minutes,
# so this is ~22 missed beats before anything is done.
STALE_AFTER_SECONDS = 45 * 60

# Backoff between relaunches, so a child that dies instantly on a bad import
# cannot spin the CPU. Caps rather than growing forever - the failure may be a
# transient locked database, and giving up entirely is not an option.
BACKOFF_START_SECONDS = 5
BACKOFF_MAX_SECONDS = 300

POLL_SECONDS = 30

# Handlers are attached to THIS logger rather than through logging.basicConfig.
# basicConfig does nothing when the root logger already has handlers, and
# importing scheduler_app above runs its own basicConfig first - so the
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


def _heartbeat_age() -> float | None:
    """Seconds since the child last drained its job queue, or None if never."""
    try:
        return time.time() - float(HEARTBEAT_PATH.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _spawn() -> subprocess.Popen:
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

    backoff = BACKOFF_START_SECONDS
    child = None
    try:
        while True:
            if child is None or child.poll() is not None:
                if child is not None:
                    logger.warning("scheduler exited with code %s - restarting in %ds",
                                   child.returncode, backoff)
                    time.sleep(backoff)
                    backoff = min(backoff * 2, BACKOFF_MAX_SECONDS)
                # A restart must not inherit the dead process's heartbeat, or the
                # staleness check fires immediately against the new child.
                HEARTBEAT_PATH.unlink(missing_ok=True)
                child = _spawn()
                logger.info("scheduler started, pid %s", child.pid)

            time.sleep(POLL_SECONDS)

            age = _heartbeat_age()
            if age is None:
                # No beat yet. Allow one full interval plus slack for startup,
                # which imports every provider adapter.
                continue
            if age > STALE_AFTER_SECONDS:
                logger.error("no heartbeat for %.0f min (limit %.0f) - job queue is stuck, "
                             "restarting pid %s", age / 60, STALE_AFTER_SECONDS / 60, child.pid)
                _stop(child)
                child = None
                continue
            # A child that is beating is healthy, so stop penalising it for an
            # earlier crash.
            if age < HEARTBEAT_INTERVAL_MINUTES * 60 * 2:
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
