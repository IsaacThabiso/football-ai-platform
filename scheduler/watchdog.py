"""Restarts the supervisor if it dies. One level up from what the supervisor does.

The supervisor keeps the scheduler alive, but nothing kept the SUPERVISOR alive,
and that gap is not theoretical: on 2026-08-03 the supervisor's last log line was
16:09, the scheduler's last was 18:18, and by 21:35 there was no Python process
on the machine at all. Every self-healing property of the platform was gated
behind one unwatched process, so the platform had a single point of failure whose
whole job was to remove single points of failure.

The relationship here is exactly the one the supervisor has with the scheduler,
so the mechanism is the same and deliberately simpler: the supervisor already
publishes its pid in scheduler.supervisor.lock and already ships a working
liveness check for it, so this reuses both rather than inventing a second
protocol. There is no heartbeat: the supervisor's own loop is a sleep and a file
read, with nothing in it that can block, so "the process exists" is a sufficient
health signal for it. The subtle failures all live further down, and the
supervisor is already watching for those.

    python -m scheduler.watchdog

Be straight about what this does not fix: nothing starts the watchdog. After a
reboot, or after the terminal that owns it closes, the platform stays down until
someone runs start_platform.py. Closing that last gap needs an entry the
operating system owns - a Windows scheduled task at logon - which is a
deliberate choice not taken here.
"""

import logging
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scheduler.supervisor import LOCK_PATH, _pid_alive

ROOT = Path(__file__).resolve().parent.parent

# The watchdog publishes its own pid the same way the supervisor does, so
# start_platform.py can report on it and a second watchdog refuses to start.
# Two watchdogs would race to spawn supervisors, and two supervisors double-fire
# every job - the failure scheduler_app.py's docstring warns about, reached by a
# different route.
WATCHDOG_LOCK_PATH = ROOT / "watchdog.lock"

POLL_SECONDS = 30

# The supervisor writes its lock file as its first act, but only after importing
# scheduler.liveness and starting up. Allow for that before concluding it failed.
STARTUP_GRACE_SECONDS = 60

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    _formatter = logging.Formatter("%(asctime)s %(levelname)s watchdog: %(message)s")
    for _handler in (logging.FileHandler(ROOT / "watchdog.log", encoding="utf-8"),
                     logging.StreamHandler()):
        _handler.setFormatter(_formatter)
        logger.addHandler(_handler)


def supervisor_pid() -> int | None:
    """The pid in the lock file, if that process is still alive."""
    try:
        pid = int(LOCK_PATH.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    return pid if _pid_alive(pid) else None


def spawn_supervisor() -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-m", "scheduler.supervisor"],
        cwd=str(ROOT),
        stdout=open(ROOT / "supervisor.log", "a", encoding="utf-8", buffering=1),
        stderr=subprocess.STDOUT,
    )


def _already_running() -> bool:
    try:
        pid = int(WATCHDOG_LOCK_PATH.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return False
    return pid != os.getpid() and _pid_alive(pid)


def run() -> int:
    if _already_running():
        logger.error("another watchdog is already running (%s) - refusing to start a second",
                     WATCHDOG_LOCK_PATH.read_text(encoding="utf-8").strip())
        return 1
    WATCHDOG_LOCK_PATH.write_text(str(os.getpid()), encoding="utf-8")
    logger.info("watchdog started, pid %s", os.getpid())

    child: subprocess.Popen | None = None
    try:
        while True:
            if supervisor_pid() is None:
                # Either it never started, or it died. A supervisor started by
                # someone else counts too - the lock file is the shared truth,
                # so this will not spawn a second one alongside a healthy one.
                if child is not None:
                    logger.error("supervisor is gone (last spawn pid %s, exit %s) - restarting",
                                 child.pid, child.poll())
                else:
                    logger.info("no supervisor running - starting one")
                child = spawn_supervisor()
                time.sleep(STARTUP_GRACE_SECONDS)
            time.sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        # The supervisor is left running on purpose: it has its own lifecycle
        # and stopping the watchdog is not a request to stop the platform.
        logger.info("watchdog interrupted - leaving the supervisor running")
        return 0
    finally:
        if WATCHDOG_LOCK_PATH.exists() and \
                WATCHDOG_LOCK_PATH.read_text(encoding="utf-8").strip() == str(os.getpid()):
            WATCHDOG_LOCK_PATH.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(run())
