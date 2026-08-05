"""Keeps the supervisor AND the website alive. The top of the process tree.

The supervisor keeps the scheduler alive, but nothing kept the SUPERVISOR alive,
and that gap is not theoretical: on 2026-08-03 the supervisor's last log line was
16:09, the scheduler's last was 18:18, and by 21:35 there was no Python process
on the machine at all. Every self-healing property of the platform was gated
behind one unwatched process, so the platform had a single point of failure whose
whole job was to remove single points of failure.

The website then repeated the same failure one tier over. All of that supervision
covered the background work and none of it covered Flask, so the site ran only
while somebody kept a terminal open - and when that session ended, every page
returned connection-refused with nothing to notice or care. Hence two children
here rather than one.

They are watched DIFFERENTLY, on purpose:

  supervisor   by pid. Its loop is a sleep and a file read with nothing in it
               that can block, so "the process exists" is sufficient. The subtle
               failures live further down and it is already watching for those.

  web          by HTTP. A Flask process can be perfectly alive while every page
               500s on a locked or missing database - /api/v1/health touches the
               database precisely so that this check means "can serve" rather
               than "replied". This is the same distinction scheduler/liveness.py
               draws between the process being up and the queue draining.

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
import urllib.error
import urllib.request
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

# Web tier. Checked over HTTP rather than by pid, because a Flask process that
# is alive but cannot reach the database serves 500s on every page while its pid
# looks perfectly healthy.
WEB_LOCK_PATH = ROOT / "web.lock"
# Derived from the same port the server binds, so a host that injects PORT does
# not leave the watchdog health-checking 8000 while the site listens elsewhere -
# which would look like a permanently unhealthy web tier and restart it forever.
# Always 127.0.0.1 regardless of WEB_HOST: this is a loopback check from inside
# the same container, not a public probe.
_WEB_PORT = os.environ.get("PORT") or os.environ.get("WEB_PORT") or "8000"
WEB_HEALTH_URL = os.environ.get("WEB_HEALTH_URL", f"http://127.0.0.1:{_WEB_PORT}/api/v1/health")
WEB_HEALTH_TIMEOUT_SECONDS = 10

# Consecutive failed health checks before a restart. One failure is a request
# that lost a race with a slow query or a WAL checkpoint; three across 90
# seconds is a server that is actually down. Restarting on the first blip would
# reproduce the supervisor's old false-positive problem in the web tier.
WEB_FAILURES_BEFORE_RESTART = 3

# Waitress binds the port and imports the whole app, including sklearn, and the
# provenance cache warms on a background thread. Give it room before judging.
WEB_STARTUP_GRACE_SECONDS = 45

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


def web_pid() -> int | None:
    try:
        pid = int(WEB_LOCK_PATH.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    return pid if _pid_alive(pid) else None


def web_is_healthy() -> bool:
    """Whether the site can actually serve a page.

    /api/v1/health runs a real query, so a 200 here means the database is
    reachable too. Any non-200, any timeout, any connection refused counts as
    unhealthy - there is no partial credit for a web server that answers with an
    error.
    """
    try:
        with urllib.request.urlopen(WEB_HEALTH_URL, timeout=WEB_HEALTH_TIMEOUT_SECONDS) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def spawn_web() -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-m", "app.serve"],
        cwd=str(ROOT),
        stdout=open(ROOT / "web.log", "a", encoding="utf-8", buffering=1),
        stderr=subprocess.STDOUT,
    )


def _stop_web(pid: int) -> None:
    """Kill the process holding the port before starting a replacement.

    A web server that is unhealthy but still bound to :8000 would make the new
    one fail instantly on "address already in use", and the watchdog would then
    respawn into that same failure forever.
    """
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
    else:
        os.kill(pid, 15)
    for _ in range(20):
        if not _pid_alive(pid):
            return
        time.sleep(1)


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
    web_child: subprocess.Popen | None = None
    web_failures = 0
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

            # Web tier. Checked by health rather than by pid, so a process that
            # is up but cannot serve is treated as down - which is what a
            # visitor experiences.
            if web_is_healthy():
                if web_failures:
                    logger.info("web recovered after %d failed check(s)", web_failures)
                web_failures = 0
            else:
                web_failures += 1
                running = web_pid()
                logger.warning("web health check failed (%d/%d)%s", web_failures,
                               WEB_FAILURES_BEFORE_RESTART,
                               "" if running else " - no web process is running")
                # A missing process needs no grace period; an unhealthy one gets
                # the benefit of the doubt for a couple of cycles first.
                if running is None or web_failures >= WEB_FAILURES_BEFORE_RESTART:
                    if running is not None:
                        logger.error("stopping unresponsive web process %s", running)
                        _stop_web(running)
                    if web_child is not None:
                        logger.error("web is gone (last spawn pid %s, exit %s) - restarting",
                                     web_child.pid, web_child.poll())
                    else:
                        logger.info("starting the web server")
                    web_child = spawn_web()
                    web_failures = 0
                    time.sleep(WEB_STARTUP_GRACE_SECONDS)

            time.sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        # Both children are left running on purpose: they have their own
        # lifecycles, and stopping the watchdog is not a request to take the
        # platform down. start_platform.py --stop is that request.
        logger.info("watchdog interrupted - leaving the supervisor and web server running")
        return 0
    finally:
        if WATCHDOG_LOCK_PATH.exists() and \
                WATCHDOG_LOCK_PATH.read_text(encoding="utf-8").strip() == str(os.getpid()):
            WATCHDOG_LOCK_PATH.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(run())
