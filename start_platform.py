"""Start the whole background platform, detached, in one command.

    python start_platform.py            # start it
    python start_platform.py --status   # report what is running, change nothing
    python start_platform.py --stop     # stop the watchdog and supervisor

Four processes, each kept alive by the one above it:

    watchdog  ->  supervisor  ->  scheduler (27 jobs)
              ->  web (waitress)

Only the watchdog is started here; it starts the other two. Starting them
separately by hand is what left the platform with a supervisor nobody was
watching, and then with a website nobody was watching - the site ran only while
a terminal stayed open, and every page returned connection-refused the moment
that session ended.

Detached on purpose. These were previously started as ordinary background
processes owned by whichever shell launched them, so closing that shell took the
platform down with it - which is how an outage went unnoticed for 8.5 hours.

This still does not survive a reboot: nothing on the machine starts the watchdog
after a cold boot. Run this after logging in, or ask for a Windows scheduled task
to close that last gap.
"""

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from scheduler.liveness import read_state, verdict  # noqa: E402
from scheduler.supervisor import LOCK_PATH, _pid_alive  # noqa: E402
from scheduler.watchdog import WATCHDOG_LOCK_PATH as WATCHDOG_LOCK  # noqa: E402
from scheduler.watchdog import WEB_HEALTH_URL, WEB_LOCK_PATH, web_is_healthy  # noqa: E402


def _pid_from(path: Path) -> int | None:
    try:
        pid = int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    return pid if _pid_alive(pid) else None


def status() -> dict:
    state = read_state()
    running = (state or {}).get("running") or {}
    return {
        "watchdog_pid": _pid_from(WATCHDOG_LOCK),
        "supervisor_pid": _pid_from(LOCK_PATH),
        "scheduler_liveness": "no report yet" if state is None else (verdict(state) or "healthy"),
        "jobs_running": ", ".join(running) or "none",
        "web_pid": _pid_from(WEB_LOCK_PATH),
        # Health, not pid: a web process can be up and serving 500s.
        "web_health": "healthy" if web_is_healthy() else "NOT SERVING",
        "web_url": WEB_HEALTH_URL.replace("/api/v1/health", "/"),
    }


def _print_status() -> None:
    for key, value in status().items():
        print(f"  {key:20} {value}")


def start() -> int:
    if _pid_from(WATCHDOG_LOCK) is not None:
        print("watchdog is already running - nothing to do")
        _print_status()
        return 0

    creationflags = 0
    if sys.platform == "win32":
        # Detach from this console so closing the terminal does not take the
        # platform with it. This is the specific failure being designed out.
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS

    child = subprocess.Popen(
        [sys.executable, "-m", "scheduler.watchdog"],
        cwd=str(ROOT),
        stdout=open(ROOT / "watchdog.log", "a", encoding="utf-8", buffering=1),
        stderr=subprocess.STDOUT,
        creationflags=creationflags,
    )
    # The watchdog writes its own lock file - this only reports the pid it was
    # handed, so the two never disagree about who is running.
    print(f"watchdog started, pid {child.pid}")

    # The chain takes a moment: the watchdog spawns the supervisor, which spawns
    # the scheduler, which imports every provider adapter plus sklearn. The web
    # server comes up alongside and warms its provenance cache.
    print("waiting for the chain to come up...")
    for _ in range(36):
        time.sleep(5)
        if read_state() is not None and web_is_healthy():
            break
    _print_status()
    return 0


def stop() -> int:
    stopped = []
    # Watchdog first, so it does not restart the others as they are being
    # stopped underneath it.
    for name, path in (("watchdog", WATCHDOG_LOCK), ("supervisor", LOCK_PATH), ("web", WEB_LOCK_PATH)):
        pid = _pid_from(path)
        if pid is None:
            continue
        try:
            # The supervisor stops its own scheduler on the way out; the
            # watchdog deliberately does not stop the supervisor, so both are
            # signalled here and in this order.
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"] if sys.platform == "win32"
                           else ["kill", str(pid)], capture_output=True)
            stopped.append(f"{name} ({pid})")
        except OSError as exc:
            print(f"could not stop {name} ({pid}): {exc}")
    WATCHDOG_LOCK.unlink(missing_ok=True)
    print("stopped: " + (", ".join(stopped) if stopped else "nothing was running"))
    return 0


if __name__ == "__main__":
    if "--status" in sys.argv:
        _print_status()
        raise SystemExit(0)
    if "--stop" in sys.argv:
        raise SystemExit(stop())
    raise SystemExit(start())
