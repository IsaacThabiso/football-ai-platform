"""Whether this process is warm enough to be sent traffic.

LIVENESS and READINESS are different questions and this module exists because
conflating them breaks in both directions.

  Liveness  - is the process alive and is its database reachable? If no, restart
              it. `/api/v1/health` answers this and must stay cheap and true from
              the first moment the process accepts connections.

  Readiness - can it serve a request in a reasonable time? Two pages depend on
              aggregates that take 70 seconds to compute cold (`/features`) and
              17 seconds (`/leagues`), and those were warmed on a background
              thread while the process was already accepting traffic. A load
              balancer routing to it in that window gets a 70-second first
              response, which most will time out and some will interpret as a
              failed deploy.

Readiness must never be used as the liveness probe. A warm-up that takes two
minutes would look like two minutes of failure, and an orchestrator would
restart the process - which restarts the warm-up, forever.

A warm-up that FAILS still counts as done. The cache is then cold and the page
is slow, but the process is serviceable, and refusing traffic forever over a
slow page would be a worse outcome than the slow page. Only work still in
progress holds readiness back.
"""

import logging
import threading
import time

logger = logging.getLogger(__name__)

_lock = threading.Lock()

# name -> {"done": bool, "seconds": float | None, "error": str | None}
_tasks: dict[str, dict] = {}


def reset() -> None:
    """Forget all registered tasks. For tests, and for a re-created app."""
    with _lock:
        _tasks.clear()


def run_in_background(name: str, work) -> threading.Thread:
    """Register `name` as pending and run `work()` off the request path.

    The thread is a daemon so it can never keep a shutting-down process alive:
    a cache warm-up is not worth delaying a restart for.
    """
    with _lock:
        _tasks[name] = {"done": False, "seconds": None, "error": None}

    def run():
        started = time.monotonic()
        error = None
        try:
            work()
        except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
            error = f"{type(exc).__name__}: {exc}"
            logger.exception("readiness: warm-up %r failed - serving cold", name)
        finally:
            elapsed = time.monotonic() - started
            with _lock:
                # done=True even on failure: see the module docstring. The error
                # is kept so /ready can report it rather than silently claiming
                # a healthy warm start.
                _tasks[name] = {"done": True, "seconds": round(elapsed, 1), "error": error}
            if error is None:
                logger.info("readiness: %s warm in %.1fs", name, elapsed)

    thread = threading.Thread(target=run, daemon=True, name=f"warm-{name}")
    thread.start()
    return thread


def snapshot() -> dict:
    with _lock:
        tasks = {name: dict(state) for name, state in _tasks.items()}
    pending = sorted(name for name, state in tasks.items() if not state["done"])
    return {
        "ready": not pending,
        "pending": pending,
        "tasks": tasks,
        # Named separately from `ready`: a process that warmed with errors IS
        # ready, and hiding that would make a cold cache look like a warm one.
        "degraded": sorted(name for name, state in tasks.items() if state["error"]),
    }


def wait(timeout: float | None = None) -> bool:
    """Block until every registered task is done. Returns readiness."""
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        if snapshot()["ready"]:
            return True
        if deadline is not None and time.monotonic() >= deadline:
            return False
        time.sleep(0.05)
