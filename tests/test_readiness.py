"""Readiness, and the two ways conflating it with liveness breaks.

Report ready too early and a load balancer sends the first visitor a
70-second response. Gate LIVENESS on the same signal and an orchestrator
restarts the process for still warming up, which restarts the warm-up - a loop
that never converges.
"""

import threading
import time

from app import readiness


def setup_function():
    readiness.reset()


def test_nothing_registered_is_ready():
    """A process with no warm-up work has nothing to wait for."""
    assert readiness.snapshot()["ready"] is True


def test_a_pending_task_holds_readiness_back():
    gate = threading.Event()
    readiness.run_in_background("slow", gate.wait)

    # Give the thread a moment to register as running.
    time.sleep(0.05)
    state = readiness.snapshot()
    assert state["ready"] is False
    assert state["pending"] == ["slow"]

    gate.set()
    assert readiness.wait(timeout=5) is True


def test_readiness_flips_once_the_work_finishes():
    readiness.run_in_background("quick", lambda: None)
    assert readiness.wait(timeout=5) is True

    state = readiness.snapshot()
    assert state["pending"] == []
    assert state["tasks"]["quick"]["seconds"] is not None


def test_a_failed_warm_up_is_still_ready_but_degraded():
    """A cold cache makes a page slow. Refusing traffic forever over a slow page
    is a worse outcome than the slow page, and it would never self-resolve."""
    def boom():
        raise RuntimeError("cache build failed")

    readiness.run_in_background("broken", boom)
    assert readiness.wait(timeout=5) is True

    state = readiness.snapshot()
    assert state["ready"] is True
    assert state["degraded"] == ["broken"]
    assert "RuntimeError" in state["tasks"]["broken"]["error"]


def test_one_failure_does_not_hide_another_task_still_running():
    gate = threading.Event()
    readiness.run_in_background("broken", lambda: (_ for _ in ()).throw(RuntimeError("x")))
    readiness.run_in_background("slow", gate.wait)

    time.sleep(0.05)
    assert readiness.snapshot()["ready"] is False

    gate.set()
    assert readiness.wait(timeout=5) is True


def test_wait_reports_false_when_it_times_out():
    gate = threading.Event()
    readiness.run_in_background("slow", gate.wait)
    try:
        assert readiness.wait(timeout=0.2) is False
    finally:
        gate.set()


class TestEndpoints:
    """The contract a load balancer actually reads: the status code."""

    def _client(self):
        from app.main import create_app

        app = create_app()
        app.config["TESTING"] = True
        return app.test_client()

    def test_ready_returns_503_while_warming(self):
        from app.main import create_app

        app = create_app()          # registers the real warm-ups
        app.config["TESTING"] = True
        readiness.reset()           # then replace them with one we control
        gate = threading.Event()
        readiness.run_in_background("slow", gate.wait)
        time.sleep(0.05)

        with app.test_client() as client:
            assert client.get("/api/v1/ready").status_code == 503
        gate.set()

    def test_health_stays_200_while_warming(self):
        """Liveness must NOT wait on the warm-up.

        If it did, an orchestrator would restart the process partway through
        building the cache, and the next process would start building it again.
        """
        from app.main import create_app

        app = create_app()
        app.config["TESTING"] = True
        readiness.reset()
        gate = threading.Event()
        readiness.run_in_background("slow", gate.wait)
        time.sleep(0.05)

        with app.test_client() as client:
            assert client.get("/api/v1/health").status_code == 200
            assert client.get("/api/v1/ready").status_code == 503
        gate.set()

    def test_ready_returns_200_once_warm(self):
        client = self._client()
        assert readiness.wait(timeout=300) is True
        response = client.get("/api/v1/ready")
        assert response.status_code == 200
        assert response.get_json()["ready"] is True


def test_the_container_healthcheck_uses_readiness_not_liveness():
    """Pinned because it is the line that decides whether a deploy waits.

    Pointing the check at /health would mark the container healthy while
    /features still takes 70 seconds.
    """
    from pathlib import Path

    dockerfile = Path(__file__).resolve().parent.parent / "Dockerfile"
    text = dockerfile.read_text(encoding="utf-8")
    healthcheck = [line for line in text.splitlines() if "curl" in line and "api/v1" in line]
    assert healthcheck, "no HEALTHCHECK curl line found"
    assert "/api/v1/ready" in healthcheck[0], healthcheck[0]
