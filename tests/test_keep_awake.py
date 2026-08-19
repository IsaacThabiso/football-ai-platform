"""Keeping the host awake, so the scheduler is not stopped by a quiet night.

Render's free tier spins an instance down after 15 minutes with no INBOUND
request, and the scheduler runs inside the web process (main.py) rather than
beside it. So on that tier a spin-down does not merely make the site slow to
load - it stops ingestion, prediction and settlement until someone visits.

The job under test is the second line of defence behind an external uptime
pinger. It cannot wake an instance that has already gone down, because nothing
inside the container is running at that point; it can only stop a running one
from being considered idle.
"""

import pytest

from scheduler import jobs
from scheduler.job_table import BEAT_LANE, BY_ID


class TestOffRender:
    def test_is_a_no_op_when_not_on_render(self, monkeypatch):
        """The state on the development laptop and in CI, so it must be inert.

        Any network call here would make the whole test suite depend on the
        internet, and would run every ten minutes on a developer machine for no
        reason at all.
        """
        monkeypatch.delenv("RENDER_EXTERNAL_URL", raising=False)

        def explode(*a, **k):  # pragma: no cover - proving it is never reached
            raise AssertionError("made a network call with RENDER_EXTERNAL_URL unset")

        import requests
        monkeypatch.setattr(requests, "get", explode)

        result = jobs.job_keep_awake()
        assert "not on Render" in result

    def test_an_empty_external_url_counts_as_absent(self, monkeypatch):
        # Render injects the variable; a blank one is a misconfiguration, and
        # "".rstrip("/") + path would request a bare relative path and raise.
        monkeypatch.setenv("RENDER_EXTERNAL_URL", "")
        assert "not on Render" in jobs.job_keep_awake()


class _Response:
    def __init__(self, status_code=200):
        self.status_code = status_code

    class _Elapsed:
        @staticmethod
        def total_seconds():
            return 0.4

    elapsed = _Elapsed()


class TestOnRender:
    def _capture(self, monkeypatch, response=None, raises=None):
        calls = {}

        def fake_get(url, **kwargs):
            calls["url"] = url
            calls.update(kwargs)
            if raises is not None:
                raise raises
            return response or _Response()

        import requests
        monkeypatch.setattr(requests, "get", fake_get)
        monkeypatch.setenv("RENDER_EXTERNAL_URL", "https://football-ai.onrender.com")
        return calls

    def test_requests_the_public_url_not_loopback(self, monkeypatch):
        """The single detail that decides whether any of this works.

        A request to 127.0.0.1 never reaches Render's router, so it is not
        inbound traffic: the job would report 200 every ten minutes, the ledger
        would look perfect, and the instance would spin down regardless.
        """
        calls = self._capture(monkeypatch)
        jobs.job_keep_awake()
        assert calls["url"].startswith("https://football-ai.onrender.com")
        assert "127.0.0.1" not in calls["url"]
        assert "localhost" not in calls["url"]

    def test_a_trailing_slash_does_not_double_up(self, monkeypatch):
        calls = self._capture(monkeypatch)
        monkeypatch.setenv("RENDER_EXTERNAL_URL", "https://football-ai.onrender.com/")
        jobs.job_keep_awake()
        assert "//api" not in calls["url"].replace("https://", "")

    def test_the_request_is_bounded_by_a_timeout(self, monkeypatch):
        # It shares the beat lane. An unbounded ping would delay the heartbeat
        # that proves the executor is draining.
        calls = self._capture(monkeypatch)
        jobs.job_keep_awake()
        assert calls["timeout"] == jobs.KEEP_AWAKE_TIMEOUT_SECONDS

    def test_reports_the_status_code_into_the_ledger(self, monkeypatch):
        self._capture(monkeypatch, response=_Response(200))
        assert "200" in jobs.job_keep_awake()

    def test_a_failed_ping_does_not_fail_the_job(self, monkeypatch):
        """The instance either stayed up or it did not.

        Raising would write a red row in job_runs and fire _on_job_error,
        implying a platform fault where there is only a lost packet.
        """
        import requests
        self._capture(monkeypatch, raises=requests.ConnectionError("no route"))
        result = jobs.job_keep_awake()
        assert "ConnectionError" in result


class TestScheduling:
    def test_the_interval_fits_inside_the_spin_down_window(self):
        # Render spins down after 15 minutes of silence. A ten-minute cadence
        # survives one late run; anything at or above 15 races the deadline.
        assert jobs.KEEP_AWAKE_INTERVAL_MINUTES < 15
        assert jobs.KEEP_AWAKE_INTERVAL_MINUTES * 60 * 1.5 <= 15 * 60

    def test_it_runs_on_the_beat_lane(self):
        """Not the default lane, and this is the whole point.

        Render spins down on absence of inbound HTTP, not absence of CPU - so an
        instance twenty minutes into a fixture sweep with no visitors still goes
        down. Queued behind that sweep, the ping would be dropped exactly when it
        was the only thing holding the platform up.
        """
        assert BY_ID["keep_awake"].lane == BEAT_LANE

    def test_a_missed_ping_is_not_caught_up(self):
        # The next one is ten minutes away and asks the same question; replaying
        # a stale one at startup just adds a request nobody needed.
        assert BY_ID["keep_awake"].catch_up is False

    def test_it_is_declared_in_the_job_table(self):
        # CLAUDE.md: everything the scheduler runs is declared once, here - so
        # run_job.py, the admin trigger route and the freshness check all see it.
        assert "keep_awake" in BY_ID
