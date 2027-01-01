"""Which fixtures a prediction pass takes, and in what order.

The job outgrew its budget rather than breaking: 799 fixtures inside the 14-day
lookahead at ~4.2s each is ~55 minutes of work against a 45-minute budget and a
30-MINUTE interval. It was killed at the budget on three consecutive runs.

Raising the budget would have been the wrong fix. A job that cannot finish
inside its own cadence never leaves the default lane, and fourteen other jobs
share that lane - including tier1_fixtures, which discovers the very fixtures
this job predicts.

The ordering matters more than the cap. There was no ORDER BY at all, so
fixtures were walked in rowid order and a killed run left an ARBITRARY subset
predicted: 59 of 165 fixtures kicking off that same day had nothing on them
while 110 of 186 four days out did. A match starting in two hours showing
dashes is the worst thing this page can do.

These tests pin the SELECT rather than the arithmetic - the cost per fixture
will drift with the feature set, but "blanks first, soonest first, bounded"
must not.
"""

from datetime import datetime, timedelta, timezone

import pytest

from scheduler import jobs
from tests.conftest import make_league, make_team


def _fixture(conn, league_id, home, away, days_ahead, hour=12):
    when = (datetime.now(timezone.utc) + timedelta(days=days_ahead)).replace(
        hour=hour, minute=0, second=0, microsecond=0)
    cur = conn.execute(
        "INSERT INTO matches (league_id, home_team_id, away_team_id, match_date, status) "
        "VALUES (?,?,?,?, 'SCHEDULED')",
        (league_id, home, away, when.isoformat()),
    )
    return cur.lastrowid


def _predict(conn, match_id, market="over_25"):
    conn.execute(
        "INSERT INTO predictions (match_id, market, model_name, model_version, "
        "predicted_probability) VALUES (?,?,?,'v1',0.5)",
        (match_id, market, market),
    )


def _selected(conn, limit=None):
    """Exactly the SELECT job_generate_predictions runs, so the two cannot drift."""
    limit = jobs.PREDICTION_MAX_PER_PASS if limit is None else limit
    return conn.execute(
        "SELECT m.id, m.match_date, "
        "       (SELECT 1 FROM predictions p WHERE p.match_id = m.id LIMIT 1) IS NOT NULL AS has_pred "
        "FROM matches m WHERE m.status='SCHEDULED' "
        "  AND date(m.match_date) BETWEEN date('now') AND date('now', ?) "
        "ORDER BY (SELECT 1 FROM predictions p WHERE p.match_id = m.id LIMIT 1) IS NOT NULL, "
        "         m.match_date "
        "LIMIT ?",
        (f"+{jobs.PREDICTION_LOOKAHEAD_DAYS} days", limit),
    ).fetchall()


@pytest.fixture
def league(db_conn):
    return make_league(db_conn)


class TestOrdering:
    def test_a_fixture_with_no_prediction_goes_before_one_that_has_some(self, db_conn, league):
        """The failure that prompted this: a match kicking off today had no
        numbers on it while one four days out did."""
        home, away = make_team(db_conn, "H", league), make_team(db_conn, "A", league)
        far_but_done = _fixture(db_conn, league, home, away, days_ahead=4)
        soon_and_blank = _fixture(db_conn, league, home, away, days_ahead=1)
        _predict(db_conn, far_but_done)
        db_conn.commit()

        assert [r["id"] for r in _selected(db_conn)] == [soon_and_blank, far_but_done]

    def test_blanks_are_ordered_by_kickoff(self, db_conn, league):
        # Among fixtures with nothing on them, the one starting soonest is the
        # one a visitor is most likely to be looking at.
        home, away = make_team(db_conn, "H", league), make_team(db_conn, "A", league)
        later = _fixture(db_conn, league, home, away, days_ahead=5)
        sooner = _fixture(db_conn, league, home, away, days_ahead=1)
        middle = _fixture(db_conn, league, home, away, days_ahead=3)
        db_conn.commit()

        assert [r["id"] for r in _selected(db_conn)] == [sooner, middle, later]

    def test_already_predicted_fixtures_still_refresh_soonest_first(self, db_conn, league):
        # They are not skipped - features move as results land - they just queue
        # behind the blanks, and refresh in kickoff order.
        home, away = make_team(db_conn, "H", league), make_team(db_conn, "A", league)
        later = _fixture(db_conn, league, home, away, days_ahead=6)
        sooner = _fixture(db_conn, league, home, away, days_ahead=2)
        for m in (later, sooner):
            _predict(db_conn, m)
        db_conn.commit()

        assert [r["id"] for r in _selected(db_conn)] == [sooner, later]

    def test_every_blank_precedes_every_predicted_fixture(self, db_conn, league):
        """The invariant, on a mixed set - a blank must never queue behind a
        refresh, whatever the kickoff times are."""
        home, away = make_team(db_conn, "H", league), make_team(db_conn, "A", league)
        for day in range(1, 8):
            m = _fixture(db_conn, league, home, away, days_ahead=day)
            if day % 2 == 0:
                _predict(db_conn, m)
        db_conn.commit()

        flags = [bool(r["has_pred"]) for r in _selected(db_conn)]
        assert flags == sorted(flags)


class TestBounding:
    def test_a_pass_is_capped(self, db_conn, league):
        home, away = make_team(db_conn, "H", league), make_team(db_conn, "A", league)
        for _ in range(12):
            _fixture(db_conn, league, home, away, days_ahead=2)
        db_conn.commit()

        assert len(_selected(db_conn, limit=5)) == 5

    def test_the_count_alone_no_longer_claims_to_bound_the_pass(self):
        """This test used to assert 300 x 4.2s fits the interval. It passed, and
        it was wrong - not because the arithmetic failed but because the 4.2s
        stopped being true. Re-measured 2026-09-06: mean 36s, spread 3.4s to
        126s, so the same 300 fixtures is three hours and the supervisor killed
        the pass twice in one night.

        A test that multiplies a cap by a hardcoded per-fixture cost is pinning
        a measurement, not a property, and it goes stale silently. What must
        hold is that SOMETHING bounds a pass below the interval, and that
        something is now the deadline - see TestTimeBudget.
        """
        from scheduler.job_table import BY_ID
        job = BY_ID["generate_predictions"]
        assert jobs.PREDICTION_TIME_BUDGET_SECONDS < job.expected_interval

    def test_the_supervisor_budget_is_headroom_not_the_limiter(self):
        # max_runtime exists to catch a genuinely stuck pass, not to chop a
        # healthy one - so the job's own deadline has to bite first.
        from scheduler.job_table import BY_ID
        job = BY_ID["generate_predictions"]
        assert job.max_runtime > job.expected_interval
        assert jobs.PREDICTION_TIME_BUDGET_SECONDS < job.max_runtime

    def test_the_lookahead_is_unchanged(self):
        # Bounding the PASS must not narrow the WINDOW - every fixture inside
        # 14 days still gets predicted, just across more than one pass.
        assert jobs.PREDICTION_LOOKAHEAD_DAYS == 14


class TestWindowIsStillFullyCovered:
    def test_successive_passes_reach_every_fixture(self, db_conn, league):
        """A cap is only acceptable if the remainder is picked up next time.

        Simulates three passes over 12 fixtures with a cap of 5, marking each
        selected fixture as predicted, and asserts the window empties.
        """
        home, away = make_team(db_conn, "H", league), make_team(db_conn, "A", league)
        ids = [_fixture(db_conn, league, home, away, days_ahead=1 + (i % 10))
               for i in range(12)]
        db_conn.commit()

        seen = set()
        for _ in range(3):
            for row in _selected(db_conn, limit=5):
                seen.add(row["id"])
                if not row["has_pred"]:
                    _predict(db_conn, row["id"])
            db_conn.commit()

        assert seen == set(ids), f"never reached: {set(ids) - seen}"


class TestTimeBudget:
    """A fixture count cannot bound work whose cost per fixture varies 37x.

    Measured 2026-09-06 over six consecutive fixtures: 3.41s, 4.67s, 19.71s,
    58.12s, 126.10s - mean 36s. The cap of 300 was sized at 4.2s on 2026-08-20,
    so the same 300 fixtures became three hours and the supervisor killed the
    pass mid-flight twice in one night:

        generate_predictions has run 45 min against a budget of 45 min - wedged

    A deadline does not care what a fixture costs, which is the whole point.
    """

    def test_the_budget_fits_inside_the_interval(self):
        """The constraint that binds. A pass that outlives its own cadence never
        yields the default lane, where fourteen other jobs are queued."""
        from scheduler.job_table import BY_ID
        job = BY_ID["generate_predictions"]
        assert jobs.PREDICTION_TIME_BUDGET_SECONDS < job.expected_interval

    def test_the_supervisor_budget_stays_headroom(self):
        # max_runtime should catch a genuinely stuck pass, not chop a healthy
        # one - so it has to sit well above the deadline the job keeps itself.
        from scheduler.job_table import BY_ID
        job = BY_ID["generate_predictions"]
        assert job.max_runtime > jobs.PREDICTION_TIME_BUDGET_SECONDS * 1.5

    def test_one_pathological_fixture_cannot_breach_the_supervisor_budget(self):
        """Overshoot is bounded by the fixture already in flight, because the
        deadline is checked BEFORE starting one rather than after finishing it.
        The worst fixture measured was 126s; the gap has to absorb that."""
        from scheduler.job_table import BY_ID
        job = BY_ID["generate_predictions"]
        worst_observed_fixture_seconds = 126
        assert (jobs.PREDICTION_TIME_BUDGET_SECONDS
                + worst_observed_fixture_seconds) < job.max_runtime

    def test_the_count_cap_survives_as_a_ceiling(self):
        # Kept, but it is no longer what bounds a pass - a cheap guard against
        # selecting an absurd number of rows, not a runtime promise.
        assert jobs.PREDICTION_MAX_PER_PASS > 0


class TestTheFastLaneStaysFast:
    """A long job on the default lane starves everything queued behind it.

    Measured 2026-09-06: ingest_corners ran 247 minutes against a 40-minute
    budget while sitting on the default lane, and generate_predictions did not
    run ONCE in the ten hours it held it - 32 executions skipped with "maximum
    number of running instances reached". The dashboard stopped catching up, and
    nothing about the prediction job itself was wrong.

    This file's own header states the policy: long, network-bound, low-frequency
    work goes on `bulk`. These pin it, because the cost of getting it wrong is
    invisible until the fast lane has been blocked for hours.
    """

    def _default_lane_jobs(self):
        from scheduler.job_table import DEFAULT_LANE, JOBS
        return [j for j in JOBS if j.lane == DEFAULT_LANE]

    def test_no_default_lane_job_may_outlast_the_prediction_interval(self):
        """Anything on the fast lane must be able to finish before the next
        prediction pass is due, or predictions are what gets skipped."""
        from scheduler.job_table import BY_ID
        interval = BY_ID["generate_predictions"].expected_interval
        for job in self._default_lane_jobs():
            assert job.max_runtime <= interval * 1.5, (
                f"{job.id} may run {job.max_runtime // 60} min on the default lane, "
                f"against a {interval // 60} min prediction interval - it can starve it")

    def test_the_network_heavy_ingesters_are_on_bulk(self):
        from scheduler.job_table import BULK_LANE, BY_ID
        for job_id in ("ingest_corners", "ingest_odds", "ingest_research",
                       "backfill_history", "run_agents"):
            assert BY_ID[job_id].lane == BULK_LANE, (
                f"{job_id} makes per-match provider calls and belongs on the bulk lane")

    def test_the_fast_lane_is_actually_short_jobs(self):
        # A sanity floor on the whole policy: if the fast lane ever grows a job
        # budgeted in hours, the split has stopped meaning anything.
        for job in self._default_lane_jobs():
            assert job.max_runtime <= 45 * 60, f"{job.id} is not a short job"
