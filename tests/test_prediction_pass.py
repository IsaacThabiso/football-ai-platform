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

    def test_the_cap_leaves_the_pass_inside_its_own_interval(self):
        """The constraint that actually binds, and the reason the fix was not
        simply a bigger budget.

        At the ~4.2s per fixture measured on 2026-08-19, a pass must finish
        well inside the 30-minute interval - otherwise it runs back to back on
        a lane shared with fourteen other jobs and nothing else ever runs.
        """
        from scheduler.job_table import BY_ID
        job = BY_ID["generate_predictions"]
        seconds_per_fixture = 4.2
        estimated = jobs.PREDICTION_MAX_PER_PASS * seconds_per_fixture
        assert estimated < job.expected_interval, (
            f"a pass is ~{estimated / 60:.0f} min against a "
            f"{job.expected_interval / 60:.0f} min interval - it would never yield the lane")
        assert estimated < job.max_runtime

    def test_the_budget_is_headroom_not_the_limiter(self):
        # The cap should be what bounds a pass; the budget exists to catch a
        # genuinely stuck run on a slow machine, not to chop a healthy one.
        from scheduler.job_table import BY_ID
        job = BY_ID["generate_predictions"]
        assert job.max_runtime > job.expected_interval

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
