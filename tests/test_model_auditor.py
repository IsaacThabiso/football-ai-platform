"""Model auditor: does it notice a model that has stopped working?

The failure being guarded against is quiet - a degraded model keeps producing
confident numbers on the page, and only the settled outcomes show it has stopped
being right.
"""

import pytest

from agents.model_auditor import (
    MAX_AUC_DROP,
    MAX_LIVE_CALIBRATION_ERROR,
    MIN_SETTLED_TO_JUDGE,
    _auc,
)


class TestAuc:
    def test_perfect_separation(self):
        assert _auc([(0.9, 1), (0.8, 1), (0.2, 0), (0.1, 0)]) == pytest.approx(1.0)

    def test_perfectly_inverted(self):
        assert _auc([(0.1, 1), (0.2, 1), (0.8, 0), (0.9, 0)]) == pytest.approx(0.0)

    def test_no_signal_is_a_half(self):
        # Every prediction identical: the model orders nothing.
        assert _auc([(0.5, 1), (0.5, 0), (0.5, 1), (0.5, 0)]) == pytest.approx(0.5)

    def test_ties_are_averaged_not_broken_arbitrarily(self):
        """Positives {0.5, 0.9} against negatives {0.5, 0.1}.

        Four comparisons: 0.5-vs-0.5 is a tie worth 0.5, the other three are
        clean wins, so 3.5/4 = 0.875. Breaking ties by input order would give
        1.0 or 0.75 depending purely on the order rows happened to arrive in.
        """
        assert _auc([(0.5, 1), (0.5, 0), (0.9, 1), (0.1, 0)]) == pytest.approx(0.875)

    def test_tie_result_is_independent_of_row_order(self):
        forward = _auc([(0.5, 1), (0.5, 0), (0.9, 1), (0.1, 0)])
        reversed_ = _auc([(0.1, 0), (0.9, 1), (0.5, 0), (0.5, 1)])
        assert forward == pytest.approx(reversed_)

    def test_single_class_has_no_auc(self):
        assert _auc([(0.9, 1), (0.8, 1)]) is None
        assert _auc([(0.1, 0), (0.2, 0)]) is None

    def test_empty(self):
        assert _auc([]) is None

    def test_matches_a_hand_computed_case(self):
        # 2 positives, 2 negatives; one positive ranked below one negative.
        # Concordant pairs: (0.8>0.3), (0.8>0.4), (0.35>0.3) = 3 of 4.
        assert _auc([(0.8, 1), (0.35, 1), (0.4, 0), (0.3, 0)]) == pytest.approx(0.75)


class TestThresholds:
    def test_live_calibration_matches_the_deployment_gate(self):
        """A model must be held to the same standard live as at deployment.

        If the auditor were more permissive, a model could be blocked at
        training for calibration and yet pass its live audit.
        """
        from models.trainer import MAX_CALIBRATION_ERROR
        assert MAX_LIVE_CALIBRATION_ERROR == MAX_CALIBRATION_ERROR

    def test_sample_floor_is_meaningful(self):
        # Judging drift off a handful of settled predictions would fire
        # constantly on noise.
        assert MIN_SETTLED_TO_JUDGE >= 50

    def test_auc_drop_tolerance_is_not_trivially_small(self):
        # AUC on a few hundred live rows moves by a couple of points from
        # sampling alone; a 0.01 tolerance would report drift every week.
        assert MAX_AUC_DROP >= 0.03


class TestAucStandardError:
    """An AUC without a standard error is a number pretending to be a
    measurement, and acting on one is how a working market gets retired."""

    def test_a_bigger_sample_is_more_precise(self):
        """Judged at a realistic AUC. At exactly 1.0 the estimator returns zero
        for any sample size - perfect separation has no variance to report - so
        a perfect model would make this comparison vacuously equal."""
        from agents.model_auditor import _auc_standard_error
        small = [(0.6, 1)] * 20 + [(0.4, 0)] * 20
        large = [(0.6, 1)] * 200 + [(0.4, 0)] * 200
        assert _auc_standard_error(large, 0.7) < _auc_standard_error(small, 0.7)

    def test_precision_follows_the_rarer_class_not_the_row_count(self):
        """The whole reason a row count was the wrong gate.

        437 rows carrying 22 positives are less informative about ranking than
        156 rows carrying 36 negatives, because every ranking comparison needs
        one of each - so the LARGER sample gets the WIDER interval.
        """
        from agents.model_auditor import _auc_standard_error
        lopsided = [(0.5, 1)] * 22 + [(0.5, 0)] * 415      # 437 rows
        balanced = [(0.5, 1)] * 120 + [(0.5, 0)] * 36      # 156 rows
        assert _auc_standard_error(lopsided, 0.528) > _auc_standard_error(balanced, 0.480)

    def test_a_single_class_has_no_standard_error(self):
        from agents.model_auditor import _auc_standard_error
        assert _auc_standard_error([(0.6, 1), (0.7, 1)], 0.5) is None

    def test_matches_hanley_mcneil_on_a_hand_computed_case(self):
        """AUC 0.8 on 50 positives and 50 negatives. Hanley & McNeil give
        Q1 = A/(2-A) = 0.6667, Q2 = 2A^2/(1+A) = 0.7111, so
        var = (0.16 + 49*(0.6667-0.64) + 49*(0.7111-0.64)) / 2500."""
        import math

        from agents.model_auditor import _auc_standard_error
        pairs = [(0.9, 1)] * 50 + [(0.1, 0)] * 50
        q1, q2 = 0.8 / 1.2, 2 * 0.64 / 1.8
        expected = math.sqrt((0.8 * 0.2 + 49 * (q1 - 0.64) + 49 * (q2 - 0.64)) / 2500)
        assert _auc_standard_error(pairs, 0.8) == pytest.approx(expected)


class TestWorseThanRandomIsEstablishedNotObserved:
    def test_a_point_estimate_below_a_half_is_not_enough(self):
        from agents.model_auditor import _is_worse_than_random
        assert _is_worse_than_random({"live_auc": 0.480, "auc_standard_error": 0.055}) is False

    def test_an_interval_entirely_below_a_half_is(self):
        from agents.model_auditor import _is_worse_than_random
        assert _is_worse_than_random({"live_auc": 0.480, "auc_standard_error": 0.008}) is True

    def test_a_missing_standard_error_never_establishes_it(self):
        from agents.model_auditor import _is_worse_than_random
        assert _is_worse_than_random({"live_auc": 0.10, "auc_standard_error": None}) is False


class TestAutoRetire:
    """The auditor acting on what it finds is what makes the platform a loop
    rather than a chain. Before this, a model could rank matches worse than
    random indefinitely and the only consequence was a log line."""

    def _report(self, live_auc, settled, se=0.025, judgeable=True):
        """A report entry as audit() actually builds one.

        The default standard error is what a balanced market of a few hundred
        settled predictions really produces, so `_report(0.42, 500)` describes a
        model whose whole interval sits below 0.5 - which is the case these
        tests were always about. Pass a larger `se` to describe a sample too
        imprecise to support the claim.
        """
        return {"over_25": {"live_auc": live_auc, "settled": settled, "degraded": True,
                            "judgeable": judgeable, "auc_standard_error": se}}

    def test_retires_a_model_that_is_worse_than_random(self, db_conn):
        from agents import model_auditor
        db_conn.execute("INSERT INTO model_registry (market, roc_auc, is_active) VALUES ('over_25', 0.61, 1)")
        db_conn.commit()

        assert model_auditor.retire_worse_than_random(self._report(0.42, 500), db_conn) == ["over_25"]
        assert db_conn.execute(
            "SELECT is_active FROM model_registry WHERE market='over_25'").fetchone()[0] == 0

    def test_records_why_it_retired(self, db_conn):
        from agents import model_auditor
        db_conn.execute("INSERT INTO model_registry (market, roc_auc, is_active) VALUES ('over_25', 0.61, 1)")
        db_conn.commit()
        model_auditor.retire_worse_than_random(self._report(0.42, 500), db_conn)
        notes = db_conn.execute("SELECT notes FROM model_registry WHERE market='over_25'").fetchone()[0]
        assert "auto-retired" in notes and "0.42" in notes

    def test_leaves_a_merely_weak_model_alone(self, db_conn):
        """0.53 is poor but still better than guessing - retiring it would take
        a working market off the site over a threshold argument."""
        from agents import model_auditor
        db_conn.execute("INSERT INTO model_registry (market, roc_auc, is_active) VALUES ('over_25', 0.61, 1)")
        db_conn.commit()
        assert model_auditor.retire_worse_than_random(self._report(0.53, 500), db_conn) == []
        assert db_conn.execute(
            "SELECT is_active FROM model_registry WHERE market='over_25'").fetchone()[0] == 1

    def test_will_not_retire_on_a_small_sample(self, db_conn):
        """A bad fortnight is not a broken model."""
        from agents import model_auditor
        db_conn.execute("INSERT INTO model_registry (market, roc_auc, is_active) VALUES ('over_25', 0.61, 1)")
        db_conn.commit()
        assert model_auditor.retire_worse_than_random(self._report(0.30, 120), db_conn) == []

    def test_is_idempotent(self, db_conn):
        from agents import model_auditor
        db_conn.execute("INSERT INTO model_registry (market, roc_auc, is_active) VALUES ('over_25', 0.61, 1)")
        db_conn.commit()
        assert model_auditor.retire_worse_than_random(self._report(0.42, 500), db_conn) == ["over_25"]
        assert model_auditor.retire_worse_than_random(self._report(0.42, 500), db_conn) == []

    def test_a_market_with_no_live_auc_is_untouched(self, db_conn):
        from agents import model_auditor
        db_conn.execute("INSERT INTO model_registry (market, roc_auc, is_active) VALUES ('over_25', 0.61, 1)")
        db_conn.commit()
        assert model_auditor.retire_worse_than_random({"over_25": {"live_auc": None, "settled": 500}}, db_conn) == []


class _NonClosing:
    """Delegates everything to the real connection except close()."""

    def __init__(self, conn):
        self._conn = conn

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def close(self):
        pass


class TestAuditIsReadOnlyByDefault:
    """Reading the report must never change what the platform serves.

    /accuracy calls audit() on every page load. A visitor refreshing a page is
    not a decision to take a model off the site - and CLAUDE.md's rule that
    Flask routes are read-only against prediction data applies to model_registry
    for the same reason.
    """

    def _degraded_market(self, db_conn):
        from tests.conftest import make_league, make_match, make_team
        league_id = make_league(db_conn)
        home = make_team(db_conn, "A", league_id)
        away = make_team(db_conn, "B", league_id)
        db_conn.execute("INSERT INTO model_registry (market, roc_auc, is_active) VALUES ('over_25', 0.61, 1)")
        # Deliberately inverted: high probability on the matches that did NOT
        # happen, which is what an AUC below 0.5 means.
        for i in range(260):
            mid = make_match(db_conn, league_id, home, away, f"2026-01-01T{i % 24:02d}:00:00Z",
                             home_score=1, away_score=1)
            db_conn.execute(
                "INSERT INTO predictions (match_id, market, model_name, model_version, "
                "predicted_probability, actual_outcome, settled_at) "
                "VALUES (?,'over_25','over_25','v1',?,?,datetime('now'))",
                (mid, 0.9 if i % 2 else 0.1, 0 if i % 2 else 1))
        db_conn.commit()

    def test_audit_does_not_retire_unless_asked(self, db_conn, monkeypatch):
        from agents import model_auditor
        self._degraded_market(db_conn)
        # audit() owns and closes the connection it opens, so hand it one
        # whose close() is a no-op - otherwise it shuts the shared test
        # fixture underneath the assertions that follow.
        monkeypatch.setattr(model_auditor, "get_connection", lambda: _NonClosing(db_conn))

        result = model_auditor.audit()
        assert result["retired"] == []
        assert db_conn.execute(
            "SELECT is_active FROM model_registry WHERE market='over_25'").fetchone()[0] == 1, \
            "a read-only audit changed what the platform serves"

    def test_audit_retires_when_the_scheduler_asks(self, db_conn, monkeypatch):
        from agents import model_auditor
        self._degraded_market(db_conn)
        monkeypatch.setattr(model_auditor, "get_connection", lambda: _NonClosing(db_conn))

        assert model_auditor.audit(retire=True)["retired"] == ["over_25"]
        assert db_conn.execute(
            "SELECT is_active FROM model_registry WHERE market='over_25'").fetchone()[0] == 0


class TestUnmeasurableIsNotHealthy:
    """A flattering number must never render as a passing one.

    both_10plus ("both teams score 10+") had 495 settled predictions in which
    the event happened ZERO times. AUC is undefined without both classes, every
    other check is trivially satisfied, and the market therefore reported
    "healthy" - while always answering "no" would score 100%. That is the exact
    base-rate trap base_market_model.py's docstring warns about, rendered as a
    pass.
    """

    def _settle(self, db_conn, market, n, positives):
        from tests.conftest import make_league, make_match, make_team
        league_id = make_league(db_conn)
        home = make_team(db_conn, f"H{market}", league_id)
        away = make_team(db_conn, f"A{market}", league_id)
        for i in range(n):
            mid = make_match(db_conn, league_id, home, away, f"2026-01-01T{i % 24:02d}:00:00Z",
                             home_score=1, away_score=1)
            db_conn.execute(
                "INSERT INTO predictions (match_id, market, model_name, model_version, "
                "predicted_probability, actual_outcome, settled_at) "
                "VALUES (?,?,?,?,?,?,datetime('now'))",
                (mid, market, market, "v1", 0.02, 1 if i < positives else 0))
        db_conn.commit()

    def test_an_outcome_that_never_happened_is_unmeasurable(self, db_conn, monkeypatch):
        from agents import model_auditor
        self._settle(db_conn, "both_10plus", 495, positives=0)
        monkeypatch.setattr(model_auditor, "get_connection", lambda: _NonClosing(db_conn))

        entry = model_auditor.audit()["markets"]["both_10plus"]
        assert entry["judgeable"] is False
        assert entry["verdict"] != "healthy"
        assert "never varied" in entry["verdict"]

    def test_a_handful_of_positives_is_unmeasurable(self, db_conn, monkeypatch):
        """team_10plus scored AUC 0.642 on THREE positive cases in 495 - a
        number that moves wildly on one result."""
        from agents import model_auditor
        self._settle(db_conn, "team_10plus", 495, positives=3)
        monkeypatch.setattr(model_auditor, "get_connection", lambda: _NonClosing(db_conn))

        entry = model_auditor.audit()["markets"]["team_10plus"]
        assert entry["judgeable"] is False
        assert "rarer way" in entry["verdict"]

    def test_a_balanced_market_is_still_judged_normally(self, db_conn, monkeypatch):
        from agents import model_auditor
        self._settle(db_conn, "home_win", 400, positives=180)
        monkeypatch.setattr(model_auditor, "get_connection", lambda: _NonClosing(db_conn))

        entry = model_auditor.audit()["markets"]["home_win"]
        assert entry["judgeable"] is True
        assert entry["live_auc"] is not None

    def test_an_unmeasurable_market_is_never_auto_retired(self, db_conn):
        """Retiring on a number that cannot mean anything would take a working
        market off the site for no reason.

        The live_auc here is a real sub-0.5 figure, not None. An earlier version
        of this test passed None, which meant it never reached the judgeable
        gate at all and would have passed even while that gate was ignored -
        and it was ignored. combined_10plus carries TWO positives across 290
        settled predictions, so it clears MIN_SETTLED_TO_RETIRE while its AUC
        moves on a single result.
        """
        from agents import model_auditor
        db_conn.execute("INSERT INTO model_registry (market, roc_auc, is_active) "
                        "VALUES ('both_10plus', 0.61, 1)")
        db_conn.commit()
        report = {"both_10plus": {"live_auc": 0.41, "settled": 495, "judgeable": False,
                                  "auc_standard_error": 0.02}}
        assert model_auditor.retire_worse_than_random(report, db_conn) == []
        assert db_conn.execute(
            "SELECT is_active FROM model_registry WHERE market='both_10plus'").fetchone()[0] == 1

    def test_will_not_retire_on_an_interval_that_contains_a_coin_flip(self, db_conn):
        """The sh_over_05 case, which is what this gate was rebuilt for.

        AUC 0.480 over 156 settled predictions carrying 36 negatives has a
        standard error of 0.055, so the 95% interval runs [0.372, 0.589]. The
        point estimate is below 0.5 and the interval says the sample cannot
        tell. Acting on the point estimate alone pulls a market off the site on
        a coin flip about whether it is a coin flip.
        """
        from agents import model_auditor
        db_conn.execute("INSERT INTO model_registry (market, roc_auc, is_active) "
                        "VALUES ('sh_over_05', 0.571, 1)")
        db_conn.commit()
        report = {"sh_over_05": {"live_auc": 0.480, "settled": 400, "judgeable": True,
                                 "auc_standard_error": 0.055}}
        assert model_auditor.retire_worse_than_random(report, db_conn) == []
        assert db_conn.execute(
            "SELECT is_active FROM model_registry WHERE market='sh_over_05'").fetchone()[0] == 1

    def test_a_tight_interval_below_a_half_still_retires(self, db_conn):
        """The guard must not become a way for a genuinely inverted model to
        survive: same AUC as above, a sample precise enough to mean it."""
        from agents import model_auditor
        db_conn.execute("INSERT INTO model_registry (market, roc_auc, is_active) "
                        "VALUES ('sh_over_05', 0.571, 1)")
        db_conn.commit()
        report = {"sh_over_05": {"live_auc": 0.480, "settled": 4000, "judgeable": True,
                                 "auc_standard_error": 0.008}}
        assert model_auditor.retire_worse_than_random(report, db_conn) == ["sh_over_05"]


class TestIncoherentPredictionsAreExcluded:
    """Predictions that are not a probability distribution are not evidence.

    Home, draw and away are mutually exclusive and exhaustive, so they must sum
    to 1. models/coherence.py guarantees that; anything violating it predates
    the guarantee and was produced by a superseded pipeline.

    The cost of counting them was real. `draw` was auto-retired for a live AUC
    of 0.492 - "worse than random" - when its AUC over valid predictions is
    0.553. over_25 read 0.523 against 0.590 at training; the valid figure is
    0.600. Five markets were reported degraded and none of them was.
    """

    def _match_with_1x2(self, db_conn, probs, outcome=(1, 0, 0)):
        from tests.conftest import make_league, make_match, make_team
        league_id = make_league(db_conn)
        home = make_team(db_conn, "A", league_id)
        away = make_team(db_conn, "B", league_id)
        match_id = make_match(db_conn, league_id, home, away, "2026-01-01T12:00:00Z",
                              home_score=1, away_score=0)
        for market, p, y in zip(("home_win", "draw", "away_win"), probs, outcome):
            db_conn.execute(
                "INSERT INTO predictions (match_id, market, model_name, model_version, "
                "predicted_probability, actual_outcome, settled_at) "
                "VALUES (?,?,?,'v1',?,?,datetime('now'))",
                (match_id, market, market, p, y))
        db_conn.commit()
        return match_id

    def _sum_is_flagged(self, db_conn, match_id):
        from agents.model_auditor import INCOHERENT_MATCHES_SQL
        flagged = {r["match_id"] for r in db_conn.execute(INCOHERENT_MATCHES_SQL)}
        return match_id in flagged

    def test_a_coherent_match_is_kept(self, db_conn):
        match_id = self._match_with_1x2(db_conn, (0.5, 0.25, 0.25))
        assert not self._sum_is_flagged(db_conn, match_id)

    def test_a_match_summing_above_one_is_excluded(self, db_conn):
        """The real shape: 1X2 summed to 1.492 before coherence existed."""
        match_id = self._match_with_1x2(db_conn, (0.62, 0.44, 0.43))
        assert self._sum_is_flagged(db_conn, match_id)

    def test_a_match_summing_below_one_is_excluded(self, db_conn):
        match_id = self._match_with_1x2(db_conn, (0.20, 0.15, 0.15))
        assert self._sum_is_flagged(db_conn, match_id)

    def test_rounding_noise_is_tolerated(self, db_conn):
        """Floating point must not make a valid distribution look broken."""
        match_id = self._match_with_1x2(db_conn, (0.5, 0.25, 0.2501))
        assert not self._sum_is_flagged(db_conn, match_id)

    def test_a_partial_1x2_is_not_flagged(self, db_conn):
        """Two legs cannot be checked for summing to 1 - only three can.

        A market gated below its minimum sample legitimately leaves a gap, and
        treating that as corruption would discard good evidence.
        """
        from tests.conftest import make_league, make_match, make_team
        league_id = make_league(db_conn)
        home = make_team(db_conn, "A", league_id)
        away = make_team(db_conn, "B", league_id)
        match_id = make_match(db_conn, league_id, home, away, "2026-01-02T12:00:00Z",
                              home_score=1, away_score=0)
        for market, p in (("home_win", 0.6), ("away_win", 0.3)):
            db_conn.execute(
                "INSERT INTO predictions (match_id, market, model_name, model_version, "
                "predicted_probability, actual_outcome, settled_at) "
                "VALUES (?,?,?,'v1',?,1,datetime('now'))", (match_id, market, market, p))
        db_conn.commit()
        assert not self._sum_is_flagged(db_conn, match_id)

    def test_every_market_on_a_bad_match_is_excluded_not_just_1x2(self, db_conn, monkeypatch):
        """The whole run that produced the bad 1X2 is suspect.

        over_25 was predicted by the same pass; excluding only the three legs
        would leave the rest of that run counting toward the audit.
        """
        from agents import model_auditor
        bad = self._match_with_1x2(db_conn, (0.62, 0.44, 0.43))
        db_conn.execute(
            "INSERT INTO predictions (match_id, market, model_name, model_version, "
            "predicted_probability, actual_outcome, settled_at) "
            "VALUES (?,'over_25','over_25','v1',0.9,0,datetime('now'))", (bad,))
        db_conn.commit()

        monkeypatch.setattr(model_auditor, "get_connection", lambda: _NonClosing(db_conn))
        markets = model_auditor.audit()["markets"]
        assert markets.get("over_25", {}).get("settled", 0) == 0
