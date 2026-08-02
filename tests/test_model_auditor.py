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
