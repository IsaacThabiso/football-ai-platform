"""Covers the discrimination gate and the history-depth helpers.

The gate exists because calibration and Brier score both reward a model that
simply predicts the base rate for every match: it is right on average and its
squared error is low, yet it cannot tell one fixture from another. Nothing
checked that, which is how four models with AUC below 0.5 - a ranking worse than
random - reached production and were rendered as confident percentages.
"""

import pytest

from features.team_features import finished_match_counts, match_history_depth
from models.trainer import MAX_CALIBRATION_ERROR, MIN_ROC_AUC
from tests.conftest import make_league, make_match, make_team


def test_auc_gate_is_above_a_coin_flip():
    """0.5 is no skill. The bar must sit above it or the gate is decorative."""
    assert MIN_ROC_AUC > 0.5


def test_gates_are_independent_thresholds():
    """A model can be perfectly calibrated and still unable to discriminate -
    predicting the base rate every time does exactly that - so the two gates
    must not be collapsed into one."""
    assert 0 < MAX_CALIBRATION_ERROR < 1
    assert 0.5 < MIN_ROC_AUC < 1


def _gate(auc=None, calib=None):
    """Mirror of the trainer's deploy decision, for the two absolute gates."""
    if calib is not None and calib > MAX_CALIBRATION_ERROR:
        return False
    if auc is not None and auc < MIN_ROC_AUC:
        return False
    return True


def test_worse_than_random_model_is_rejected():
    # The four real failures observed live.
    for auc in (0.463, 0.472, 0.495, 0.503):
        assert _gate(auc=auc) is False, auc


def test_usable_model_is_accepted():
    for auc in (0.523, 0.557, 0.598):
        assert _gate(auc=auc) is True, auc


def test_miscalibrated_model_still_rejected_even_with_good_auc():
    """Discrimination does not excuse a wrong number - over_55 once read 48.5%
    against a true rate of 6.2%."""
    assert _gate(auc=0.75, calib=0.42) is False


def test_missing_auc_does_not_block_deployment():
    """A single-class holdout window yields no AUC. That is absence of evidence,
    not evidence of failure, so it must not silently drop every model."""
    assert _gate(auc=None, calib=0.01) is True


def test_history_depth_counts_only_finished_matches(db_conn):
    league = make_league(db_conn)
    home, away = make_team(db_conn, "Home FC", league), make_team(db_conn, "Away FC", league)
    for i in range(3):
        make_match(db_conn, league, home, away, f"2026-01-0{i + 1}", status="FINISHED",
                   home_score=1, away_score=0)
    # A scheduled fixture must not count towards history.
    make_match(db_conn, league, home, away, "2026-06-01", status="SCHEDULED")
    upcoming = make_match(db_conn, league, home, away, "2026-07-01", status="SCHEDULED")
    db_conn.commit()

    depth = match_history_depth(db_conn, upcoming)
    assert depth["home"] == 3
    assert depth["away"] == 3
    assert depth["min"] == 3


def test_history_depth_reports_the_weaker_side(db_conn):
    """The model is limited by whichever team it knows least about."""
    league = make_league(db_conn)
    strong, weak = make_team(db_conn, "Strong FC", league), make_team(db_conn, "Weak FC", league)
    other = make_team(db_conn, "Other FC", league)
    for i in range(5):
        make_match(db_conn, league, strong, other, f"2026-01-0{i + 1}", status="FINISHED",
                   home_score=2, away_score=1)
    make_match(db_conn, league, weak, other, "2026-02-01", status="FINISHED", home_score=0, away_score=0)
    upcoming = make_match(db_conn, league, strong, weak, "2026-07-01", status="SCHEDULED")
    db_conn.commit()

    depth = match_history_depth(db_conn, upcoming)
    assert depth["home"] == 5
    assert depth["away"] == 1
    assert depth["min"] == 1


def test_history_depth_excludes_matches_after_the_fixture(db_conn):
    """Counting later results would leak the future into a feature."""
    league = make_league(db_conn)
    h, a = make_team(db_conn, "H", league), make_team(db_conn, "A", league)
    make_match(db_conn, league, h, a, "2026-01-01", status="FINISHED", home_score=1, away_score=1)
    make_match(db_conn, league, h, a, "2026-12-01", status="FINISHED", home_score=1, away_score=1)
    fixture = make_match(db_conn, league, h, a, "2026-06-01", status="SCHEDULED")
    db_conn.commit()
    assert match_history_depth(db_conn, fixture)["min"] == 1


def test_history_depth_handles_unknown_match(db_conn):
    assert match_history_depth(db_conn, 999999)["min"] == 0


def test_batch_counts_agree_with_per_match_counts(db_conn):
    """The dashboard uses the batched version for speed; if the two disagree the
    badge would contradict the tooltip."""
    league = make_league(db_conn)
    h, a = make_team(db_conn, "H", league), make_team(db_conn, "A", league)
    for i in range(4):
        make_match(db_conn, league, h, a, f"2026-01-0{i + 1}", status="FINISHED",
                   home_score=2, away_score=0)
    db_conn.commit()
    counts = finished_match_counts(db_conn)
    assert counts[h] == 4
    assert counts[a] == 4


def test_batch_counts_ignore_unplayed_matches(db_conn):
    league = make_league(db_conn)
    h, a = make_team(db_conn, "H", league), make_team(db_conn, "A", league)
    make_match(db_conn, league, h, a, "2026-01-01", status="SCHEDULED")
    # FINISHED but with no score recorded is not a usable result either.
    make_match(db_conn, league, h, a, "2026-01-02", status="FINISHED")
    db_conn.commit()
    assert finished_match_counts(db_conn).get(h, 0) == 0
