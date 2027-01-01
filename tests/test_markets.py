import importlib.util
import random

import pytest

from models.base_market_model import MarketModel
from models.market_registry import registry


def _sklearn_importable() -> bool:
    """Present on disk is not the same as loadable.

    find_spec() finds the package, but importing it can still fail if the
    platform refuses to load its compiled extensions - exactly what Windows
    Smart App Control does to unsigned .pyd files. Only an actual import
    settles it.
    """
    try:
        import sklearn  # noqa: F401
    except Exception:
        return False
    return True


def test_combined_goal_markets():
    assert registry.get("combined_7plus").outcome(4, 3) is True
    assert registry.get("combined_7plus").outcome(3, 3) is False
    assert registry.get("combined_10plus").outcome(5, 5) is True
    assert registry.get("combined_10plus").outcome(5, 4) is False


def test_team_goal_spike_markets_use_max_not_sum():
    team10 = registry.get("team_10plus")
    assert team10.outcome(10, 0) is True
    assert team10.outcome(5, 5) is False  # combined 10 but no single team hits 10
    team7 = registry.get("team_7plus")
    assert team7.outcome(3, 7) is True


def test_both_10plus_requires_both_sides_individually():
    both10 = registry.get("both_10plus")
    assert both10.outcome(10, 10) is True
    assert both10.outcome(15, 9) is False
    assert both10.outcome(20, 0) is False


def test_both_10plus_is_marked_as_novelty_and_excluded_from_value_bets():
    both10 = registry.get("both_10plus")
    assert both10.ui_treatment == "novelty_longshot"
    assert both10.exclude_from_value_bets is True


def test_btts_and_1x2():
    btts = registry.get("btts")
    assert btts.outcome(1, 1) is True
    assert btts.outcome(1, 0) is False
    assert registry.get("home_win").outcome(2, 1) is True
    assert registry.get("draw").outcome(1, 1) is True
    assert registry.get("away_win").outcome(0, 1) is True


def test_corners_markets_use_corner_fields_not_goals():
    c95 = registry.get("corners_95")
    assert c95.outcome(0, 0, home_corners=6, away_corners=4) is True
    assert c95.outcome(5, 5, home_corners=3, away_corners=3) is False


@pytest.mark.skipif(
    importlib.util.find_spec("sklearn") is None or not _sklearn_importable(),
    reason="scikit-learn cannot be imported here - training needs it, everything else does not",
)
def test_market_model_train_predict_roundtrip(tmp_path):
    """The only test in the suite that genuinely requires scikit-learn.

    Skipped rather than failing the run when the library is unavailable - which
    happens on a machine where Windows Smart App Control blocks its unsigned
    native extensions. Everything else here exercises pure-Python market
    definitions and keeps running, which is the point of importing scikit-learn
    lazily in models/base_market_model.py.
    """
    random.seed(1)
    columns = ["a", "b"]
    features, labels = [], []
    for _ in range(150):
        a, b = random.random(), random.random()
        features.append({"a": a, "b": b})
        labels.append(1 if a + b > 1.0 else 0)

    model = MarketModel("unit_test_market", columns)
    metrics = model.train(features, labels)
    # Three-way chronological split now: train fits the model, calibration
    # fits the probability calibrator, test stays untouched for evaluation.
    assert metrics["n_train"] + metrics["n_calibration"] + metrics["n_test"] == 150
    assert 0.0 <= metrics["brier_score"] <= 1.0
    # Calibration is the whole point of the split - on a learnable signal the
    # mean prediction should land near the observed rate.
    assert metrics["calibration_error"] < 0.15

    path = model.save(tmp_path / "unit_test_market.joblib")
    loaded = MarketModel.load("unit_test_market", path)
    prob_high = loaded.predict_proba({"a": 0.95, "b": 0.95})
    prob_low = loaded.predict_proba({"a": 0.05, "b": 0.05})
    assert prob_high > prob_low
