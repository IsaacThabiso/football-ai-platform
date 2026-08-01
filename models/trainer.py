"""Generic training loop over every market in config/market_definitions.yaml -
replaces the legacy's four divergent, overlapping training scripts
(auto_train.py / train_pure.py / train_corners.py / train_model.py) with one
canonical path.

Below the min-sample gate, no model is trained/deployed for that market - the
predictor falls back to a Poisson baseline or league-rate estimate instead
(see models/goalscorer_model.py for the shared Poisson utility), clearly
labeled as a baseline rather than presented as a fitted model's output.
"""

import sqlite3

from core.db import get_connection
from features.team_features import FEATURE_COLUMNS, build_match_features
from models.base_market_model import MarketModel
from models.market_registry import registry

# Max allowed |mean(predicted) - observed rate| on the held-out slice before a
# model is refused deployment outright. A well-calibrated market lands far
# inside this; the class_weight="balanced" models this replaced were off by up
# to 42pp, so this is deliberately generous - it exists to catch catastrophe,
# not to micro-tune.
MAX_CALIBRATION_ERROR = 0.10

# Minimum ROC AUC before a model may be deployed. 0.5 is a coin flip, so this
# is only slightly above "no skill" - deliberately permissive, because its job
# is to catch models that are useless or actively inverted, not to enforce a
# quality bar the current data cannot meet. Measured today, four active models
# sat below 0.5, meaning their ranking was worse than random.
MIN_ROC_AUC = 0.52


def _finished_matches(conn: sqlite3.Connection, requires_corners: bool) -> list:
    if requires_corners:
        query = (
            "SELECT m.id, m.match_date, m.home_score, m.away_score, c.home_corners, c.away_corners "
            "FROM matches m JOIN corners c ON c.match_id = m.id AND c.is_validated = 1 "
            "WHERE m.status = 'FINISHED' AND m.home_score IS NOT NULL ORDER BY m.match_date ASC"
        )
    else:
        query = (
            "SELECT id, match_date, home_score, away_score, NULL AS home_corners, NULL AS away_corners "
            "FROM matches WHERE status = 'FINISHED' AND home_score IS NOT NULL ORDER BY match_date ASC"
        )
    return conn.execute(query).fetchall()


def train_market(conn: sqlite3.Connection, market_name: str, features_cache: dict) -> dict:
    """`features_cache` is a match_id -> features dict shared across all markets by
    train_all_markets(), so build_match_features runs once per match (~17k times)
    rather than once per match per market (~17k * 19 times)."""
    market = registry.get(market_name)
    rows = _finished_matches(conn, market.requires_table == "corners")

    features_list, labels = [], []
    for row in rows:
        try:
            outcome = market.outcome(row["home_score"], row["away_score"], row["home_corners"], row["away_corners"])
        except Exception:
            continue
        if row["id"] not in features_cache:
            features_cache[row["id"]] = build_match_features(conn, row["id"])
        features_list.append(features_cache[row["id"]])
        labels.append(int(outcome))

    n_pos, n_neg = sum(labels), len(labels) - sum(labels)
    if n_pos < registry.min_positive_samples or n_neg < registry.min_negative_samples:
        return {
            "market": market_name, "trained": False, "reason": "insufficient_data",
            "n_positive": n_pos, "n_negative": n_neg,
        }

    model = MarketModel(market_name, FEATURE_COLUMNS)
    metrics = model.train(features_list, labels, test_holdout_fraction=registry.test_holdout_fraction)

    should_deploy = True
    block_reason = None

    # Absolute calibration gate, checked before any comparison to the incumbent.
    # A model whose mean prediction is wildly off the rate actually observed in
    # the same held-out window must never reach the site, even if it would beat
    # whatever is currently deployed - this is the exact failure that shipped
    # over_55 at 48.5% against a true 6.2%. Showing the honest baseline instead
    # is strictly better than showing a confident wrong number.
    calib_err = metrics.get("calibration_error")
    if calib_err is not None and calib_err > MAX_CALIBRATION_ERROR:
        should_deploy = False
        block_reason = f"calibration_error {calib_err:.3f} exceeds {MAX_CALIBRATION_ERROR}"

    # Discrimination gate. Calibration and Brier both reward a model that simply
    # predicts the base rate for every match - it is "right on average" and its
    # squared error is low - but such a model cannot tell one fixture from
    # another and is worthless on a per-match page. Nothing checked this, which
    # is how four models with AUC BELOW 0.5 (corners_125 at 0.463, team_7plus at
    # 0.472) reached production and were shown as confident percentages.
    auc = metrics.get("roc_auc")
    if should_deploy and auc is not None and auc < MIN_ROC_AUC:
        should_deploy = False
        block_reason = f"roc_auc {auc:.3f} below {MIN_ROC_AUC} - cannot discriminate between matches"

    existing = conn.execute(
        "SELECT brier_score FROM model_registry WHERE market=? AND is_active=1 ORDER BY trained_at DESC LIMIT 1",
        (market_name,),
    ).fetchone()
    if should_deploy and existing and existing["brier_score"] is not None and metrics.get("brier_score") is not None:
        # Regression guard: only replace the currently active model if the new
        # one isn't meaningfully worse (small tolerance for noise).
        if metrics["brier_score"] > existing["brier_score"] + 0.02:
            should_deploy = False
            block_reason = f"brier {metrics['brier_score']:.4f} worse than active {existing['brier_score']:.4f}"

    if should_deploy:
        model_path = model.save()
        conn.execute("UPDATE model_registry SET is_active=0 WHERE market=?", (market_name,))
        conn.execute(
            "INSERT INTO model_registry (market, model_path, n_train, n_test, accuracy, brier_score, log_loss, "
            "roc_auc, calibration_error, is_active, notes) VALUES (?,?,?,?,?,?,?,?,?,1,?)",
            (market_name, str(model_path), metrics.get("n_train"), metrics.get("n_test"), metrics.get("accuracy"),
             metrics.get("brier_score"), metrics.get("log_loss"), metrics.get("roc_auc"), calib_err,
             f"trained via models/trainer.py; calibration={metrics.get('calibration_method')}"),
        )
        conn.commit()

    result = {"market": market_name, "trained": True, "deployed": should_deploy, **metrics}
    if block_reason:
        result["blocked_reason"] = block_reason
    return result


def train_all_markets() -> list[dict]:
    conn = get_connection()
    features_cache: dict[int, dict] = {}
    results = []
    try:
        for market in registry.all():
            try:
                results.append(train_market(conn, market.name, features_cache))
            except Exception as e:
                results.append({"market": market.name, "trained": False, "reason": str(e)})
    finally:
        conn.close()
    return results


if __name__ == "__main__":
    for result in train_all_markets():
        print(result)
