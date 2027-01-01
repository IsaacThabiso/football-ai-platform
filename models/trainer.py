"""Generic training loop over every market in config/market_definitions.yaml -
replaces the legacy's four divergent, overlapping training scripts
(auto_train.py / train_pure.py / train_corners.py / train_model.py) with one
canonical path.

Below the min-sample gate, no model is trained/deployed for that market - the
predictor falls back to a Poisson baseline or league-rate estimate instead
(see models/goalscorer_model.py for the shared Poisson utility), clearly
labeled as a baseline rather than presented as a fitted model's output.
"""

import logging
import os
import sqlite3
from pathlib import Path

from core.db import DB_PATH, get_connection
from features.feature_store import load_matrix
from features.team_features import FEATURE_COLUMNS
from models.base_market_model import MODELS_DIR, MarketModel
from models.market_registry import registry

# Max allowed |mean(predicted) - observed rate| on the held-out slice before a
# model is refused deployment outright. A well-calibrated market lands far
# inside this; the class_weight="balanced" models this replaced were off by up
# to 42pp, so this is deliberately generous - it exists to catch catastrophe,
# not to micro-tune.
logger = logging.getLogger(__name__)

MAX_CALIBRATION_ERROR = 0.10

# Minimum ROC AUC before a model may be deployed. 0.5 is a coin flip, so this
# is only slightly above "no skill" - deliberately permissive, because its job
# is to catch models that are useless or actively inverted, not to enforce a
# quality bar the current data cannot meet. Measured today, four active models
# sat below 0.5, meaning their ranking was worse than random.
MIN_ROC_AUC = 0.52


# Columns each optional stats table contributes to the training set, and the
# join that supplies them. Keyed by a market's `requires_table`, so adding a
# statistic is a config change plus one entry here - it used to be a boolean
# that could only ever mean "corners".
_STAT_JOINS: dict[str, tuple[str, str]] = {
    "corners": (
        "c.home_corners, c.away_corners",
        # is_validated is not optional: legacy corner data carried silent 0-0
        # readings on finished matches, and training on those taught the model
        # that corners do not happen.
        "JOIN corners c ON c.match_id = m.id AND c.is_validated = 1",
    ),
    "match_stats": (
        "s.yellow_cards_home, s.yellow_cards_away, s.red_cards_home, s.red_cards_away, "
        "s.shots_home, s.shots_away, s.shots_on_target_home, s.shots_on_target_away, "
        "s.fouls_home, s.fouls_away",
        "JOIN match_stats s ON s.match_id = m.id",
    ),
}


def _finished_matches(conn: sqlite3.Connection, requires_table: str | None) -> list:
    extra_columns, join = _STAT_JOINS.get(requires_table or "", ("", ""))
    select = ("m.id, m.match_date, m.home_score, m.away_score, "
              "m.home_score_ht, m.away_score_ht")
    if extra_columns:
        select = f"{select}, {extra_columns}"
    query = (
        f"SELECT {select} FROM matches m {join} "
        "WHERE m.status = 'FINISHED' AND m.home_score IS NOT NULL ORDER BY m.match_date ASC"
    )
    return conn.execute(query).fetchall()


def train_market(conn: sqlite3.Connection, market_name: str, features_cache: dict,
                 write_conn: sqlite3.Connection | None = None) -> dict:
    """`features_cache` is the `(index, matrix)` pair from the feature store,
    shared across all markets by train_all_markets(): a match_id -> row-number
    map, and one float32 matrix of every stored match. Features are therefore
    read once for the whole run rather than rebuilt per match per market.

    `conn` is READ-ONLY here and may be a snapshot copy; `write_conn` is where
    the trained model is recorded and must be the live database. They are
    separate because training reads for hours and writing takes milliseconds -
    holding the live connection across the read is what deadlocked an 18-hour
    run against the scheduler. Defaults to `conn` so existing callers and tests
    are unaffected.
    """
    market = registry.get(market_name)
    rows = _finished_matches(conn, market.requires_table)

    # `features_cache` is (index, matrix) from the feature store - see
    # train_all_markets. Selecting rows out of one float32 matrix instead of
    # collecting 143k feature dicts is what keeps this inside memory.
    index, matrix = features_cache
    selected, labels = [], []
    skipped = missing = 0
    first_error: Exception | None = None
    for row in rows:
        try:
            outcome = market.outcome(**dict(row))
        except Exception as exc:
            # Skipping a row whose statistic is missing is correct and routine.
            # Swallowing EVERY error silently is not: a market whose expression
            # names a column the query does not select skips all of them, and
            # the market then reports "insufficient_data" - indistinguishable
            # from one that genuinely lacks history. Keep the first error so a
            # broken definition is reported as broken.
            skipped += 1
            first_error = first_error or exc
            continue
        position = index.get(row["id"])
        if position is None:
            # Not in the store yet. Dropping the match would silently shrink the
            # training set; the store is refreshed hourly, so this is a handful
            # of very recent fixtures at most.
            missing += 1
            continue
        selected.append(position)
        labels.append(int(outcome))
    if missing:
        logger.info("market %s: %d match(es) not yet in the feature store, skipped this run",
                    market_name, missing)

    if skipped and not labels:
        # Every single row failed, so this is a broken definition rather than a
        # thin one. Say which, and say why.
        logger.error("market %s: all %d rows failed to evaluate - %s: %s",
                     market_name, skipped, type(first_error).__name__, first_error)
        return {
            "market": market_name, "trained": False, "reason": "outcome_fn_failed",
            "error": f"{type(first_error).__name__}: {first_error}", "rows_seen": skipped,
        }
    if skipped:
        logger.info("market %s: skipped %d of %d rows lacking the stats it needs",
                    market_name, skipped, len(rows))

    n_pos, n_neg = sum(labels), len(labels) - sum(labels)
    if n_pos < registry.min_positive_samples or n_neg < registry.min_negative_samples:
        return {
            "market": market_name, "trained": False, "reason": "insufficient_data",
            "n_positive": n_pos, "n_negative": n_neg,
        }

    model = MarketModel(market_name, FEATURE_COLUMNS)
    metrics = model.train([], labels, test_holdout_fraction=registry.test_holdout_fraction,
                          X=matrix[selected])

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

    registry_conn = write_conn if write_conn is not None else conn
    existing = registry_conn.execute(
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
        # Stage, record, THEN swap. This used to call model.save() first and
        # write the registry row afterwards, so a failed registry write left a
        # deployed artifact with no record of it - which is how 32 .joblib files
        # came to sit against 13 model_registry rows, and why the model auditor
        # (which keys off is_active=1) silently skipped 19 markets that were
        # serving predictions. Writing to a staging path means a half-finished
        # deploy leaves the previous model in place rather than a new one nobody
        # approved.
        model_path = MODELS_DIR / f"{market_name}.joblib"
        staged_path = model_path.with_name(f"{market_name}.joblib.staging")
        model.save(staged_path)
        try:
            registry_conn.execute("UPDATE model_registry SET is_active=0 WHERE market=?", (market_name,))
            registry_conn.execute(
                "INSERT INTO model_registry (market, model_path, n_train, n_test, accuracy, brier_score, log_loss, "
                "roc_auc, calibration_error, is_active, notes) VALUES (?,?,?,?,?,?,?,?,?,1,?)",
                (market_name, str(model_path), metrics.get("n_train"), metrics.get("n_test"), metrics.get("accuracy"),
                 metrics.get("brier_score"), metrics.get("log_loss"), metrics.get("roc_auc"), calib_err,
                 f"trained via models/trainer.py; calibration={metrics.get('calibration_method')}"),
            )
            registry_conn.commit()
        except Exception:
            registry_conn.rollback()
            staged_path.unlink(missing_ok=True)
            raise
        os.replace(staged_path, model_path)

    result = {"market": market_name, "trained": True, "deployed": should_deploy, **metrics}
    if block_reason:
        result["blocked_reason"] = block_reason
    return result


def train_all_markets(use_snapshot: bool = True) -> list[dict]:
    """Train every market, reading from a private snapshot of the database.

    Training holds one connection open for hours while it builds features for
    every finished match. Run against the live file, that long-lived reader
    stops SQLite checkpointing the WAL, the WAL grows without bound, and the
    scheduler - writing a heartbeat every two minutes - ends up contending with
    it. Observed on 2026-08-02: 18.4 hours elapsed, ZERO of 32 markets written,
    CPU at 0.3%, WAL stuck at 51MB, and the supervisor correctly restarting a
    scheduler whose job queue had stalled behind a job it did not own.

    A snapshot removes the contention rather than tuning around it. Training
    reads a copy nothing else touches; the live database keeps taking writes at
    full speed; and the trained models are written back through a normal short
    connection at the end, which is a fast operation on a handful of rows.

    Set use_snapshot=False for tests and small runs where the copy costs more
    than the contention would.
    """
    snapshot_path: Path | None = None
    if use_snapshot:
        snapshot_path = DB_PATH.with_name(f"{DB_PATH.stem}.train-snapshot.db")
        logger.info("training from a snapshot to avoid contending with the scheduler")
        source = get_connection()
        try:
            # sqlite3's backup API copies a consistent image while the source
            # stays writable - unlike shutil.copy2, which can catch the file
            # mid-write and produce a torn database.
            target = sqlite3.connect(snapshot_path)
            try:
                source.backup(target)
            finally:
                target.close()
        finally:
            source.close()
        conn = sqlite3.connect(snapshot_path)
        conn.row_factory = sqlite3.Row
    else:
        conn = get_connection()

    # One float32 matrix shared by every market, rather than a feature dict per
    # match. Two reasons, and the second is not an optimisation:
    #
    #   A finished match's features are fixed the moment it ends, so rebuilding
    #   them per market cost ~97ms x 214k matches x 32 markets.
    #
    #   223,376 dicts of 90 keys is ~1.5GB of pure Python overhead. It took this
    #   6GB machine to 179MB free before a single model was fitted. The store
    #   already holds values positionally in FEATURE_COLUMNS order - the exact
    #   layout sklearn wants - so the dict was round-trip cost for nothing.
    features_cache = ({}, None)
    try:
        index, matrix = load_matrix(conn)
        features_cache = (index, matrix)
        logger.info("feature store supplied %d matches as a %s matrix (%.0f MB)",
                    len(index), "x".join(str(d) for d in matrix.shape), matrix.nbytes / 1e6)
    except Exception:
        logger.exception("could not read the feature store")

    if not features_cache[0]:
        logger.error("the feature store is empty - run `python -m features.feature_store` first; "
                     "refusing to rebuild 214k matches inline")
        conn.close()
        if write_conn is not None:
            write_conn.close()
        if snapshot_path is not None:
            snapshot_path.unlink(missing_ok=True)
        return [{"market": m.name, "trained": False, "reason": "feature_store_empty"}
                for m in registry.all()]

    results = []
    # Separate live connection purely for recording results. Opened once but
    # only ever used for short writes between markets, so it never holds a
    # transaction across the hours of feature building.
    write_conn = get_connection() if use_snapshot else None
    try:
        for market in registry.all():
            try:
                results.append(train_market(conn, market.name, features_cache, write_conn=write_conn))
            except Exception as e:
                logger.exception("market %s failed to train", market.name)
                results.append({"market": market.name, "trained": False, "reason": str(e)})
    finally:
        conn.close()
        if write_conn is not None:
            write_conn.close()
        if snapshot_path is not None:
            snapshot_path.unlink(missing_ok=True)
    return results


# Written by scheduler.jobs.job_retrain_models before it launches this process,
# and cleared here. While it exists the scheduler will not start a second
# trainer - two of them would fight over the same model files. Cleared in a
# `finally` so a crashed run does not block retraining forever; the scheduler
# also ages the marker out after TRAINING_STALE_HOURS in case this process is
# killed outright and never reaches the handler.
TRAINING_MARKER = Path(__file__).resolve().parent.parent / "data" / "training_in_progress"


if __name__ == "__main__":
    try:
        for result in train_all_markets():
            print(result)
    finally:
        TRAINING_MARKER.unlink(missing_ok=True)
