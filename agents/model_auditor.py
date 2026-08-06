"""Model Auditor: is each live model still as good as it was when trained?

job_self_check reports when DATA stops arriving. This reports when a MODEL stops
working, which is a quieter failure: predictions keep appearing on the page at
the usual confidence, and only the settled outcomes reveal that they have
stopped being right.

Everything needed is already stored - job_settle_predictions writes
actual_outcome back to `predictions` - so this costs no quota and calls no
provider. It is an auditor, not a retriever, and it deliberately does not
retrain anything: deciding to replace a model belongs to models/trainer.py and
its gates, and an auditor that silently redeployed would bypass them.
"""

import logging

from core.db import get_connection

logger = logging.getLogger(__name__)

# Below this a drift figure is noise. Deliberately higher than the trainer's
# gate inputs: a live sample accumulates slowly, and crying drift over thirty
# settled predictions would fire constantly.
MIN_SETTLED_TO_JUDGE = 100

# Live calibration error beyond this means the model's average is wrong, not
# just its ordering. Matches MAX_CALIBRATION_ERROR in models/trainer.py, so a
# model is held to the same standard in production as at deployment.
MAX_LIVE_CALIBRATION_ERROR = 0.10

# A live AUC this far below the training figure is a real regression rather than
# sampling noise, on a sample of at least MIN_SETTLED_TO_JUDGE.
MAX_AUC_DROP = 0.05

# Fewest cases of the rarer outcome before a rank statistic is worth reading.
# Below this, AUC swings on a single result: team_10plus scored 0.642 on THREE
# positives in 495 settled predictions, which says nothing about the model.
MIN_MINORITY_CLASS = 10

# Below this the model ranks matches WORSE than random - its output is actively
# misleading, not merely weak, and there is no threshold argument to have about
# it. This is the only condition that triggers automatic retirement.
WORSE_THAN_RANDOM_AUC = 0.50

# ...but only on a sample large enough that 0.49 is not just a bad fortnight.
# Deliberately well above MIN_SETTLED_TO_JUDGE: reporting drift on 100 settled
# predictions is useful, pulling a model off the site on 100 is not.
MIN_SETTLED_TO_RETIRE = 200

# Matches whose 1X2 predictions do not sum to 1, and every prediction made for
# them, are excluded from the audit.
#
# Home, draw and away are mutually exclusive and exhaustive: they MUST sum to 1.
# A set that does not is not a slightly-off prediction, it is not a probability
# distribution at all, and models/coherence.py exists to guarantee it. Anything
# violating it was produced before that guarantee existed - measured, every one
# of the 142 offending matches was predicted on 2026-07-29, and every day since
# is clean.
#
# Judging a model on them is judging it on output a superseded pipeline
# produced. The cost of not excluding them was concrete: `draw` was
# AUTO-RETIRED for a live AUC of 0.492, "worse than random", when its AUC on
# valid predictions is 0.553; and over_25 read 0.523 against 0.590 at training
# when the valid figure is 0.598 - matching its training performance almost
# exactly. Five markets were reported degraded and none of them was.
#
# Detected from the arithmetic rather than from a version column, because
# `predictions.model_version` is the constant "v1" for every row and cannot
# distinguish one generation from another. Excluding by match_id catches every
# market predicted in the same run, not just the three 1X2 legs.
#
# The same discipline as corners.is_validated: a reading that fails a structural
# check is not evidence about anything.
INCOHERENT_MATCHES_SQL = """
    SELECT match_id FROM predictions
    WHERE market IN ('home_win', 'draw', 'away_win')
    GROUP BY match_id
    HAVING COUNT(*) = 3 AND ABS(SUM(predicted_probability) - 1.0) > 0.01
"""


def _auc(pairs: list[tuple[float, int]]) -> float | None:
    """Rank-based AUC (Mann-Whitney), ties averaged.

    Written out rather than imported from sklearn because this runs inside a
    scheduler job on a single thread, and pulling in the metrics module to rank
    a few hundred numbers is not worth the import cost.
    """
    positives = [p for p, y in pairs if y == 1]
    negatives = [p for p, y in pairs if y == 0]
    if not positives or not negatives:
        return None
    ordered = sorted(pairs, key=lambda t: t[0])
    ranks: dict[int, float] = {}
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and ordered[j + 1][0] == ordered[i][0]:
            j += 1
        average_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[k] = average_rank
        i = j + 1
    rank_sum = sum(ranks[idx] for idx, (_, y) in enumerate(ordered) if y == 1)
    n_pos, n_neg = len(positives), len(negatives)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def audit(days: int = 60, retire: bool = False) -> dict:
    """Live calibration and discrimination per market, against training metrics.

    `retire` is OFF by default and the scheduler turns it on. Reading the report
    must never change what the platform serves - /accuracy calls this on every
    page load, and a visitor refreshing a page is not a decision to take a model
    off the site. CLAUDE.md's rule that Flask routes are read-only against
    prediction data is the same principle; this keeps model_registry on the
    right side of it.
    """
    conn = get_connection()
    report: dict[str, dict] = {}
    try:
        rows = conn.execute(
            f"""
            SELECT market, predicted_probability AS p, actual_outcome AS y
            FROM predictions
            WHERE actual_outcome IS NOT NULL
              AND settled_at > datetime('now', ?)
              AND match_id NOT IN ({INCOHERENT_MATCHES_SQL})
            """,
            (f"-{days} day",),
        ).fetchall()
        trained = {
            r["market"]: r for r in conn.execute(
                "SELECT market, roc_auc, calibration_error FROM model_registry WHERE is_active=1")
        }
    finally:
        conn.close()

    by_market: dict[str, list[tuple[float, int]]] = {}
    for row in rows:
        if row["p"] is None or row["y"] is None:
            continue
        by_market.setdefault(row["market"], []).append((float(row["p"]), int(row["y"])))

    for market, pairs in sorted(by_market.items()):
        n = len(pairs)
        entry: dict = {"settled": n}
        if n < MIN_SETTLED_TO_JUDGE:
            entry["verdict"] = "too few settled to judge"
            report[market] = entry
            continue
        n_positive = sum(y for _, y in pairs)
        entry["n_positive"] = n_positive

        # A market whose outcome never varied cannot be judged at all. AUC is
        # undefined without both classes, every other statistic is trivially
        # satisfied, and the market therefore reported "healthy" - which is how
        # both_10plus ("both teams score 10+") sat on the page looking fine on
        # 495 settled predictions in which the event never once happened.
        #
        # Saying so is the point. Accuracy on a near-zero base rate is
        # meaningless in the direction that flatters: always answering "no"
        # scores 100% here, exactly the trap base_market_model.py's own
        # docstring warns about. Unmeasured must never render as passing.
        if n_positive == 0 or n_positive == n:
            entry["verdict"] = (f"the outcome never varied across {n} settled predictions "
                                f"- nothing to judge the ranking against")
            entry["judgeable"] = False
            entry["observed_rate"] = round(n_positive / n, 4)
            entry["predicted_mean"] = round(sum(p for p, _ in pairs) / n, 4)
            report[market] = entry
            continue

        # Both classes present, but too few of the rarer one for a rank
        # statistic to mean anything. team_10plus scored 0.642 on THREE positive
        # cases in 495 - a number that moves wildly on one result.
        if min(n_positive, n - n_positive) < MIN_MINORITY_CLASS:
            entry["judgeable"] = False

        predicted_mean = sum(p for p, _ in pairs) / n
        observed_rate = sum(y for _, y in pairs) / n
        entry["predicted_mean"] = round(predicted_mean, 3)
        entry["observed_rate"] = round(observed_rate, 3)
        entry["calibration_error"] = round(abs(predicted_mean - observed_rate), 4)
        live_auc = _auc(pairs)
        entry["live_auc"] = round(live_auc, 3) if live_auc is not None else None

        problems = []
        if entry["calibration_error"] > MAX_LIVE_CALIBRATION_ERROR:
            problems.append(
                f"predicts {predicted_mean:.1%} against an observed {observed_rate:.1%}")
        registry_row = trained.get(market)
        if registry_row and registry_row["roc_auc"] and live_auc is not None:
            drop = float(registry_row["roc_auc"]) - live_auc
            entry["trained_auc"] = round(float(registry_row["roc_auc"]), 3)
            entry["auc_drop"] = round(drop, 3)
            if drop > MAX_AUC_DROP:
                problems.append(f"AUC {live_auc:.3f} live against {registry_row['roc_auc']:.3f} at training")
        if live_auc is not None and live_auc < 0.5:
            problems.append(f"live AUC {live_auc:.3f} is worse than a coin flip")
        if entry.get("judgeable") is False:
            minority = min(n_positive, n - n_positive)
            entry["verdict"] = (f"only {minority} of {n} settled predictions went the rarer way "
                                f"- the ranking figure is noise at that sample")
            entry["degraded"] = False
        else:
            entry["judgeable"] = True
            entry["verdict"] = "; ".join(problems) if problems else "healthy"
            entry["degraded"] = bool(problems)
        report[market] = entry

    degraded = [m for m, e in report.items() if e.get("degraded")]
    if degraded:
        for market in degraded:
            logger.warning("model_auditor: %s DEGRADED - %s", market, report[market]["verdict"])
    else:
        logger.info("model_auditor: %d markets checked, none degraded", len(report))

    retired = retire_worse_than_random(report) if retire else []
    return {"markets": report, "degraded": degraded, "retired": retired, "window_days": days}


def retire_worse_than_random(report: dict, conn=None) -> list[str]:
    """Deactivate any live model whose LIVE ranking is worse than a coin flip.

    This is the step that turns the platform from a chain into a loop. Every
    other part already fed forwards - sources into features, features into
    models, models into predictions - and nothing fed back. A model could decay
    indefinitely and the only consequence was a line in a log file that nobody
    reads at three in the morning.

    Deliberately narrow. The only automatic action is retirement, and only on
    live AUC below 0.5, which is not a judgement call: it means the model ranks
    matches WORSE than random, so its output is actively misleading rather than
    merely weak. Calibration drift and an AUC drop against training are still
    reported and still left to a human, because both can be a temporary run of
    unusual results rather than a broken model.

    Retiring is safe because it is reversible and because nothing is left
    guessing: models/base_market_model.py::load_active_model falls back to a
    labeled baseline or omits the market, and the next retrain can deploy a
    replacement over the top. scripts/reconcile_model_registry.py already exists
    to undo this if it fires wrongly - a market retired on 2,055 training rows
    was reactivated by it once the model was retrained on 80,394.
    """
    doomed = [
        market for market, entry in report.items()
        if entry.get("live_auc") is not None
        and entry["live_auc"] < WORSE_THAN_RANDOM_AUC
        and entry.get("settled", 0) >= MIN_SETTLED_TO_RETIRE
    ]
    if not doomed:
        return []

    # Same borrow-or-own convention as core/quota_tracker.py: close only what we
    # opened, so a caller (or a test) can pass its own connection in.
    own_conn = conn is None
    conn = conn or get_connection()
    try:
        retired = []
        for market in doomed:
            changed = conn.execute(
                "UPDATE model_registry SET is_active=0, notes = COALESCE(notes,'') || ? "
                "WHERE market=? AND is_active=1",
                (f" | auto-retired by model_auditor: live AUC "
                 f"{report[market]['live_auc']} over {report[market]['settled']} settled predictions",
                 market),
            ).rowcount
            if changed:
                retired.append(market)
                logger.error("model_auditor: RETIRED %s - live AUC %.3f over %d settled predictions "
                             "is worse than random, so it is no longer served",
                             market, report[market]["live_auc"], report[market]["settled"])
        conn.commit()
        return retired
    finally:
        if own_conn:
            conn.close()


if __name__ == "__main__":
    import json
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(audit(), indent=2))
