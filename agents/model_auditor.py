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


def audit(days: int = 60) -> dict:
    """Live calibration and discrimination per market, against training metrics."""
    conn = get_connection()
    report: dict[str, dict] = {}
    try:
        rows = conn.execute(
            """
            SELECT market, predicted_probability AS p, actual_outcome AS y
            FROM predictions
            WHERE actual_outcome IS NOT NULL
              AND settled_at > datetime('now', ?)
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
        entry["verdict"] = "; ".join(problems) if problems else "healthy"
        entry["degraded"] = bool(problems)
        report[market] = entry

    degraded = [m for m, e in report.items() if e.get("degraded")]
    if degraded:
        for market in degraded:
            logger.warning("model_auditor: %s DEGRADED - %s", market, report[market]["verdict"])
    else:
        logger.info("model_auditor: %d markets checked, none degraded", len(report))
    return {"markets": report, "degraded": degraded, "window_days": days}


if __name__ == "__main__":
    import json
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(audit(), indent=2))
