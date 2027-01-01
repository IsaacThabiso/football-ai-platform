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
import math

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
# misleading, not merely weak. This is the only condition that triggers
# automatic retirement, and it must be established rather than merely observed:
# see AUC_CONFIDENCE_Z.
WORSE_THAN_RANDOM_AUC = 0.50

# ...but only on a sample large enough that 0.49 is not just a bad fortnight.
# Deliberately well above MIN_SETTLED_TO_JUDGE: reporting drift on 100 settled
# predictions is useful, pulling a model off the site on 100 is not.
MIN_SETTLED_TO_RETIRE = 200

# A raw row count is the WRONG statistic for "is this figure trustworthy", and
# using it alone was letting the auditor state as fact things the sample could
# not support. What decides how precise an AUC is, is the count of the RARER
# class, not the number of rows:
#
#   sh_over_05     156 settled, 36 negatives -> SE 0.055
#   combined_7plus 437 settled, 22 positives -> SE 0.064
#
# The market with nearly three times the rows has the WIDER interval, yet only
# it cleared MIN_SETTLED_TO_RETIRE. So sh_over_05 was reported as "worse than a
# coin flip" on an AUC of 0.480 whose 95% interval is [0.372, 0.589] - an
# interval that comfortably contains 0.5, and contains 0.589 too. The honest
# reading of that sample is that it does not know.
#
# So a sub-0.5 AUC is now claimed, and acted on, only when the whole interval
# sits below 0.5. 1.96 is the two-sided 95% normal quantile; the interval itself
# is Hanley & McNeil (1982), the standard estimator for the variance of an AUC.
#
# This is the same discipline as corners.is_validated and the incoherent-1X2
# exclusion above: a reading that cannot support a claim is not evidence for it.
AUC_CONFIDENCE_Z = 1.96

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


def _auc_standard_error(pairs: list[tuple[float, int]], auc: float) -> float | None:
    """Standard error of an AUC, by Hanley & McNeil (1982).

    An AUC without one is a number pretending to be a measurement. The estimator
    treats the two classes separately, which is exactly why it catches what a
    row count misses: 437 rows carrying 22 positives are less informative about
    ranking than 156 rows carrying 36 negatives, because every ranking
    comparison needs one of each.
    """
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    q1 = auc / (2.0 - auc)
    q2 = 2.0 * auc * auc / (1.0 + auc)
    variance = (auc * (1.0 - auc)
                + (n_pos - 1) * (q1 - auc * auc)
                + (n_neg - 1) * (q2 - auc * auc)) / (n_pos * n_neg)
    return math.sqrt(variance) if variance > 0 else 0.0


def _is_worse_than_random(entry: dict) -> bool:
    """Whether a market's ranking is ESTABLISHED to be worse than a coin flip.

    Not `live_auc < 0.5`. That comparison reads a point estimate as if it were
    the truth, and on the samples this platform actually accumulates it is
    usually asking more of the data than the data can answer. The whole 95%
    interval has to clear 0.5 before the claim is made or acted on.
    """
    auc, se = entry.get("live_auc"), entry.get("auc_standard_error")
    if auc is None or se is None:
        return False
    return auc + AUC_CONFIDENCE_Z * se < WORSE_THAN_RANDOM_AUC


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
        if live_auc is not None:
            se = _auc_standard_error(pairs, live_auc)
            if se is not None:
                # Stored unrounded: the retirement decision compares
                # auc + 1.96*se against 0.5, and rounding both ends of that
                # first is how a borderline model gets decided by the third
                # decimal place.
                entry["auc_standard_error"] = se
                # A normal approximation, so on a tiny minority class it can
                # run past the [0, 1] an AUC actually lives in - combined_10plus
                # reports [0.207, 1.043] on TWO positives. Deliberately not
                # clamped: an interval wider than the entire range of the
                # statistic is the clearest possible statement that the sample
                # knows nothing, and clipping it to 1.000 would dress that up as
                # a real bound. Those markets are already judgeable=False and
                # nothing decides anything from their interval.
                entry["live_auc_ci"] = [
                    round(live_auc - AUC_CONFIDENCE_Z * se, 3),
                    round(live_auc + AUC_CONFIDENCE_Z * se, 3),
                ]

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
        if _is_worse_than_random(entry):
            lo, hi = entry["live_auc_ci"]
            problems.append(f"live AUC {live_auc:.3f} (95% CI {lo:.3f}-{hi:.3f}) is worse "
                            f"than a coin flip")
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
        # judgeable is False on a market whose rarer outcome occurred fewer than
        # MIN_MINORITY_CLASS times, and audit() says so in as many words: "the
        # ranking figure is noise at that sample". This gate did not consult it,
        # so the auditor could retire a model on precisely the figure it had
        # just called noise - combined_10plus sits at 290 settled predictions
        # carrying TWO positives, comfortably past MIN_SETTLED_TO_RETIRE, and
        # one more result either way moves its AUC across 0.5.
        if entry.get("judgeable") is True
        # ...and the interval, not the point estimate. See AUC_CONFIDENCE_Z.
        and _is_worse_than_random(entry)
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
