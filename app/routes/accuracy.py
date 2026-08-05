"""Whether the models are actually right - the other half of /features.

/features shows what goes IN. Nothing showed whether it worked. That asymmetry
is how a model that had stopped discriminating kept being served for days: the
auditor computed the number, wrote it to a log, and no surface ever displayed
it.

Everything here is measured from SETTLED predictions - real fixtures, graded
against real results - not from the held-out slice a model reported at training
time. Held-out performance is a promise; this is the outcome.
"""

from flask import Blueprint, render_template

from agents.model_auditor import (
    MIN_SETTLED_TO_JUDGE,
    MIN_SETTLED_TO_RETIRE,
    WORSE_THAN_RANDOM_AUC,
    audit,
)
from core.db import get_connection

bp = Blueprint("accuracy", __name__)

AUDIT_WINDOW_DAYS = 60


@bp.route("/accuracy")
def accuracy():
    # audit() is read-only over settled predictions and takes no provider quota,
    # so it is safe to run per request. It does NOT retire anything here - that
    # is the scheduler's job (job_audit_models); a page load must never change
    # what the platform serves.
    report = audit(days=AUDIT_WINDOW_DAYS)["markets"]

    conn = get_connection()
    try:
        registry = {
            r["market"]: r for r in conn.execute(
                "SELECT market, is_active, n_train, roc_auc, trained_at, notes "
                "FROM model_registry WHERE id IN ("
                "  SELECT MAX(id) FROM model_registry GROUP BY market)"
            )
        }
        totals = conn.execute(
            "SELECT COUNT(*) AS predicted, "
            "  SUM(actual_outcome IS NOT NULL) AS graded, "
            "  SUM(settled_at IS NOT NULL AND actual_outcome IS NULL) AS abandoned "
            "FROM predictions"
        ).fetchone()
    finally:
        conn.close()

    rows = []
    for market in sorted(set(report) | set(registry)):
        entry = report.get(market, {})
        reg = registry.get(market)
        settled = entry.get("settled", 0)
        rows.append({
            "market": market,
            "active": bool(reg["is_active"]) if reg else False,
            "retired_by_auditor": bool(reg and not reg["is_active"]
                                       and "auto-retired" in (reg["notes"] or "")),
            "n_train": reg["n_train"] if reg else None,
            "trained_auc": reg["roc_auc"] if reg else None,
            "settled": settled,
            "n_positive": entry.get("n_positive"),
            "live_auc": entry.get("live_auc"),
            "predicted_mean": entry.get("predicted_mean"),
            "observed_rate": entry.get("observed_rate"),
            "calibration_error": entry.get("calibration_error"),
            "verdict": entry.get("verdict", "no settled predictions yet"),
            "degraded": entry.get("degraded", False),
            # Two ways to be unmeasured, and both used to render as passing:
            # too few settled results, OR enough results in which the outcome
            # barely varied. both_10plus had 495 settled predictions and ZERO
            # positive cases - always answering "no" scores 100% - and the page
            # called it healthy. The auditor decides the second condition; this
            # only has to stop treating "no problems found" as "fine".
            "judgeable": settled >= MIN_SETTLED_TO_JUDGE and entry.get("judgeable", False),
        })

    # Worst first: the reason to open this page is to find what is broken.
    rows.sort(key=lambda r: (r["live_auc"] is None, r["live_auc"] or 0))

    return render_template(
        "accuracy.html", rows=rows, totals=totals, window_days=AUDIT_WINDOW_DAYS,
        min_to_judge=MIN_SETTLED_TO_JUDGE, min_to_retire=MIN_SETTLED_TO_RETIRE,
        worse_than_random=WORSE_THAN_RANDOM_AUC,
        judgeable=sum(1 for r in rows if r["judgeable"]),
    )
