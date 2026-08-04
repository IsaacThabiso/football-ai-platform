"""Rebuild model_registry from the artifacts that are actually being served.

models/trainer.py used to call model.save() BEFORE writing the registry row, so
a failed registry write left a deployed model with no record of it. That is not
hypothetical: the 2026-08-03 retrain finished all 32 markets, but the scheduler
restarted at 16:09 and started competing for the single SQLite writer again -
from 16:44 onward every registry INSERT lost the race and was swallowed by the
per-market `except` in train_all_markets, while the .joblib landed on disk
regardless. The result was 30 artifacts against 13 active rows, plus 7 active
rows describing an older, worse model than the file beside them (corners_95's
row said n_train=2,055 / auc=0.548 while the file held n_train=80,394 /
auc=0.557).

That mattered little while scheduler/jobs.py loaded models by filename. Now that
model_registry is the authority on what may serve, an unrecorded artifact means
the market goes dark - so the lost rows have to be recovered rather than
shrugged at.

Every artifact carries the metrics from its own training run in the joblib blob,
so this replays exactly what train_market would have written, and re-applies the
same MAX_CALIBRATION_ERROR / MIN_ROC_AUC gates. Anything failing them is left
inactive: this repairs bookkeeping, it does not lower the bar.

Note this can legitimately REACTIVATE a market that scripts/retire_undiscriminating_models.py
turned off, when the retirement judged an older model - corners_125 was retired
at auc=0.463 on 2,055 rows and has since been retrained on 80,394 rows to 0.573.

    python -m scripts.reconcile_model_registry --dry-run
    python -m scripts.reconcile_model_registry

Idempotent; safe to re-run.
"""

import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib  # noqa: E402

from core.db import get_connection  # noqa: E402
from models.base_market_model import MODELS_DIR  # noqa: E402
from models.market_registry import registry as market_registry  # noqa: E402
from models.trainer import MAX_CALIBRATION_ERROR, MIN_ROC_AUC  # noqa: E402


def _gate_failure(metrics: dict) -> str | None:
    """The same two absolute gates train_market applies, in the same order.

    The brier-vs-incumbent regression guard is deliberately NOT applied: the
    incumbent here is the stale row this script is replacing, so comparing
    against it would be comparing the artifact to itself.
    """
    calib = metrics.get("calibration_error")
    if calib is not None and calib > MAX_CALIBRATION_ERROR:
        return f"calibration_error {calib:.3f} exceeds {MAX_CALIBRATION_ERROR}"
    auc = metrics.get("roc_auc")
    if auc is None:
        return "no roc_auc recorded - cannot verify it discriminates"
    if auc < MIN_ROC_AUC:
        return f"roc_auc {auc:.3f} below {MIN_ROC_AUC}"
    return None


def _artifact_built_at(path: Path) -> str:
    """The artifact's mtime, as UTC, to match model_registry.trained_at which is
    written by SQLite's datetime('now')."""
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def reconcile(dry_run: bool = False) -> list[dict]:
    conn = get_connection()
    try:
        active = {
            r["market"]: r
            for r in conn.execute(
                "SELECT market, n_train, roc_auc FROM model_registry WHERE is_active=1"
            )
        }

        planned: list[dict] = []
        for market in market_registry.all():
            path = MODELS_DIR / f"{market.name}.joblib"
            if not path.exists():
                continue
            metrics = joblib.load(path).get("metrics", {})
            current = active.get(market.name)

            # An active row whose n_train matches the file already describes the
            # artifact being served - nothing to repair.
            if current is not None and current["n_train"] == metrics.get("n_train"):
                continue

            blocked = _gate_failure(metrics)
            planned.append({
                "market": market.name,
                "action": "skip" if blocked else ("refresh" if current else "register"),
                "reason": blocked,
                "was_n_train": current["n_train"] if current else None,
                "was_auc": current["roc_auc"] if current else None,
                "n_train": metrics.get("n_train"),
                "roc_auc": metrics.get("roc_auc"),
                "brier_score": metrics.get("brier_score"),
                "calibration_error": metrics.get("calibration_error"),
                "metrics": metrics,
                "path": path,
            })

        if not dry_run:
            for p in planned:
                if p["action"] == "skip":
                    continue
                m = p["metrics"]
                conn.execute("UPDATE model_registry SET is_active=0 WHERE market=?", (p["market"],))
                conn.execute(
                    "INSERT INTO model_registry (market, model_path, trained_at, n_train, n_test, accuracy, "
                    "brier_score, log_loss, roc_auc, calibration_error, is_active, notes) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,1,?)",
                    (p["market"], str(p["path"]), _artifact_built_at(p["path"]), m.get("n_train"),
                     m.get("n_test"), m.get("accuracy"), m.get("brier_score"), m.get("log_loss"),
                     m.get("roc_auc"), m.get("calibration_error"),
                     f"recovered from artifact by scripts/reconcile_model_registry.py; "
                     f"calibration={m.get('calibration_method')}"),
                )
            conn.commit()
        return planned
    finally:
        conn.close()


if __name__ == "__main__":
    dry = "--dry-run" in sys.argv
    planned = reconcile(dry_run=dry)
    verb = "would" if dry else "did"

    for action, label in (("register", "registered (had no active row - market was dark)"),
                          ("refresh", "refreshed (row described an older model than the file)"),
                          ("skip", "LEFT INACTIVE (artifact fails the quality gates)")):
        rows = [p for p in planned if p["action"] == action]
        if not rows:
            continue
        print(f"\n{verb} {len(rows)}: {label}")
        for p in rows:
            auc = "None" if p["roc_auc"] is None else f"{p['roc_auc']:.3f}"
            if p["was_n_train"] is not None:
                was = f"  (was n_train={p['was_n_train']}, auc={p['was_auc']:.3f})"
            else:
                was = ""
            note = f"  {p['reason']}" if p["reason"] else ""
            print(f"  {p['market']:20s} n_train={p['n_train'] or 0:<7} auc={auc}{was}{note}")

    if not planned:
        print("model_registry already matches the artifacts on disk - nothing to do.")

    conn = get_connection()
    try:
        n = conn.execute("SELECT COUNT(*) c FROM model_registry WHERE is_active=1").fetchone()["c"]
        print(f"\n{n} model(s) active{' (unchanged - dry run)' if dry else ''}")
    finally:
        conn.close()
