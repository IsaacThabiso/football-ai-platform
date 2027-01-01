"""Deactivate live models that cannot discriminate between matches.

models/trainer.py now refuses to deploy anything below MIN_ROC_AUC, but that
gate only applies at training time - models trained before it existed are still
active. Four of them scored BELOW 0.5, meaning their ranking of matches was
worse than random, and the site presented their output as confident percentages.

Deactivating rather than deleting: the row stays in model_registry as a record
of what was tried and how it scored, and the .joblib file is left on disk. A
market with no active model falls back to the Poisson baseline in
scheduler/jobs.py::_compute_one_market, or is simply skipped - both of which are
honest, unlike a worse-than-random number.

Idempotent; safe to re-run.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.db import get_connection  # noqa: E402
from models.trainer import MIN_ROC_AUC  # noqa: E402


def retire(dry_run: bool = False) -> list[dict]:
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT id, market, roc_auc, brier_score, calibration_error FROM model_registry "
            "WHERE is_active=1 AND roc_auc IS NOT NULL AND roc_auc < ?",
            (MIN_ROC_AUC,),
        ).fetchall()
        found = [dict(r) for r in rows]
        if not dry_run and found:
            conn.executemany(
                "UPDATE model_registry SET is_active=0, "
                "notes = COALESCE(notes,'') || ' | retired: roc_auc below " + str(MIN_ROC_AUC) + "' "
                "WHERE id=?",
                [(r["id"],) for r in found],
            )
            conn.commit()
        return found
    finally:
        conn.close()


if __name__ == "__main__":
    dry = "--dry-run" in sys.argv
    retired = retire(dry_run=dry)
    verb = "would retire" if dry else "retired"
    print(f"{verb} {len(retired)} model(s) below AUC {MIN_ROC_AUC}:")
    for r in retired:
        marker = "  <-- worse than random" if r["roc_auc"] < 0.5 else ""
        print(f"  {r['market']:16s} auc={r['roc_auc']:.3f} brier={r['brier_score']:.4f}{marker}")
    if not dry:
        conn = get_connection()
        try:
            n = conn.execute("SELECT COUNT(*) c FROM model_registry WHERE is_active=1").fetchone()["c"]
            worst = conn.execute(
                "SELECT MIN(roc_auc) m FROM model_registry WHERE is_active=1 AND roc_auc IS NOT NULL"
            ).fetchone()["m"]
            print(f"\n{n} models remain active; worst surviving AUC = {worst}")
        finally:
            conn.close()
