"""One-time bootstrap training run, so a fresh install is not left with zero
working models. Run once after backfill_legacy_history.py populates real match
history.

Largely redundant now: scheduler.jobs.job_retrain_models trains immediately when
model_registry is empty rather than waiting out an interval, and main.py
bootstraps models on boot. Kept for a manual first run without starting the
scheduler.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.trainer import train_all_markets


def main():
    print("Training all markets from currently available FINISHED match history...\n")
    results = train_all_markets()
    trained = [r for r in results if r.get("trained")]
    skipped = [r for r in results if not r.get("trained")]

    for r in results:
        if r.get("trained"):
            metrics = {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()
                       if k not in ("market", "trained", "deployed")}
            print(f"  [OK] {r['market']:<20} deployed={r['deployed']}  {metrics}")
        else:
            print(f"  [SKIP] {r['market']:<20} {r.get('reason')} (pos={r.get('n_positive')}, neg={r.get('n_negative')})")

    print(f"\n{len(trained)} markets trained, {len(skipped)} skipped (insufficient data).")


if __name__ == "__main__":
    main()
