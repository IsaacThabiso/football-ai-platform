"""Provider/quota status + dev-convenience job triggers. Triggering a job runs
it in a background thread so the request returns immediately - fine for a
single-user local app, not gated behind auth since it's localhost-only."""

import glob
import json
import threading
from pathlib import Path

from flask import Blueprint, jsonify, render_template

from core.db import get_connection
from core.provider_registry import registry as provider_registry
from core.quota_tracker import remaining_quota_summary

bp = Blueprint("admin", __name__, url_prefix="/admin")

REPORTS_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "reports"


@bp.route("/providers")
def providers():
    conn = get_connection()
    try:
        rows = []
        for p in sorted(provider_registry.all(), key=lambda x: x.priority):
            last_call = conn.execute(
                "SELECT called_at, status FROM api_usage_log WHERE provider_name=? ORDER BY called_at DESC LIMIT 1",
                (p.name,),
            ).fetchone()
            rows.append({
                "name": p.name, "display_name": p.display_name, "status": p.status,
                "configured": p.is_configured, "priority": p.priority,
                "capabilities": ", ".join(p.capabilities),
                "quota": remaining_quota_summary(p, conn),
                "last_call_at": last_call["called_at"] if last_call else None,
                "last_call_status": last_call["status"] if last_call else None,
            })
    finally:
        conn.close()

    latest_report = None
    report_files = sorted(glob.glob(str(REPORTS_DIR / "api_key_test_*.json")))
    if report_files:
        with open(report_files[-1], "r", encoding="utf-8") as f:
            latest_report = json.load(f)

    return render_template("admin_providers.html", rows=rows, latest_report=latest_report)


_JOB_NAMES = {
    "tier1_fixtures": "job_ingest_tier1_tier2_fixtures", "tier3_4_rotation": "job_rotate_tier3_tier4",
    "update_results": "job_update_results", "settle_predictions": "job_settle_predictions",
    "ingest_corners": "job_ingest_corners", "ingest_odds": "job_ingest_odds",
    "standings_tier1": "job_refresh_standings_tier1", "mismatch_scan": "job_run_standings_mismatch_scan",
    "squads_player_stats": "job_ingest_squads_and_player_stats", "generate_predictions": "job_generate_predictions",
    "retrain_models": "job_retrain_models",
}


@bp.route("/trigger/<job_name>", methods=["POST"])
def trigger(job_name: str):
    if job_name not in _JOB_NAMES:
        return jsonify({"error": f"unknown job {job_name!r}"}), 404

    import ingestion.providers  # noqa: F401
    from scheduler import jobs

    func = getattr(jobs, _JOB_NAMES[job_name])
    threading.Thread(target=func, daemon=True).start()
    return jsonify({"status": "triggered", "job": job_name})
