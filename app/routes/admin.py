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

# (label, badge css class) - ordered by how the row should actually read.
_STATUS_LABELS = {
    "live": ("live", "good"),
    "no_key": ("no key", "warn"),
    "best_effort": ("best effort", "warn"),
    "untested": ("untested", "warn"),
    "disabled": ("disabled", "bad"),
}


def _effective_status(provider) -> str:
    """What this provider is actually doing, not just what it's declared as.

    A provider can be `status: active` in providers.yaml while holding no key -
    correct semantically (the tier is a trust statement, not a readiness one),
    but shown side by side it looked like an error. "no key" is the honest
    label: nothing is broken, it simply isn't set up.
    """
    if not provider.is_configured:
        return "no_key"
    if provider.status in ("active",):
        return "live"
    if provider.status in ("best_effort", "untested"):
        return provider.status
    return "disabled"


@bp.route("/providers")
def providers():
    conn = get_connection()
    try:
        rows = []
        for p in sorted(provider_registry.all(), key=lambda x: x.priority):
            # Excludes `incompatible` - a signature mismatch means the router
            # offered this provider a call it cannot serve, not that the
            # provider failed. Counting those made SportsDataIO's "last call"
            # read as an error 325 times a day while its four keys were fine,
            # and a real outage would have been indistinguishable from it.
            last_call = conn.execute(
                "SELECT called_at, status FROM api_usage_log "
                "WHERE provider_name=? AND status != 'incompatible' "
                "ORDER BY called_at DESC LIMIT 1",
                (p.name,),
            ).fetchone()
            # Surfaced separately: a provider only ever called incompatibly is
            # not broken, but it IS misrouted, and that is worth seeing.
            incompatible = conn.execute(
                "SELECT COUNT(*) FROM api_usage_log WHERE provider_name=? AND status='incompatible' "
                "AND called_at > datetime('now','-1 day')",
                (p.name,),
            ).fetchone()[0]
            rows.append({
                "name": p.name, "display_name": p.display_name, "status": p.status,
                "configured": p.is_configured, "priority": p.priority,
                "capabilities": ", ".join(p.capabilities),
                "quota": remaining_quota_summary(p, conn),
                "n_keys": len(p.all_api_keys),
                # `status` is the declared trust tier and `is_configured` is
                # "has a key" - both true statements, but rendering the tier
                # alone put a green "active" pill next to "Configured: no",
                # which reads as a contradiction. This collapses them into the
                # one thing that actually matters: is this usable right now?
                "effective_status": _effective_status(p),
                "last_call_at": last_call["called_at"] if last_call else None,
                "last_call_status": last_call["status"] if last_call else None,
                "incompatible_24h": incompatible,
            })
    finally:
        conn.close()

    latest_report = None
    report_files = sorted(glob.glob(str(REPORTS_DIR / "api_key_test_*.json")))
    if report_files:
        with open(report_files[-1], "r", encoding="utf-8") as f:
            latest_report = json.load(f)

    return render_template(
        "admin_providers.html", rows=rows, latest_report=latest_report, status_labels=_STATUS_LABELS
    )


@bp.route("/trigger/<job_name>", methods=["POST"])
def trigger(job_name: str):
    """Fire one scheduled job by hand.

    Dispatches against scheduler/job_table.py rather than a hardcoded name map
    of its own. The old map listed 11 of the 26 jobs and mapped route names to
    function names by hand, so every job added since was untriggerable from
    here and nobody would have noticed. Running through run_job() also means a
    manually triggered job is recorded in job_runs exactly like a scheduled
    one - otherwise triggering something by hand would leave the freshness
    check still reporting it as never having run.
    """
    import ingestion.providers  # noqa: F401
    from scheduler import job_table
    from scheduler.scheduler_app import run_job

    try:
        job = job_table.get(job_name)
    except KeyError:
        return jsonify({"error": f"unknown job {job_name!r}",
                        "known": sorted(job_table.BY_ID)}), 404

    threading.Thread(target=run_job, args=(job,), daemon=True).start()
    return jsonify({"status": "triggered", "job": job_name})
