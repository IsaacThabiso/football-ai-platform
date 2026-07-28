"""JSON API endpoints."""

from flask import Blueprint, jsonify

from core.db import get_connection

bp = Blueprint("api", __name__, url_prefix="/api/v1")


@bp.route("/health")
def health():
    return jsonify({"status": "ok"})


@bp.route("/status")
def status():
    conn = get_connection()
    try:
        counts = {
            row["name"]: conn.execute(f"SELECT COUNT(*) AS c FROM {row['name']}").fetchone()["c"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
        }
        last_jobs = conn.execute(
            "SELECT provider_name, MAX(called_at) AS last_call FROM api_usage_log GROUP BY provider_name "
            "ORDER BY last_call DESC LIMIT 10"
        ).fetchall()
    finally:
        conn.close()
    return jsonify({
        "row_counts": counts,
        "recent_provider_activity": [dict(r) for r in last_jobs],
    })
