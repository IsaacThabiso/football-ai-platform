"""JSON API endpoints."""

from flask import Blueprint, jsonify

from core.db import get_connection

bp = Blueprint("api", __name__, url_prefix="/api/v1")


@bp.route("/health")
def health():
    """Whether this process can actually SERVE, not merely whether it replied.

    Returning a constant made this endpoint worthless as a liveness signal: a
    Flask process with an unreachable or locked database answers it perfectly
    while every real page 500s. The scheduler learned the same lesson - its
    supervisor watches whether the job queue drains, not whether the process
    exists - so the web check touches the one dependency that actually fails.

    Deliberately the cheapest possible query. A health check that is expensive
    becomes a way to fall over under load.
    """
    try:
        conn = get_connection()
        try:
            conn.execute("SELECT 1 FROM matches LIMIT 1").fetchone()
        finally:
            conn.close()
    except Exception as exc:
        # 503, not 500: this is "temporarily cannot serve", which is what a
        # supervisor should act on.
        return jsonify({"status": "unhealthy", "error": f"{type(exc).__name__}: {exc}"}), 503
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
