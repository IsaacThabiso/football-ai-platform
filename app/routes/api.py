"""JSON API endpoints."""

from flask import Blueprint, jsonify

from app import readiness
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


@bp.route("/ready")
def ready():
    """Whether this process is warm enough to be SENT traffic.

    Distinct from /health, and the distinction is load-bearing. /health is
    liveness: the process is up and its database answers, true from the first
    moment it accepts connections, and a supervisor restarts it when that fails.
    This is readiness: the expensive caches behind /features (~53s cold) and
    /leagues (~16s) have been built, so a request routed here will not sit for
    over a minute.

    Never use this as a liveness probe. A warm-up that takes two minutes would
    look like two minutes of failure, and the restart would begin the warm-up
    again from the top.

    A warm-up that FAILED still counts as ready, reported under `degraded`. The
    cache is cold and the page is slow, but the process serves - and refusing
    traffic permanently over a slow page is worse than the slow page.
    """
    state = readiness.snapshot()
    # 503 rather than 200-with-a-flag: a load balancer reads the status code,
    # not the body.
    return jsonify(state), (200 if state["ready"] else 503)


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
