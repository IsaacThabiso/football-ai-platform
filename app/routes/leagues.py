"""The full league registry - transparency page making 'which leagues actually
have data' visible instead of assumed."""

from flask import Blueprint, render_template, request

from core.db import get_connection

bp = Blueprint("leagues", __name__)


@bp.route("/leagues")
def leagues():
    tier_filter = request.args.get("tier", "")
    q = request.args.get("q", "").strip()

    conn = get_connection()
    try:
        query = (
            "SELECT l.id, l.display_name, l.country, l.tier, l.gender, l.age_group, l.category, l.is_active, "
            "COALESCE(lrs.coverage_status, 'unknown') AS coverage_status, "
            "(SELECT COUNT(*) FROM matches m WHERE m.league_id = l.id) AS match_count "
            "FROM leagues l LEFT JOIN league_refresh_state lrs ON lrs.league_id = l.id WHERE 1=1 "
        )
        params: list = []
        if tier_filter:
            query += "AND l.tier=? "
            params.append(tier_filter)
        if q:
            query += "AND (l.display_name LIKE ? OR l.country LIKE ?) "
            params += [f"%{q}%", f"%{q}%"]
        query += "ORDER BY l.tier ASC, l.country ASC, l.name ASC LIMIT 500"
        rows = conn.execute(query, params).fetchall()

        counts = conn.execute("SELECT tier, COUNT(*) AS c FROM leagues GROUP BY tier ORDER BY tier").fetchall()
    finally:
        conn.close()

    return render_template("leagues.html", rows=rows, counts=counts, active_tier=tier_filter, q=q)
