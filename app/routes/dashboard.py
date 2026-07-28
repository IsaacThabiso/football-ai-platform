"""Main dashboard - upcoming matches with predictions, organized into
market-family tabs instead of one unreadable wide table. Read-only against
predictions - see CLAUDE.md."""

from flask import Blueprint, render_template, request

from core.db import get_connection
from models.market_registry import registry as market_registry

bp = Blueprint("dashboard", __name__)

CATEGORIES = ["combined_goals", "team_goals", "novelty", "btts", "result_1x2", "corners"]
CATEGORY_LABELS = {
    "combined_goals": "Match Total Goals", "team_goals": "Team Goal Spikes", "novelty": "Novelty Markets",
    "btts": "Both Teams To Score", "result_1x2": "1X2", "corners": "Corners",
}


@bp.route("/")
@bp.route("/dashboard")
def dashboard():
    category = request.args.get("category", "combined_goals")
    league_filter = request.args.get("league")

    conn = get_connection()
    try:
        query = (
            "SELECT m.id, m.match_date, ht.name AS home_name, at.name AS away_name, l.display_name AS league_name "
            "FROM matches m JOIN teams ht ON ht.id=m.home_team_id JOIN teams at ON at.id=m.away_team_id "
            "LEFT JOIN leagues l ON l.id=m.league_id "
            "WHERE m.status='SCHEDULED' AND date(m.match_date) BETWEEN date('now') AND date('now', '+14 days') "
        )
        params: list = []
        if league_filter:
            query += "AND m.league_id=? "
            params.append(league_filter)
        query += "ORDER BY m.match_date ASC LIMIT 200"
        matches = conn.execute(query, params).fetchall()

        markets = market_registry.by_category(category)
        market_names = [m.name for m in markets]

        rows = []
        for match in matches:
            pred_map = {}
            if market_names:
                placeholders = ",".join("?" * len(market_names))
                preds = conn.execute(
                    f"""
                    SELECT market, predicted_probability FROM (
                        SELECT market, predicted_probability,
                               ROW_NUMBER() OVER (PARTITION BY market ORDER BY created_at DESC) AS rn
                        FROM predictions WHERE match_id=? AND market IN ({placeholders})
                    ) WHERE rn = 1
                    """,
                    [match["id"]] + market_names,
                ).fetchall()
                pred_map = {p["market"]: p["predicted_probability"] for p in preds}
            rows.append({"match": match, "predictions": pred_map})

        leagues = conn.execute(
            "SELECT id, display_name FROM leagues WHERE is_active=1 ORDER BY tier, display_name"
        ).fetchall()
    finally:
        conn.close()

    return render_template(
        "dashboard.html", rows=rows, markets=markets, categories=CATEGORIES, category_labels=CATEGORY_LABELS,
        active_category=category, leagues=leagues, active_league=league_filter,
    )
