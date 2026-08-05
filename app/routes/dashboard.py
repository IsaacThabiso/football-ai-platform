"""Main dashboard - upcoming matches with predictions, organized into
market-family tabs instead of one unreadable wide table. Read-only against
predictions - see CLAUDE.md."""

from flask import Blueprint, render_template, request

from core.db import get_connection
from features.team_features import finished_match_counts
from models.market_registry import registry as market_registry

bp = Blueprint("dashboard", __name__)

# Below this many prior matches for a side, its form features are averages over
# too little to mean anything. Chosen from the measured distribution: teams
# under 5 matches were 65% of the table and their features were indistinguishable
# from league defaults.
THIN_HISTORY_MATCHES = 5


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
            "SELECT m.id, m.match_date, m.home_team_id, m.away_team_id, "
            "       ht.name AS home_name, at.name AS away_name, l.display_name AS league_name "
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

        # One aggregate query for every team's finished-match count, rather than
        # two counts per fixture - the per-fixture version took 33s across a
        # 200-row dashboard.
        # Scoped to the teams on this page. Unscoped it aggregates 225,214
        # matches across 4,472 teams - 23.9 seconds measured, for about 400 of
        # them.
        history_counts = finished_match_counts(
            conn, [m["home_team_id"] for m in matches] + [m["away_team_id"] for m in matches])

        markets = market_registry.by_category(category)
        market_names = [m.name for m in markets]

        # Every fixture's predictions in ONE query, not one query per fixture.
        # The per-fixture version ran a windowed scan over 27,004 predictions
        # 200 times and took the dashboard to 49 seconds - past the point where
        # a deploy host's load balancer returns 502 instead of the page. It is
        # the same N+1 the comment above records fixing for history counts, left
        # in place one loop further down.
        by_match: dict[int, dict[str, float]] = {}
        if market_names and matches:
            match_ids = [m["id"] for m in matches]
            id_marks = ",".join("?" * len(match_ids))
            market_marks = ",".join("?" * len(market_names))
            for p in conn.execute(
                f"""
                SELECT match_id, market, predicted_probability FROM (
                    SELECT match_id, market, predicted_probability,
                           ROW_NUMBER() OVER (
                               PARTITION BY match_id, market ORDER BY created_at DESC) AS rn
                    FROM predictions
                    WHERE match_id IN ({id_marks}) AND market IN ({market_marks})
                ) WHERE rn = 1
                """,
                match_ids + market_names,
            ):
                by_match.setdefault(p["match_id"], {})[p["market"]] = p["predicted_probability"]

        rows = []
        for match in matches:
            rows.append({
                "match": match,
                "predictions": by_match.get(match["id"], {}),
                # Number of finished matches behind the weaker side's features.
                # A model trained on form averages cannot say much about a team
                # with three prior results, and the page should not present that
                # with the same confidence as a fully-backed number.
                "history": {
                    "home": history_counts.get(match["home_team_id"], 0),
                    "away": history_counts.get(match["away_team_id"], 0),
                    "min": min(history_counts.get(match["home_team_id"], 0),
                               history_counts.get(match["away_team_id"], 0)),
                },
            })

        leagues = conn.execute(
            "SELECT id, display_name FROM leagues WHERE is_active=1 ORDER BY tier, display_name"
        ).fetchall()
    finally:
        conn.close()

    return render_template(
        "dashboard.html", rows=rows, markets=markets, categories=CATEGORIES, category_labels=CATEGORY_LABELS,
        active_category=category, leagues=leagues, active_league=league_filter,
        thin_history=THIN_HISTORY_MATCHES,
        n_thin=sum(1 for r in rows if r["history"]["min"] < THIN_HISTORY_MATCHES),
    )
