"""Standings-mismatch fixtures - top-3-vs-bottom-3 flags, cross-displayed with
goal-spike probabilities from the same matches (same rank_gap value feeds
both the rule and the classifiers, by design)."""

from flask import Blueprint, render_template

from core.db import get_connection

bp = Blueprint("mismatches", __name__)

GOAL_SPIKE_MARKETS = ["combined_7plus", "combined_10plus", "team_7plus", "team_10plus"]


@bp.route("/mismatches")
def mismatches():
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT sm.match_id, sm.top_team_rank, sm.bottom_team_rank, sm.table_size, sm.snapshot_date,
                   m.match_date, l.display_name AS league_name,
                   topt.name AS top_team_name, bott.name AS bottom_team_name,
                   ht.id AS home_id, topt.id AS top_id
            FROM standings_mismatches sm
            JOIN matches m ON m.id = sm.match_id
            JOIN leagues l ON l.id = sm.league_id
            JOIN teams topt ON topt.id = sm.top_team_id JOIN teams bott ON bott.id = sm.bottom_team_id
            JOIN teams ht ON ht.id = m.home_team_id
            WHERE m.status = 'SCHEDULED'
            ORDER BY m.match_date ASC
            """
        ).fetchall()

        results = []
        for r in rows:
            preds = conn.execute(
                f"""
                SELECT market, predicted_probability FROM (
                    SELECT market, predicted_probability,
                           ROW_NUMBER() OVER (PARTITION BY market ORDER BY created_at DESC) AS rn
                    FROM predictions WHERE match_id=? AND market IN ({','.join('?' * len(GOAL_SPIKE_MARKETS))})
                ) WHERE rn = 1
                """,
                [r["match_id"]] + GOAL_SPIKE_MARKETS,
            ).fetchall()
            home_is_top = r["home_id"] == r["top_id"]
            results.append({
                "row": r,
                "home_side_label": f"{r['top_team_name']} (#{r['top_team_rank']})" if home_is_top else f"{r['bottom_team_name']} (#{r['bottom_team_rank']})",
                "away_side_label": f"{r['bottom_team_name']} (#{r['bottom_team_rank']})" if home_is_top else f"{r['top_team_name']} (#{r['top_team_rank']})",
                "predictions": {p["market"]: p["predicted_probability"] for p in preds},
            })

        # Fetched so an empty page can say WHY it's empty. The old message
        # claimed no league had a table with 8+ teams, which stopped being true
        # once standings coverage was expanded - an empty result is now usually
        # just the off-season, and saying so is more useful than implying a
        # broken pipeline.
        coverage = conn.execute(
            "SELECT COUNT(*) AS rows, COUNT(DISTINCT league_id) AS leagues FROM standings"
        ).fetchone()
    finally:
        conn.close()

    return render_template(
        "mismatches.html", results=results, goal_spike_markets=GOAL_SPIKE_MARKETS,
        standings_rows=coverage["rows"], leagues_with_tables=coverage["leagues"],
    )
