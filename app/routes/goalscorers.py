"""Anytime-goalscorer predictions - statistical (Poisson) model, not an LLM guess.
Read-only against player_goal_predictions; cached narrative text is written only
by the scheduler (see models/goalscorer_model.py, scheduler/jobs.py)."""

from flask import Blueprint, render_template

from core.db import get_connection

bp = Blueprint("goalscorers", __name__)


@bp.route("/goalscorers")
def goalscorers():
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT m.id AS match_id, m.match_date, ht.name AS home_name, at.name AS away_name,
                   p.name AS player_name, t.name AS player_team_name,
                   pgp.probability_score, pgp.lambda_expected_goals, pgp.rank_in_match, pgp.narrative_explanation
            FROM player_goal_predictions pgp
            JOIN matches m ON m.id = pgp.match_id
            JOIN teams ht ON ht.id = m.home_team_id JOIN teams at ON at.id = m.away_team_id
            JOIN players p ON p.id = pgp.player_id JOIN teams t ON t.id = pgp.team_id
            WHERE m.status='SCHEDULED' AND date(m.match_date) BETWEEN date('now') AND date('now', '+14 days')
              AND pgp.rank_in_match <= 3
            ORDER BY m.match_date ASC, pgp.rank_in_match ASC
            """
        ).fetchall()

        matches: dict[int, dict] = {}
        for r in rows:
            matches.setdefault(r["match_id"], {
                "match_date": r["match_date"], "home_name": r["home_name"], "away_name": r["away_name"], "players": [],
            })["players"].append(r)
    finally:
        conn.close()

    return render_template("goalscorers.html", matches=list(matches.values()))
