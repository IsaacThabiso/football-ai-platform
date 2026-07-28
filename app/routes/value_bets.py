"""Model-vs-bookmaker edge detection. Honestly shows 'no market to compare'
for markets with no bookmaker equivalent (team_Nplus, both_10plus) rather than
hiding them or pretending they're comparable."""

from flask import Blueprint, render_template

from core.db import get_connection
from models.market_registry import registry as market_registry

bp = Blueprint("value_bets", __name__)

EDGE_THRESHOLD = 0.10
MIN_HISTORY_MATCHES = 3


def _implied_prob_from_odds(decimal_odds: float) -> float:
    return 1.0 / decimal_odds if decimal_odds and decimal_odds > 0 else 0.0


@bp.route("/value-bets")
def value_bets():
    conn = get_connection()
    try:
        latest_preds = conn.execute(
            """
            SELECT p.match_id, p.market, p.predicted_probability, m.match_date,
                   ht.name AS home_name, at.name AS away_name, ht.id AS home_id, at.id AS away_id
            FROM (
                SELECT *, ROW_NUMBER() OVER (PARTITION BY match_id, market ORDER BY created_at DESC) AS rn
                FROM predictions
            ) p
            JOIN matches m ON m.id = p.match_id
            JOIN teams ht ON ht.id = m.home_team_id JOIN teams at ON at.id = m.away_team_id
            WHERE p.rn = 1 AND m.status='SCHEDULED' AND date(m.match_date) BETWEEN date('now') AND date('now', '+14 days')
            """
        ).fetchall()

        edges = []
        skipped_no_odds_market = 0
        for row in latest_preds:
            market = market_registry.get(row["market"])
            if market.exclude_from_value_bets or market.ui_treatment == "novelty_longshot":
                skipped_no_odds_market += 1
                continue

            for side, team_id in (("home", row["home_id"]), ("away", row["away_id"])):
                count_row = conn.execute(
                    "SELECT COUNT(*) AS c FROM matches WHERE (home_team_id=? OR away_team_id=?) AND status='FINISHED'",
                    (team_id, team_id),
                ).fetchone()
                if count_row["c"] < MIN_HISTORY_MATCHES:
                    break
            else:
                odds_row = conn.execute(
                    "SELECT odds_value FROM odds WHERE match_id=? AND market=? ORDER BY fetched_at DESC LIMIT 1",
                    (row["match_id"], row["market"]),
                ).fetchone()
                if not odds_row:
                    continue
                implied = _implied_prob_from_odds(odds_row["odds_value"])
                edge = row["predicted_probability"] - implied
                if abs(edge) >= EDGE_THRESHOLD:
                    edges.append({
                        "match_date": row["match_date"], "home_name": row["home_name"], "away_name": row["away_name"],
                        "market": market.display_name, "model_prob": row["predicted_probability"],
                        "implied_prob": implied, "edge": edge,
                    })

        edges.sort(key=lambda e: abs(e["edge"]), reverse=True)
        edges = edges[:50]
    finally:
        conn.close()

    return render_template("value_bets.html", edges=edges, skipped_no_odds_market=skipped_no_odds_market)
