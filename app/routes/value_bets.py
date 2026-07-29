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

        # One aggregate query for every team's FINISHED-match count, instead of
        # up to 2 COUNT(*) queries per prediction row below - confirmed live
        # that EXPLAIN QUERY PLAN can't use the composite home/away indexes for
        # an (home_team_id=? OR away_team_id=?) condition, so at real
        # prediction volume (~9,700 rows in the 14-day window) the per-row
        # version made this route hang for minutes instead of loading.
        team_history_counts: dict[int, int] = {}
        for row in conn.execute(
            "SELECT team_id, COUNT(*) AS c FROM ("
            "  SELECT home_team_id AS team_id FROM matches WHERE status='FINISHED'"
            "  UNION ALL"
            "  SELECT away_team_id AS team_id FROM matches WHERE status='FINISHED'"
            ") GROUP BY team_id"
        ):
            team_history_counts[row["team_id"]] = row["c"]

        # Same fix, same reason, for odds: batch the latest odds_value per
        # (match_id, market) in one query scoped to just this window's ~500-900
        # matches, instead of one indexed-but-still-a-separate-round-trip query
        # per prediction row (odds is an append-only time series, 288k+ rows
        # and growing, so this must stay scoped rather than scan the whole table).
        match_ids = list({row["match_id"] for row in latest_preds})
        odds_lookup: dict[tuple[int, str], float] = {}
        if match_ids:
            placeholders = ",".join("?" * len(match_ids))
            for row in conn.execute(
                f"SELECT match_id, market, odds_value FROM ("
                f"  SELECT match_id, market, odds_value,"
                f"         ROW_NUMBER() OVER (PARTITION BY match_id, market ORDER BY fetched_at DESC) AS rn"
                f"  FROM odds WHERE match_id IN ({placeholders})"
                f") WHERE rn = 1",
                match_ids,
            ):
                odds_lookup[(row["match_id"], row["market"])] = row["odds_value"]

        edges = []
        skipped_no_odds_market = 0
        for row in latest_preds:
            market = market_registry.get(row["market"])
            if market.exclude_from_value_bets or market.ui_treatment == "novelty_longshot":
                skipped_no_odds_market += 1
                continue

            thin_history = any(
                team_history_counts.get(team_id, 0) < MIN_HISTORY_MATCHES
                for team_id in (row["home_id"], row["away_id"])
            )
            if thin_history:
                continue

            odds_value = odds_lookup.get((row["match_id"], row["market"]))
            if odds_value is None:
                continue
            implied = _implied_prob_from_odds(odds_value)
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
