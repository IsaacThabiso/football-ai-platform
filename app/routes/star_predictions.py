"""Free-text match Q&A. Ported from the legacy /star-predictions page, but the
biggest behavior change in this rebuild: match_winner/over_7_goals/over_10_goals/
anytime-goalscorers now read the platform's own trained models and Poisson
model instead of asking an LLM to invent numbers with hardcoded confidence
constants. The LLM is only asked to phrase the already-computed numbers."""

from flask import Blueprint, render_template, request

from core.db import get_connection
from core.orchestrator import call as orchestrator_call
from models.base_market_model import MarketModel
from models.goalscorer_model import predict_match_goalscorers
from features.team_features import build_match_features

bp = Blueprint("star_predictions", __name__)

_model_cache: dict[str, MarketModel | None] = {}


def _load_model(name: str) -> MarketModel | None:
    if name not in _model_cache:
        try:
            _model_cache[name] = MarketModel.load(name)
        except FileNotFoundError:
            _model_cache[name] = None
    return _model_cache[name]


def _find_match(conn, query: str):
    words = [w for w in query.strip().split() if len(w) > 2]
    if not words:
        return None
    clauses = " OR ".join(["ht.name LIKE ? OR at.name LIKE ?"] * len(words))
    params = []
    for w in words:
        params += [f"%{w}%", f"%{w}%"]
    return conn.execute(
        f"SELECT m.id, m.match_date, ht.name AS home_name, at.name AS away_name "
        f"FROM matches m JOIN teams ht ON ht.id=m.home_team_id JOIN teams at ON at.id=m.away_team_id "
        f"WHERE m.status='SCHEDULED' AND ({clauses}) ORDER BY m.match_date ASC LIMIT 1",
        params,
    ).fetchone()


@bp.route("/star-predictions")
def star_predictions():
    query = request.args.get("query", "").strip()
    result = None

    if query:
        conn = get_connection()
        try:
            match = _find_match(conn, query)
            if match:
                features = build_match_features(conn, match["id"])

                probs = {}
                for market_name in ("home_win", "draw", "away_win", "combined_7plus", "combined_10plus", "btts"):
                    model = _load_model(market_name)
                    probs[market_name] = model.predict_proba(features) if model else None

                winner_label = "Draw"
                if probs["home_win"] and probs["away_win"]:
                    if probs["home_win"] > probs["away_win"] and probs["home_win"] > (probs["draw"] or 0):
                        winner_label = match["home_name"]
                    elif probs["away_win"] and probs["away_win"] > (probs["draw"] or 0):
                        winner_label = match["away_name"]

                scorers = predict_match_goalscorers(conn, match["id"], top_n=3)

                narrative = ""
                prompt = (
                    f"{match['home_name']} vs {match['away_name']}. Statistical model says: "
                    f"win probability home={probs['home_win']}, draw={probs['draw']}, away={probs['away_win']}; "
                    f"P(7+ combined goals)={probs['combined_7plus']}, P(10+ combined goals)={probs['combined_10plus']}, "
                    f"P(BTTS)={probs['btts']}. Write one sentence of context - do not invent any numbers, only use the ones given."
                )
                narrative_result = orchestrator_call("llm_narrative", prompt=prompt, max_tokens=120)
                if narrative_result.ok:
                    narrative = narrative_result.data

                result = {
                    "match": match, "winner_label": winner_label, "probs": probs,
                    "scorers": scorers, "narrative": narrative,
                }
            else:
                result = {"error": "No upcoming match found matching that query."}
        finally:
            conn.close()

    return render_template("star_predictions.html", query=query, result=result)
