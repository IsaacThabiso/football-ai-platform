"""Anytime-goalscorer model: a real statistical model (Poisson), not the
legacy's pure LLM guess with a hardcoded confidence constant.

lambda = goals_per_90(last 10) * (expected_minutes/90) * opponent_adjustment
P(scores >= 1) = 1 - exp(-lambda)

The same Poisson utility (poisson_prob_at_least) is reused at the team level
for the team_10plus/both_10plus markets when they fall below the trained-model
minimum-sample gate (see models/trainer.py and config/market_definitions.yaml's
poisson_fallback flag) - deliberate architectural symmetry, not two
independent implementations of the same idea.
"""

import math
import sqlite3

from scipy.stats import poisson

from features.player_features import expected_minutes, opponent_adjustment_factor, player_scoring_rate
from features.team_features import _league_environment_rates


# Below this expected-goals figure a player is not a candidate at all.
#
# A player with no goals in his window, or with no recent minutes, comes out at
# lambda 0 and therefore P(scores) = 0. Listing him third on the page presented
# "0%" as a prediction, which is both useless and a claim we cannot support -
# anyone on the pitch can score, so zero is not a probability we ever mean.
#
# Excluding him is also more honest about coverage: a fixture that yields one
# candidate should show one, not pad the list to three with players the model
# has nothing to say about.
#
# Deliberately just above zero rather than a "meaningful" threshold like 5%. The
# model's job is to rank, and a genuine 2% striker is a real if unlikely
# candidate; only the absence of any measured scoring is being filtered here.
MIN_LAMBDA_TO_LIST = 0.001


def poisson_prob_at_least_one(lam: float) -> float:
    return 1 - math.exp(-lam)


def poisson_prob_at_least(lam: float, n: int) -> float:
    """P(X >= n) for a Poisson(lam) random variable.

    Used for braces and hat-tricks as well as the anytime market. A caveat worth
    stating rather than burying: Poisson assumes a player's goals arrive
    independently, and real multi-goal games do not - a striker facing a
    collapsing defence, or on penalties, is likelier to score again having
    scored once. So these UNDERSTATE the tail, and understate it more the
    further out it goes. They are a floor, not a point estimate, and the page
    says so.
    """
    if n <= 0:
        return 1.0
    return float(1 - poisson.cdf(n - 1, lam))


def player_expected_goals(
    conn: sqlite3.Connection, player_id: int, opponent_team_id: int, league_id: int | None,
    position: str | None, before_date: str,
) -> float | None:
    rate_info = player_scoring_rate(conn, player_id, before_date)
    if rate_info["goals_per_90"] is None:
        return None
    exp_min = expected_minutes(rate_info, position)
    opp_factor = opponent_adjustment_factor(conn, opponent_team_id, league_id, before_date)
    return rate_info["goals_per_90"] * (exp_min / 90) * opp_factor


def team_expected_goals(conn: sqlite3.Connection, team_id: int, opponent_team_id: int,
                         league_id: int | None, before_date: str, limit: int = 10) -> float:
    """Team-level lambda for the Poisson baseline (team_10plus / both_10plus fallback)."""
    rows = conn.execute(
        "SELECT home_team_id, away_team_id, home_score, away_score FROM matches "
        "WHERE (home_team_id=? OR away_team_id=?) AND status='FINISHED' AND match_date < ? "
        "ORDER BY match_date DESC LIMIT ?",
        (team_id, team_id, before_date, limit),
    ).fetchall()
    scored = []
    for r in rows:
        is_home = r["home_team_id"] == team_id
        s = r["home_score"] if is_home else r["away_score"]
        if s is not None:
            scored.append(s)
    team_avg_scored = sum(scored) / len(scored) if scored else 1.3
    opp_factor = opponent_adjustment_factor(conn, opponent_team_id, league_id, before_date)
    return team_avg_scored * opp_factor


def predict_match_goalscorers(conn: sqlite3.Connection, match_id: int, top_n: int = 5) -> list[dict]:
    match = conn.execute(
        "SELECT league_id, home_team_id, away_team_id, match_date FROM matches WHERE id=?", (match_id,)
    ).fetchone()
    if not match:
        return []
    league_id, home_id, away_id, match_date = (
        match["league_id"], match["home_team_id"], match["away_team_id"], match["match_date"]
    )

    predictions = []
    for team_id, opponent_id in ((home_id, away_id), (away_id, home_id)):
        players = conn.execute(
            "SELECT id, name, position, source_provider FROM players WHERE team_id=? AND is_active=1", (team_id,)
        ).fetchall()
        for p in players:
            if p["source_provider"] == "web_search":
                # No stats history to compute a real rate from - explicitly not
                # fed into the statistical model, see squads_ingestion.py.
                continue
            lam = player_expected_goals(conn, p["id"], opponent_id, league_id, p["position"], match_date)
            if lam is None or lam < MIN_LAMBDA_TO_LIST:
                continue
            predictions.append({
                "player_id": p["id"], "name": p["name"], "team_id": team_id,
                "lambda_expected_goals": lam, "probability_score": poisson_prob_at_least_one(lam),
                # Brace, hat-trick, four. The same lambda answers all of them -
                # P(X >= n) for the Poisson already fitted - so these cost one
                # cdf call each and no new modelling.
                "probability_2plus": poisson_prob_at_least(lam, 2),
                "probability_3plus": poisson_prob_at_least(lam, 3),
                "probability_4plus": poisson_prob_at_least(lam, 4),
            })

    predictions.sort(key=lambda x: x["probability_score"], reverse=True)
    for i, p in enumerate(predictions):
        p["rank_in_match"] = i + 1
    return predictions[:top_n]


# The component credited on the page for a goalscorer pick. Stored per row
# rather than hardcoded in the template so a pick made under an older pipeline
# keeps its own attribution instead of being retroactively relabelled.
PREDICTED_BY = "goalscorer_analyst"


def store_goalscorer_predictions(conn: sqlite3.Connection, match_id: int, predictions: list[dict],
                                 model_version: str = "v1", predicted_by: str = PREDICTED_BY) -> None:
    for p in predictions:
        conn.execute(
            "INSERT INTO player_goal_predictions (match_id, player_id, team_id, lambda_expected_goals, "
            "probability_score, rank_in_match, model_version, predicted_by, "
            "probability_2plus, probability_3plus, probability_4plus) VALUES (?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(player_id, match_id, model_version) DO UPDATE SET "
            "lambda_expected_goals=excluded.lambda_expected_goals, probability_score=excluded.probability_score, "
            "rank_in_match=excluded.rank_in_match, predicted_by=excluded.predicted_by, "
            "probability_2plus=excluded.probability_2plus, probability_3plus=excluded.probability_3plus, "
            "probability_4plus=excluded.probability_4plus",
            (match_id, p["player_id"], p["team_id"], p["lambda_expected_goals"], p["probability_score"],
             p["rank_in_match"], model_version, predicted_by,
             p.get("probability_2plus"), p.get("probability_3plus"), p.get("probability_4plus")),
        )
    conn.commit()
