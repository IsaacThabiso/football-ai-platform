"""Job function definitions. Only job_generate_predictions writes to
`predictions` / `player_goal_predictions` / `standings_mismatches` - Flask
routes are read-only against these tables (see CLAUDE.md)."""

import logging

from core.db import get_connection
from features.team_features import build_match_features
from ingestion.corners_ingestion import ingest_corners_for_finished_matches
from ingestion.fixtures_ingestion import ingest_tier1_tier2_fixtures
from ingestion.league_rotation import run_rotation
from ingestion.odds_ingestion import (
    ingest_bzzoiro_odds,
    ingest_odds_api_io_odds,
    ingest_oddsapi_io_odds,
    ingest_the_odds_api,
)
from ingestion.player_stats_ingestion import ingest_player_stats_for_recent_finished_matches
from ingestion.research_ingestion import ingest_research_for_upcoming
from ingestion.results_ingestion import ingest_recent_results
from ingestion.squads_ingestion import ingest_squads_for_upcoming_teams
from ingestion.top_scorers_ingestion import ingest_top_scorers_for_mapped_competitions
from ingestion.standings_ingestion import (
    ingest_standings_for_mapped_leagues,
    ingest_standings_for_tier,
    sync_football_data_org_competitions,
)
from models import coherence
from models.base_market_model import MarketModel
from models.goalscorer_model import (
    poisson_prob_at_least,
    predict_match_goalscorers,
    store_goalscorer_predictions,
    team_expected_goals,
)
from models.market_registry import registry as market_registry
from models.standings_mismatch import scan_all_leagues
from models.trainer import train_all_markets

logger = logging.getLogger(__name__)

PREDICTION_LOOKAHEAD_DAYS = 14
MODEL_VERSION = "v1"
POISSON_MODEL_VERSION = "poisson_baseline_v1"


def job_ingest_tier1_tier2_fixtures():
    logger.info(f"fixtures: {ingest_tier1_tier2_fixtures()}")


def job_rotate_tier3_tier4():
    logger.info(f"rotation tier3: {run_rotation(tier=3, budget=40)}")
    logger.info(f"rotation tier4: {run_rotation(tier=4, budget=10)}")


def job_update_results():
    logger.info(f"results: {ingest_recent_results()}")


def job_ingest_corners():
    logger.info(f"corners: {ingest_corners_for_finished_matches()}")


def job_ingest_odds():
    logger.info(
        f"odds: the_odds_api={ingest_the_odds_api()}, bzzoiro={ingest_bzzoiro_odds()}, "
        f"oddsapi_io={ingest_oddsapi_io_odds()}, odds_api_io={ingest_odds_api_io_odds()}"
    )


def job_ingest_match_research():
    """Retrieved team news / injuries / lineups for upcoming fixtures, feeding
    the AI analyst on /star-predictions. Bounded per run so it can never drain
    the search and news quotas in one pass, and skips fixtures already covered
    inside the TTL."""
    logger.info(f"research: {ingest_research_for_upcoming()}")


def job_refresh_standings_tier1():
    # Keep Football-Data.org's competition mapping current first - its 13 free
    # competitions are the only standings source with no daily cap, and without
    # a league_provider_map row a league's table can never be fetched at all.
    # This is what took standings from 38 rows across 2 leagues to 132 across 5.
    logger.info(f"fdo competition sync: {sync_football_data_org_competitions()}")
    logger.info(f"standings (mapped leagues): {ingest_standings_for_mapped_leagues()}")
    results = ingest_standings_for_tier(tier=1)
    logger.info(f"standings tier1: {results}")


def job_refresh_standings_tier2():
    results = ingest_standings_for_tier(tier=2)
    logger.info(f"standings tier2: {results}")


def job_run_standings_mismatch_scan():
    conn = get_connection()
    try:
        logger.info(f"mismatch scan: {scan_all_leagues(conn)}")
    finally:
        conn.close()


def job_backfill_history():
    """Keep deepening match history.

    This is the only lever that moves model discrimination: form features are
    averages over past results, and with 77% of fixtures having a side under
    five prior matches, those averages were noise. Bounded per run and resumable
    via ingest_state, so it walks the provider's ~69,000 finished events over
    successive cycles instead of one long blocking pass.
    """
    from ingestion.history_backfill import backfill_finished_history
    logger.info(f"history backfill: {backfill_finished_history()}")


def job_run_agents():
    """Specialist agents (currently lineup/availability) over near-term
    fixtures. Separate from job_ingest_match_research because it targets
    fixtures whose squads we hold - where the findings can actually change a
    prediction - rather than the widest possible fixture list."""
    from agents.coordinator import run_agents_for_upcoming
    logger.info(f"agents: {run_agents_for_upcoming()}")


def job_ingest_squads_and_player_stats():
    logger.info(f"squads: {ingest_squads_for_upcoming_teams()}")
    # Season scorer tables first: football-data.org has no daily cap, so this
    # supplies a usable scoring rate even when API-Football's 100/day per key
    # is spent. Without it the goalscorer model had no rate at all and
    # /goalscorers stayed empty.
    logger.info(f"top_scorers: {ingest_top_scorers_for_mapped_competitions()}")
    logger.info(f"player_stats: {ingest_player_stats_for_recent_finished_matches()}")


def job_retrain_models():
    for result in train_all_markets():
        logger.info(f"train: {result}")


def job_test_provider_health():
    import scripts.test_api_keys as diag
    diag.main()


def job_prune_logs():
    from core.quota_tracker import prune_old_logs
    n = prune_old_logs(days=35)
    logger.info(f"pruned {n} old api_usage_log rows")


_model_cache: dict[str, MarketModel | None] = {}


def _load_model(market_name: str) -> MarketModel | None:
    if market_name not in _model_cache:
        try:
            _model_cache[market_name] = MarketModel.load(market_name)
        except FileNotFoundError:
            _model_cache[market_name] = None
    return _model_cache[market_name]


def _compute_one_market(conn, market, features: dict, match_row) -> tuple[float, str] | None:
    """Probability + model_version for one market, or None if this market has
    nothing trustworthy to say. Deliberately does NOT write - the caller
    collects every market for the match first so models/coherence.py can
    reconcile them against each other before anything is persisted."""
    model = _load_model(market.name)
    if model is not None:
        prob = model.predict_proba(features)
        model_version = MODEL_VERSION
    elif market.poisson_fallback:
        lam_home = team_expected_goals(
            conn, match_row["home_team_id"], match_row["away_team_id"], match_row["league_id"], match_row["match_date"]
        )
        lam_away = team_expected_goals(
            conn, match_row["away_team_id"], match_row["home_team_id"], match_row["league_id"], match_row["match_date"]
        )
        p_home_10 = poisson_prob_at_least(lam_home, 10)
        p_away_10 = poisson_prob_at_least(lam_away, 10)
        if market.name == "team_10plus":
            prob = 1 - (1 - p_home_10) * (1 - p_away_10)
        elif market.name == "both_10plus":
            prob = p_home_10 * p_away_10
        else:
            return None
        model_version = POISSON_MODEL_VERSION
    else:
        return None  # no trained model and no baseline defined - skip rather than guess

    return prob, model_version


def _write_prediction(conn, match_id: int, market_name: str, prob: float, model_version: str) -> None:
    conn.execute(
        "INSERT INTO predictions (match_id, market, model_name, model_version, predicted_probability) "
        "VALUES (?,?,?,?,?) ON CONFLICT(match_id, market, model_version) DO UPDATE SET "
        "predicted_probability=excluded.predicted_probability, created_at=datetime('now')",
        (match_id, market_name, market_name, model_version, prob),
    )


def job_generate_predictions():
    """The only writer of predictions/player_goal_predictions - never a Flask route."""
    conn = get_connection()
    _model_cache.clear()
    n_matches = 0
    try:
        matches = conn.execute(
            "SELECT id, home_team_id, away_team_id, league_id, match_date FROM matches "
            "WHERE status='SCHEDULED' AND date(match_date) BETWEEN date('now') AND date('now', ?)",
            (f"+{PREDICTION_LOOKAHEAD_DAYS} days",),
        ).fetchall()

        for match_row in matches:
            match_id = match_row["id"]
            try:
                features = build_match_features(conn, match_id)
            except Exception as e:
                logger.warning(f"feature build failed for match {match_id}: {e}")
                continue

            # Compute every market first, reconcile them against each other,
            # then write. Writing per-market as they were computed is what let
            # 1X2 sum to 1.49 and let P(over 5.5) exceed P(over 2.5) on 54% of
            # matches - each classifier is independent, so nothing but this
            # step stops them contradicting one another.
            computed: dict[str, tuple[float, str]] = {}
            for market in market_registry.all():
                try:
                    result = _compute_one_market(conn, market, features, match_row)
                    if result is not None:
                        computed[market.name] = result
                except Exception as e:
                    logger.warning(f"prediction failed for match {match_id} market {market.name}: {e}")

            coherent = coherence.apply({name: prob for name, (prob, _) in computed.items()})
            for name, (_, model_version) in computed.items():
                _write_prediction(conn, match_id, name, coherent[name], model_version)

            try:
                goalscorers = predict_match_goalscorers(conn, match_id)
                if goalscorers:
                    store_goalscorer_predictions(conn, match_id, goalscorers, model_version=MODEL_VERSION)
            except Exception as e:
                logger.warning(f"goalscorer prediction failed for match {match_id}: {e}")

            n_matches += 1
        conn.commit()
    finally:
        conn.close()
    logger.info(f"generated predictions for {n_matches} matches")


def job_settle_predictions():
    conn = get_connection()
    settled = 0
    try:
        unsettled = conn.execute(
            "SELECT p.id, p.match_id, p.market, p.predicted_probability FROM predictions p "
            "JOIN matches m ON m.id = p.match_id WHERE p.settled_at IS NULL AND m.status='FINISHED'"
        ).fetchall()
        for p in unsettled:
            match = conn.execute(
                "SELECT home_score, away_score FROM matches WHERE id=?", (p["match_id"],)
            ).fetchone()
            if match["home_score"] is None:
                continue
            corners = conn.execute(
                "SELECT home_corners, away_corners FROM corners WHERE match_id=? AND is_validated=1 LIMIT 1",
                (p["match_id"],),
            ).fetchone()
            market = market_registry.get(p["market"])
            try:
                actual = market.outcome(
                    match["home_score"], match["away_score"],
                    corners["home_corners"] if corners else None,
                    corners["away_corners"] if corners else None,
                )
            except Exception:
                continue
            is_correct = int((p["predicted_probability"] >= 0.5) == actual)
            conn.execute(
                "UPDATE predictions SET actual_outcome=?, is_correct=?, settled_at=datetime('now') WHERE id=?",
                (int(actual), is_correct, p["id"]),
            )
            settled += 1
        conn.commit()
    finally:
        conn.close()
    logger.info(f"settled {settled} predictions")
