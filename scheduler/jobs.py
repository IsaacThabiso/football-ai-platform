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
    """The providers we can afford to poll often.

    Split from the metered ones deliberately. Bzzoiro states no rate limit and
    odds_api_io allows 500/day across 4 keys - 2,000 - and was measured at 0%
    used. Coupling those to oddsapi_io's 250/month forced everything down to the
    slowest provider's cadence, which is how odds ended up 36 hours stale on a
    14-day prediction window.

    Odds coverage matters more than it looks: the market-implied feature is the
    single strongest input the models have (+0.062 AUC on home_win, against
    +0.012 from ingesting 4.8x more match history), and it contributes exactly
    nothing on a fixture with no price.
    """
    logger.info(
        f"odds (frequent): bzzoiro={ingest_bzzoiro_odds()}, odds_api_io={ingest_odds_api_io_odds()}"
    )


def job_ingest_odds_metered():
    """The quota-constrained providers, once a day.

    oddsapi_io is 250/month per key and already a quarter spent; the_odds_api is
    500/month. Neither can sustain a 6-hourly cadence, and pushing them there
    would exhaust the month in under a week.
    """
    logger.info(
        f"odds (metered): oddsapi_io={ingest_oddsapi_io_odds()}, the_odds_api={ingest_the_odds_api()}"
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


def job_refresh_football_data():
    """Re-pull the CURRENT season from football-data.co.uk.

    Only the season in progress: a finished season's file is immutable, and
    _cached_csv serves those from disk, so refresh=True here re-downloads 22
    files rather than the 522 the initial backfill walked.
    """
    from ingestion.football_data_import import backfill, recent_seasons
    logger.info(f"football_data_uk: {backfill(recent_seasons(1), refresh=True)}")



def job_refresh_club_metadata():
    """Stadium coordinates, capacity and surface from Wikidata.

    Bounded per run and ordered by fixture count, so a pass spends its budget on
    clubs we actually predict rather than the long tail of historical opponents.
    """
    from ingestion.club_metadata import refresh_club_metadata
    logger.info(f"club_metadata: {refresh_club_metadata()}")


def job_refresh_kaggle_datasets():
    """Squad market values and real per-appearance player minutes.

    Monthly: transfer valuations move on a transfer-window timescale, and the
    download is 213MB.
    """
    from ingestion.kaggle_import import refresh_all
    logger.info(f"kaggle: {refresh_all()}")


def job_discover_fixtures():
    """Find leagues we are blind to and go and get their fixtures.

    The date sweep in job_ingest_tier1_tier2_fixtures asks "what is on this
    day"; this asks "which leagues are we missing entirely", which is a
    different question and the one that exposed 60 active leagues with no
    upcoming fixture at all. Reports what it could NOT fix, and why.
    """
    from agents.fixture_discovery import discover
    result = discover()
    logger.info(f"fixture_discovery: coverage {result['coverage_before']} -> {result['coverage_after']}")


def job_audit_models():
    """Whether each LIVE model is still as good as it was when trained.

    job_self_check catches data that stopped arriving; this catches a model that
    kept producing confident numbers after it stopped being right, which is the
    quieter of the two failures. Reads settled predictions only - no quota.
    """
    from agents.model_auditor import audit
    report = audit()
    logger.info(f"model_auditor: {len(report['markets'])} markets, "
                f"degraded={report['degraded'] or 'none'}")


def job_sync_openfootball():
    from ingestion.openfootball_import import sync
    logger.info(f"openfootball: {sync()}")


# How far behind its own schedule a job may fall before it is worth reporting.
# Generous, because a job that legitimately skips (quota exhausted, nothing due)
# should not raise an alarm - this is for jobs that have stopped entirely.
_STALE_JOB_MULTIPLIER = 4


def job_self_check():
    """Report jobs that have stopped succeeding, and data that has stopped arriving.

    The supervisor can tell that the process is alive; it cannot tell that the
    work is still useful. A provider silently returning empty results forever
    looks exactly like a quiet week, and that has happened here before.
    """
    conn = get_connection()
    try:
        checks = {
            "fixtures added (24h)": "SELECT COUNT(*) FROM matches WHERE created_at > datetime('now','-1 day')",
            "results settled (24h)": "SELECT COUNT(*) FROM predictions WHERE settled_at > datetime('now','-1 day')",
            "odds fetched (48h)": "SELECT COUNT(*) FROM odds WHERE fetched_at > datetime('now','-2 day')",
            "research stored (24h)": "SELECT COUNT(*) FROM match_research WHERE fetched_at > datetime('now','-1 day')",
            "agent runs (24h)": "SELECT COUNT(*) FROM agent_runs WHERE ran_at > datetime('now','-1 day')",
            "predictions (24h)": "SELECT COUNT(*) FROM predictions WHERE created_at > datetime('now','-1 day')",
        }
        report = {}
        for label, sql in checks.items():
            try:
                report[label] = conn.execute(sql).fetchone()[0]
            except Exception as exc:                       # column may not exist yet
                report[label] = f"unavailable ({type(exc).__name__})"
        silent = [k for k, v in report.items() if v == 0]
        logger.info(f"self_check: {report}")
        if silent:
            logger.warning(f"self_check: NOTHING recorded in 24h for: {', '.join(silent)}")
        failures = conn.execute(
            "SELECT agent, COUNT(*) n FROM agent_runs WHERE ok=0 AND agent LIKE 'job:%' "
            "AND ran_at > datetime('now','-1 day') GROUP BY agent ORDER BY n DESC"
        ).fetchall()
        for row in failures:
            logger.warning(f"self_check: {row['agent']} failed {row['n']} times in 24h")
        return report
    finally:
        conn.close()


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
                "SELECT home_score, away_score, home_score_ht, away_score_ht "
                "FROM matches WHERE id=?", (p["match_id"],)
            ).fetchone()
            if match["home_score"] is None:
                continue
            corners = conn.execute(
                "SELECT home_corners, away_corners FROM corners WHERE match_id=? AND is_validated=1 LIMIT 1",
                (p["match_id"],),
            ).fetchone()
            # Cards and shots. Without this a cards market is predicted every
            # cycle and never settled, so it would never appear in accuracy or
            # in the model auditor - visible on the page, invisible in the
            # scoring.
            stats = conn.execute(
                "SELECT yellow_cards_home, yellow_cards_away, red_cards_home, red_cards_away, "
                "shots_home, shots_away, shots_on_target_home, shots_on_target_away, "
                "fouls_home, fouls_away FROM match_stats WHERE match_id=? LIMIT 1",
                (p["match_id"],),
            ).fetchone()
            market = market_registry.get(p["market"])
            facts = dict(match)
            facts.update(dict(corners) if corners else {})
            facts.update(dict(stats) if stats else {})
            try:
                actual = market.outcome(**facts)
            except Exception:
                # The statistic this market needs has not arrived for this match
                # yet; leave it unsettled so a later pass can pick it up.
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
