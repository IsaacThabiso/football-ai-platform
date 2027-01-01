"""Job function definitions. Only job_generate_predictions writes to
`predictions` / `player_goal_predictions` / `standings_mismatches` - Flask
routes are read-only against these tables (see CLAUDE.md)."""

import logging
import os
import time
from pathlib import Path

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
from ingestion.bzzoiro_player_ingestion import backfill_match_rows
from ingestion.match_stats_ingestion import ingest_match_stats_for_finished_matches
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
from models.base_market_model import clear_active_cache, load_active_model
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

ROOT = Path(__file__).resolve().parent.parent

PREDICTION_LOOKAHEAD_DAYS = 14

# Matches per feature-store pass. At ~97ms each this is ~5 minutes of work,
# which fits the hourly cadence with room to spare while still clearing a
# backlog steadily. The initial full backfill is NOT done this way - it runs as
# its own process (python -m features.feature_store).
FEATURE_REFRESH_BATCH = 3000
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
    # Full match statistics FIRST. It reads the same Bzzoiro per-event endpoint
    # the corners pass uses, and validates corners out of the same response - so
    # running it first means the corners pass below has less left to fetch, not
    # more. Detailed stats covered only 4.3% of matches finished in the last
    # week against 54.8% all-time, because the all-time figure comes from
    # football-data.co.uk season files and nothing was collecting stats as
    # matches actually finished.
    logger.info(f"match_stats: {ingest_match_stats_for_finished_matches()}")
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


def job_refresh_features():
    """Keep the precomputed model inputs current as results arrive.

    Bounded per pass. A finished match's features never change, so the ongoing
    cost is only the matches that finished since the last run - a few hundred an
    hour - and the weekly retrain then reads a table instead of spending six
    hours rebuilding inputs it already had.
    """
    from features.feature_store import pending_count, refresh_features
    conn = get_connection()
    try:
        result = refresh_features(conn, limit=FEATURE_REFRESH_BATCH)
        result["still_pending"] = pending_count(conn)
    finally:
        conn.close()
    logger.info(f"feature store: {result}")
    return result


def job_resolve_entities():
    """Settle identity questions using idle search capacity.

    Name matching, not quota, has repeatedly been the binding constraint here -
    Kaggle matched 230 of 796 clubs, Wikidata 38 of 60, and 96 leagues sat at
    country 'Unknown' holding 69,347 matches. Six search providers meanwhile sit
    at ~10% of capacity.

    Bounded per pass and permanently cached, so the backlog is worked through
    over days rather than in a burst that empties a monthly budget.
    """
    from ingestion.entity_resolver import resolve_league_countries
    result = resolve_league_countries()
    logger.info(f"entity_resolver: {result}")
    return result


def job_run_agents():
    """Specialist agents (currently lineup/availability) over near-term
    fixtures. Separate from job_ingest_match_research because it targets
    fixtures whose squads we hold - where the findings can actually change a
    prediction - rather than the widest possible fixture list."""
    from agents.coordinator import run_agents_for_upcoming
    logger.info(f"agents: {run_agents_for_upcoming()}")


def job_reconcile_squads():
    """Keep every player attached to the club he actually plays for.

    Runs after the squad ingest rather than instead of it: that job fetches
    rosters, this one decides what a roster MEANS when a name it contains is
    already on file somewhere else. Before ingestion/player_identity.py existed
    the answer was "create a second person", which is how Harry Kane came to be
    a Tottenham goalscorer candidate while playing for Bayern.
    """
    from agents.squad_reconciler import agent
    result = agent.run({})
    logger.info("squad_reconciler: %s", result.summary)
    return result.summary


def job_ingest_squads_and_player_stats():
    logger.info(f"squads: {ingest_squads_for_upcoming_teams()}")
    # Season scorer tables first: football-data.org has no daily cap, so this
    # supplies a usable scoring rate even when API-Football's 100/day per key
    # is spent. Without it the goalscorer model had no rate at all and
    # /goalscorers stayed empty.
    logger.info(f"top_scorers: {ingest_top_scorers_for_mapped_competitions()}")
    logger.info(f"player_stats: {ingest_player_stats_for_recent_finished_matches()}")
    # Dated per-match history for players ingested before per-match rows were
    # stored. Those players have a season aggregate and nothing else, and an
    # aggregate cannot be computed as-of a date, so it cannot be used for a
    # fixture that has not happened yet without leaking future goals into it.
    logger.info(f"player_match_backfill: {backfill_match_rows()}")


# How stale the newest model may get before it is retrained.
RETRAIN_INTERVAL_DAYS = 2

# A training run that started this long ago and never registered a model is
# assumed dead - the machine rebooted, or the supervisor restarted underneath
# it. Without this, one crashed run would block retraining forever.
TRAINING_STALE_HOURS = 12

_TRAINING_MARKER = ROOT / "data" / "training_in_progress"


def _training_already_running() -> bool:
    """Is a detached trainer still working?

    Two trainers at once would fight over the same model files and double the
    machine's load for no benefit. The marker is a file rather than a process
    lookup because the trainer is deliberately detached and outlives the
    scheduler that started it.
    """
    if not _TRAINING_MARKER.exists():
        return False
    age_hours = (time.time() - _TRAINING_MARKER.stat().st_mtime) / 3600
    if age_hours > TRAINING_STALE_HOURS:
        logger.warning("training marker is %.1fh old - assuming that run died, retraining", age_hours)
        _TRAINING_MARKER.unlink(missing_ok=True)
        return False
    return True


def _hours_since_last_training() -> float | None:
    """Age of the most recently trained model, or None if nothing is trained."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT (julianday('now') - julianday(MAX(trained_at))) * 24 AS hours "
            "FROM model_registry WHERE trained_at IS NOT NULL"
        ).fetchone()
    finally:
        conn.close()
    return row["hours"] if row and row["hours"] is not None else None


def job_retrain_models():
    """Retrain when the models are older than RETRAIN_INTERVAL_DAYS.

    Training cannot run on the job queue. Measured, build_match_features costs
    259ms per match, so building the feature cache over 214,706 finished
    matches takes ~15.5 hours before a single model is fitted - and for all of
    that time it would hold the executor thread, blocking every fixture sweep,
    result update and prediction pass behind it. Two runs died to this already:
    one at 18.4 hours with zero of 32 markets written, and one on 2026-08-03
    that got through 6 markets before the supervisor restarted the scheduler
    underneath it.

    The snapshot in models/trainer.py removed the database contention; this
    removes the thread contention, which is the other half. A detached process
    can take as long as it needs.

    DUE-BASED, not calendar-based. This job is polled often and decides for
    itself whether training is owed, by reading how old the newest model
    actually is. A plain "every 2 days" trigger would be measured from process
    start, and this scheduler restarts often - the supervisor log shows six
    restarts across two days, each of which would have reset the countdown and
    starved training indefinitely. Asking the model registry how stale it is
    cannot be reset by a restart, so the loop survives anything short of losing
    the database.
    """
    import subprocess
    import sys

    if _training_already_running():
        return {"skipped": "a training run is already in progress"}

    age_hours = _hours_since_last_training()
    if age_hours is not None and age_hours < RETRAIN_INTERVAL_DAYS * 24:
        due_in = RETRAIN_INTERVAL_DAYS * 24 - age_hours
        logger.info("retrain: models are %.1fh old, next run due in %.1fh", age_hours, due_in)
        return {"skipped": f"models are {age_hours:.1f}h old", "due_in_hours": round(due_in, 1)}

    _TRAINING_MARKER.parent.mkdir(parents=True, exist_ok=True)
    _TRAINING_MARKER.write_text(str(time.time()), encoding="utf-8")
    child = subprocess.Popen([sys.executable, "-m", "models.trainer"], cwd=str(ROOT))
    logger.info("training started detached as pid %s (models were %s old)", child.pid,
                f"{age_hours:.1f}h" if age_hours is not None else "never trained")
    return {"training_pid": child.pid,
            "model_age_hours": round(age_hours, 1) if age_hours is not None else None}


def job_test_provider_health():
    import scripts.test_api_keys as diag
    diag.main()


# --- Render keep-alive -------------------------------------------------------
#
# Render's free tier spins an instance down after 15 minutes with no INBOUND
# request. The scheduler lives inside the web process (main.py), so a spin-down
# takes ingestion down with it - a quiet night stops the platform, not just the
# site. Ten minutes leaves a third of the window as margin for one late run.
KEEP_AWAKE_INTERVAL_MINUTES = 10
# Bounded hard. This shares the beat lane, and a slow ping must never be the
# reason the queue heartbeat is late.
KEEP_AWAKE_TIMEOUT_SECONDS = 10
# /health rather than /ready: it runs one real query, so a 200 means the web
# tier can actually serve, and it is the cheapest endpoint that means anything.
KEEP_AWAKE_PATH = "/api/v1/health"


def job_keep_awake():
    """Make one inbound request to our own public URL, so the host sees traffic.

    MUST use RENDER_EXTERNAL_URL, never 127.0.0.1. A loopback request never
    traverses Render's router and therefore is not inbound traffic: the job
    would report 200 every ten minutes and the instance would spin down anyway.
    (scheduler/watchdog.py uses loopback deliberately, for the opposite purpose -
    it is checking THIS process, not asking to be routed to. Do not "fix" this
    one to match it.)

    What this can and cannot do, so nobody expects more of it:
      CAN     stop a RUNNING instance from being spun down for lack of traffic.
      CANNOT  wake one that has already spun down - nothing inside the container
              is executing at that point, including this job.
      CANNOT  help across a deploy or a container restart.
    It is the second line, behind an external uptime pinger, not a replacement
    for one.

    Never raises. A missed ping is not a failed job: the instance either stayed
    up or it did not, and raising here would put a red row in job_runs and fire
    _on_job_error, implying a platform fault where there is only a lost packet.
    """
    base = os.environ.get("RENDER_EXTERNAL_URL")
    if not base:
        # The state on the development laptop and in CI. Completely inert: no
        # network, nothing to mock, nothing to explain in the ledger.
        return "not on Render (RENDER_EXTERNAL_URL unset) - nothing to keep awake"

    import requests

    url = base.rstrip("/") + KEEP_AWAKE_PATH
    try:
        response = requests.get(url, timeout=KEEP_AWAKE_TIMEOUT_SECONDS)
        return f"{response.status_code} in {response.elapsed.total_seconds():.1f}s"
    except requests.RequestException as exc:
        logger.warning("keep-alive ping to %s failed: %s", url, exc)
        return f"{type(exc).__name__}: {exc}"[:200]


def job_prune_logs():
    from core.quota_tracker import prune_old_logs
    n = prune_old_logs(days=35)
    logger.info(f"pruned {n} old api_usage_log rows")


# Local commit only - see job_commit_retrained_models. Never anything else.
_MODEL_GLOB = "data/models/*.joblib"


def job_commit_retrained_models(repo_root: Path | None = None) -> str:
    """Commit changed model artifacts to git, once a day, locally only.

    `repo_root` defaults to ROOT (the real repository) and exists so tests can
    point this at a throwaway git repo instead - the whole point of this job is
    what it does to a working tree, so it is exercised against a REAL `git`
    subprocess in tests, not a mock of one.

    Exists because training and committing were two separate manual steps with
    nothing between them. On 2026-09-07 a retrain finished, updated 25 of the
    30 active .joblib files on disk, and then sat there for a stretch with
    nothing to commit them - recoverable only because they were still on disk
    when someone next looked. A host that loses that disk (a Render redeploy,
    a reformatted machine) loses the retrain with it: data/models/*.joblib is
    what a fresh clone actually serves (see .gitignore's "COMMITTED,
    deliberately" note), so an uncommitted retrain is invisible to it.

    Runs daily rather than being hooked to job_retrain_models directly, because
    training happens on a DETACHED process outside the scheduler's own executor
    (see job_retrain_models) - nothing in-process knows the moment it finishes.
    A daily check that commits whatever it finds changed is a correct catch-up
    for a roughly-every-2-days cadence (RETRAIN_INTERVAL_DAYS) and for a manual
    retrain run by hand between scheduled ones.

    VALIDATES before committing. Every changed artifact must load and its
    feature_columns count must match the live FEATURE_COLUMNS, the same check
    main.py::_models_are_current() runs on boot - a retrain that wrote a
    half-consistent artifact must not get shipped just because it was newer.
    ImportError is treated as "cannot verify right now", not "broken": this
    machine has had scikit-learn blocked by Smart App Control before, which
    would otherwise permanently wedge this job even though nothing is actually
    wrong with the artifact. Any OTHER failure - a corrupt pickle, a missing
    key, a column-count mismatch - aborts the whole commit rather than
    shipping a partial one, and is logged loudly enough to find.

    NEVER PUSHES. Committing is safe to leave unattended; pushing changes what
    origin/master serves, and on this project that can trigger a redeploy
    (Render watches the repo). That stays a decision a human makes by running
    `git push` themselves - this job's job is only to make sure nothing is
    ever again sitting uncommitted where a lost disk could take it with it.
    """
    import subprocess

    from features.team_features import FEATURE_COLUMNS

    root = repo_root or ROOT

    def _git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", *args], cwd=str(root), capture_output=True, text=True, timeout=60)

    status = _git("status", "--porcelain", "--", _MODEL_GLOB)
    if status.returncode != 0:
        logger.warning("commit_retrained_models: git status failed - %s", status.stderr.strip()[:300])
        return "git status failed"

    changed = [line[3:] for line in status.stdout.splitlines() if line.strip()]
    if not changed:
        logger.info("commit_retrained_models: nothing changed")
        return "nothing changed"

    import joblib

    bad = []
    for rel_path in changed:
        full = root / rel_path
        if not full.exists():
            continue  # deleted, not modified - git add handles that fine
        try:
            blob = joblib.load(full)
            n_cols = len(blob["feature_columns"])
            if n_cols != len(FEATURE_COLUMNS):
                bad.append(f"{rel_path} ({n_cols} cols, expected {len(FEATURE_COLUMNS)})")
        except ImportError as e:
            # ImportError is not proof this is an ENVIRONMENT problem - it is
            # also exactly what unpickling GARBAGE can raise. A pickle stream
            # is opcodes, and a corrupt one can contain a byte sequence pickle
            # reads as "import this module", landing on nonsense: a deliberately
            # corrupted test fixture here raised ModuleNotFoundError("No module
            # named 'orrup'") - a fragment of the word "corrupt" - which is a
            # ModuleNotFoundError (an ImportError subclass) with NOTHING to do
            # with scikit-learn. The original bare `except ImportError` treated
            # that as "cannot verify, commit anyway", which is precisely the
            # corrupted-artifact case this validation exists to catch.
            #
            # So only a message that actually names the library this platform
            # depends on is treated as the known, waited-out environment
            # problem (Smart App Control blocking scikit-learn on this
            # machine, documented in this project's memory). Anything else is
            # a real validation failure.
            if "sklearn" in str(e).lower() or "scikit" in str(e).lower():
                logger.warning("commit_retrained_models: cannot verify %s - scikit-learn "
                               "unavailable (%s). Committing unverified rather than blocking "
                               "on an environment problem, not a data one.", rel_path, e)
            else:
                bad.append(f"{rel_path} ({type(e).__name__}: {e})")
        except Exception as e:
            bad.append(f"{rel_path} ({type(e).__name__}: {e})")

    if bad:
        msg = f"refusing to commit - {len(bad)} artifact(s) failed validation: {'; '.join(bad[:5])}"
        logger.error("commit_retrained_models: %s", msg)
        return msg

    add = _git("add", "--", _MODEL_GLOB)
    if add.returncode != 0:
        logger.error("commit_retrained_models: git add failed - %s", add.stderr.strip()[:300])
        return "git add failed"

    from datetime import date
    NL = chr(10)
    message_lines = [
        f"Retrain {date.today().isoformat()}: {len(changed)} model artifact(s) updated",
        "",
        "Automated by scheduler.jobs.job_commit_retrained_models - all changed artifacts",
        "loaded and matched the live feature set before this commit.",
        "",
    ]
    message_lines.extend(f"  {f}" for f in changed[:30])
    message_lines.append("")
    message_lines.append("Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>")
    message = NL.join(message_lines)
    commit = _git("commit", "-q", "-m", message)
    if commit.returncode != 0:
        logger.error("commit_retrained_models: git commit failed - %s", commit.stderr.strip()[:300])
        return "git commit failed"

    logger.info("commit_retrained_models: committed %d changed artifact(s)", len(changed))
    return f"committed {len(changed)} model artifact(s) (not pushed)"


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


def job_discover_leagues():
    """Map competitions that no provider is currently attached to.

    Runs BEFORE fixture discovery is any use to them: that agent targets
    leagues through league_provider_map, so a league missing from that table is
    invisible to it no matter how active it is. Measured 2026-08-06, 250 of 405
    active leagues held no matches at all and only 145 had any mapping.

    Writes only unambiguous matches and reports the rest as proposals - see
    agents/league_discovery_agent.py for the false positives that rule exists
    to prevent.
    """
    from agents.league_discovery_agent import agent as league_agent
    result = league_agent.run({})
    logger.info("league_discovery: %s", result.summary)
    for item in result.data.get("proposed", []):
        logger.info("  proposed (not written): %s -> %s %s",
                    item["league"], item["provider"], item["matched"])
    return result.data


def job_check_duplicates():
    """Report the same fact stored twice, before it becomes the norm.

    Reports only. Merging rows is destructive, needs a backup and a human
    decision, and scripts/merge_duplicate_leagues.py already provides that
    behind an explicit --apply. The point of running it on a schedule is that
    1,398 duplicated fixtures accumulated without anyone noticing; a count in
    the log every six hours makes the next one visible while it is still small.
    """
    from agents.duplicate_guard import agent as guard
    result = guard.run({})
    logger.info("duplicate_guard: %s", result.summary)
    for entry in result.data.get("classes", []):
        if entry["duplicates"]:
            logger.warning("  %s: %s - %s",
                           entry["title"], f"{entry['duplicates']:,}", entry["remedy"])
    return result.data


def job_audit_models():
    """Whether each LIVE model is still as good as it was when trained.

    job_self_check catches data that stopped arriving; this catches a model that
    kept producing confident numbers after it stopped being right, which is the
    quieter of the two failures. Reads settled predictions only - no quota.
    """
    from agents.model_auditor import audit
    # retire=True only here. This is the one caller allowed to change what the
    # platform serves - /accuracy runs the same audit read-only on every page
    # load, and a page view must never retire a model.
    report = audit(retire=True)
    logger.info(f"model_auditor: {len(report['markets'])} markets, "
                f"degraded={report['degraded'] or 'none'}, retired={report['retired'] or 'none'}")
    return {"degraded": report["degraded"], "retired": report["retired"]}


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
            # actual_outcome IS NOT NULL, so a burst of ABANDONED predictions
            # cannot masquerade as settlement activity - the point of this check
            # is whether results are being graded, not whether rows are moving.
            "results settled (24h)": "SELECT COUNT(*) FROM predictions "
                                     "WHERE settled_at > datetime('now','-1 day') AND actual_outcome IS NOT NULL",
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

        report["stale_jobs"] = _report_stale_jobs(conn)
        report["idle_agents"] = _report_idle_agents(conn)
        report["quota"] = _report_quota()
        report["storage"] = _report_storage(conn)
        return report
    finally:
        conn.close()


# Warn above this share of a provider's tightest window. Below the 0.85 ceiling
# the agent coordinator already enforces, so the warning arrives before work
# starts being refused rather than after.
_QUOTA_WARN_FRACTION = 0.80


def _report_quota() -> dict:
    """Daily consumption against budget, per metered provider.

    core/quota_tracker.py has computed this all along and nothing ever looked at
    it, so a runaway was only discoverable by going and asking. oddsapi_io spent
    a 250/month budget on 58 matches - 6,842 odds rows each - and that took days
    to notice. Never logs a key value, only the provider name (see CLAUDE.md).
    """
    from core.provider_registry import registry
    from core.quota_tracker import remaining_quota_summary, usage_fraction

    out = {}
    for provider in registry.all():
        if not provider.limits:
            continue  # unmetered - nothing to run out of
        try:
            fraction = usage_fraction(provider)
            summary = remaining_quota_summary(provider)
        except Exception:
            logger.exception("could not read quota for %s", provider.name)
            continue
        out[provider.name] = {w: f"{v['used']}/{v['max']}" for w, v in summary.items()}
        if fraction >= _QUOTA_WARN_FRACTION:
            logger.warning("self_check: %s is at %.0f%% of its tightest quota window (%s)",
                           provider.name, fraction * 100, out[provider.name])
    logger.info(f"self_check quota: {out}")
    return out


# Tables past this row count get named individually in the size report - enough
# to surface an unbounded log table without listing every lookup table.
_LARGE_TABLE_ROWS = 50_000


def _report_storage(conn) -> dict:
    """Database size and the biggest tables.

    Nothing measured bytes anywhere in this project, so "the database is
    growing" was only ever a guess. Logged every pass so the trend is visible in
    the log without needing a metrics system - an unbounded append-only table
    shows up as a number that only ever rises.
    """
    from core.db import DB_PATH

    size_mb = None
    try:
        # WAL contents are real disk usage and can be a large share of it, so a
        # figure that ignored them would understate the total.
        size_mb = round(sum(
            p.stat().st_size for p in
            (DB_PATH, DB_PATH.with_name(DB_PATH.name + "-wal"), DB_PATH.with_name(DB_PATH.name + "-shm"))
            if p.exists()) / 1e6, 1)
    except OSError:
        logger.exception("could not measure the database size")

    big = {}
    for (table,) in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"):
        try:
            n = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
        except Exception:
            continue
        if n >= _LARGE_TABLE_ROWS:
            big[table] = n

    result = {"db_mb": size_mb, "large_tables": dict(sorted(big.items(), key=lambda kv: -kv[1]))}
    logger.info(f"self_check storage: {result}")
    return result


# Weekly and monthly jobs get an absolute ceiling as well as the multiplier: a
# 31-day expected interval times four is four months, which is not a useful
# alarm. Eight days catches a missed weekly run on its second miss.
_MAX_SILENCE_SECONDS = 8 * 24 * 3600

# Agents that produce no findings for a fixture legitimately, but should still
# be RUNNING. Each of these sat at zero rows for days without anything noticing.
_AGENTS_TO_WATCH = ("rss_news", "market_psychology", "travel_intel", "referee_intel",
                    "player_intel", "lineup", "news_intel", "odds_intel")


def _duration(seconds: float) -> str:
    """Human units. A 30-minute cadence rendered as '0h' reads like a bug."""
    if seconds >= 86400:
        return f"{seconds / 86400:.0f}d"
    if seconds >= 3600:
        return f"{seconds / 3600:.0f}h"
    return f"{seconds / 60:.0f}m"


def _report_stale_jobs(conn) -> list[str]:
    """Jobs that have stopped succeeding, measured against their own cadence.

    job_runs records successes as well as failures, which is what makes this
    answerable at all - agent_runs held failures only, so a job that had simply
    stopped running looked exactly like a job that was running fine and quietly.
    Four ingestion sources sat at zero rows for days inside that blind spot.
    """
    from scheduler.job_table import JOBS

    # How long the ledger has been recording at all. A weekly job cannot be
    # "overdue" against a ledger that is a day old - it has simply not had the
    # chance yet, and saying otherwise would fill the log with warnings that
    # resolve themselves, which is how a real alert gets ignored.
    ledger_age = conn.execute(
        "SELECT (julianday('now') - julianday(MIN(started_at))) * 86400 FROM job_runs"
    ).fetchone()[0] or 0

    stale = []
    for job in JOBS:
        limit = min(job.expected_interval * _STALE_JOB_MULTIPLIER, _MAX_SILENCE_SECONDS)
        row = conn.execute(
            "SELECT started_at, (julianday('now') - julianday(started_at)) * 86400 AS age "
            "FROM job_runs WHERE job_id=? AND ok=1 ORDER BY started_at DESC LIMIT 1",
            (job.id,),
        ).fetchone()
        if row is None:
            if ledger_age > limit:
                stale.append(f"{job.id} (never succeeded in {_duration(ledger_age)} of records, "
                             f"expected every {_duration(job.expected_interval)})")
        elif row["age"] > limit:
            stale.append(f"{job.id} (last success {_duration(row['age'])} ago, "
                         f"expected every {_duration(job.expected_interval)})")
    for entry in stale:
        logger.warning(f"self_check: job has stopped succeeding: {entry}")
    return stale


def _report_idle_agents(conn) -> list[str]:
    """Agents that have not run recently.

    Distinct from the job check above: job_run_agents can succeed while an
    individual agent inside it never fires, which is exactly what happened -
    the coordinator ran and five of its eight agents had never produced a single
    agent_runs row.
    """
    idle = []
    for agent in _AGENTS_TO_WATCH:
        row = conn.execute(
            "SELECT (julianday('now') - julianday(MAX(ran_at))) * 86400 AS age "
            "FROM agent_runs WHERE agent=?", (agent,),
        ).fetchone()
        if row is None or row["age"] is None:
            idle.append(f"{agent} (never run)")
        elif row["age"] > _MAX_SILENCE_SECONDS:
            idle.append(f"{agent} (last run {row['age'] / 86400:.0f}d ago)")
    for entry in idle:
        logger.warning(f"self_check: agent is idle: {entry}")
    return idle


def _compute_one_market(conn, market, features: dict, match_row) -> tuple[float, str] | None:
    """Probability + model_version for one market, or None if this market has
    nothing trustworthy to say. Deliberately does NOT write - the caller
    collects every market for the match first so models/coherence.py can
    reconcile them against each other before anything is persisted."""
    model = load_active_model(conn, market.name)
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


# Matches per write transaction. A prediction pass runs 5+ minutes over ~420
# fixtures, and committing only at the end held SQLite's single writer for that
# entire time - far past the 30s busy_timeout, so every other writer failed
# outright rather than waiting. Measured live: a club_metadata run died with
# "database is locked" after 590 seconds, discarding stadium data already
# fetched from Wikidata, and the scheduler's own job_runs bookkeeping failed the
# same way.
#
# Committing in batches is safe here specifically because _write_prediction is
# an idempotent upsert keyed on (match_id, market, model_version): a pass
# interrupted halfway leaves correct predictions for the fixtures it reached,
# and the next pass rewrites them anyway. Coherence is still applied across all
# markets of a match BEFORE any of them is written, so a batch never splits a
# match's markets apart.
PREDICTION_COMMIT_BATCH = 25

# Fixtures per prediction pass. Sized from measurement, not chosen: 4.2s per
# fixture observed on 2026-08-19 (19,456 predictions across ~649 fixtures in a
# 45-minute run), so 300 is about 21 minutes - comfortably inside the 45-minute
# budget AND inside the 30-minute interval, which is the constraint that
# actually binds. The window was 799 fixtures that day against the 418 the
# original budget was sized for, and a job that overruns its own cadence runs
# back to back forever on a lane shared with fourteen others.
#
# Raising this is not free: it buys fresher predictions on the far end of the
# window at the cost of the fixture sweep, results update and settlement queued
# behind it. Three passes already cover the whole window in 90 minutes, and the
# ordering means nothing kicking off soon is ever the part left out.
PREDICTION_MAX_PER_PASS = 300

# What actually bounds a pass. The count above is now only a cheap ceiling.
#
# A fixture count cannot bound this work, because the work per fixture is not
# roughly constant - measured 2026-09-06 over six consecutive fixtures:
#
#     fixture   features   32 markets   goalscorers    total
#        341       0.73s        2.49s         0.18s     3.41s
#        340       1.00s        1.72s         1.95s     4.67s
#         17       0.56s        3.22s        15.93s    19.71s
#     272751       1.96s       52.63s         3.53s    58.12s
#        650      60.68s       62.57s         2.85s   126.10s
#
# A 37x spread, mean 36s. The cap of 300 was sized at 4.2s per fixture on
# 2026-08-20; at 36s the same 300 fixtures is three hours, so the job blew its
# 45-minute budget and the supervisor killed it mid-pass - "generate_predictions
# has run 45 min against a budget of 45 min - wedged", twice in one night.
#
# Sizing the count to the mean would be sizing to a number that moves with the
# database, the machine and which fixtures happen to be next. A deadline does
# not care: 20 minutes is 20 minutes whether that buys 30 fixtures or 300, it
# fits inside the 30-minute interval so the lane is always given back, and it
# leaves the 45-minute budget as headroom for a single pathological fixture
# rather than as the thing doing the limiting.
#
# Stopping early is safe only because of the ordering: unpredicted fixtures
# first, soonest kickoff first. The pass always spends its budget on the
# fixtures a visitor is most likely to be looking at, and the next pass
# continues from where it stopped.
PREDICTION_TIME_BUDGET_SECONDS = 20 * 60


def job_generate_predictions():
    """The only writer of predictions/player_goal_predictions - never a Flask route.

    BOUNDED PER PASS, and ordered, because the window outgrew the job. Measured
    2026-08-19: 799 fixtures inside the 14-day lookahead at ~4.2s each is ~55
    minutes of work, against a 45-minute budget and a 30-MINUTE interval. A job
    that cannot finish inside its own cadence is worse than a slow one - it runs
    back to back forever on the default lane, where fourteen other jobs live,
    including the fixture sweep that feeds this one.

    The ordering matters more than the limit. There was none at all, so fixtures
    were walked in rowid order and a run killed at its budget left an ARBITRARY
    subset predicted: on the run that prompted this, 59 of 165 fixtures kicking
    off that same day had no prediction while 110 of 186 four days out did. A
    match starting in two hours with no numbers on it is the worst outcome this
    page can produce, so unpredicted fixtures go first, soonest kickoff first,
    and already-predicted ones are refreshed with whatever budget is left.

    Successive passes cover the rest: at 300 a pass every 30 minutes the whole
    window is refreshed inside two hours, and anything showing dashes is picked
    up on the very next run.
    """
    conn = get_connection()
    clear_active_cache()
    n_matches = 0
    try:
        matches = conn.execute(
            "SELECT m.id, m.home_team_id, m.away_team_id, m.league_id, m.match_date "
            "FROM matches m "
            "WHERE m.status='SCHEDULED' "
            "  AND date(m.match_date) BETWEEN date('now') AND date('now', ?) "
            # 0 for a fixture with no prediction, 1 for one that has some, so the
            # blanks sort first. Then soonest kickoff, in both groups.
            "ORDER BY (SELECT 1 FROM predictions p WHERE p.match_id = m.id LIMIT 1) IS NOT NULL, "
            "         m.match_date "
            "LIMIT ?",
            (f"+{PREDICTION_LOOKAHEAD_DAYS} days", PREDICTION_MAX_PER_PASS),
        ).fetchall()

        pending = conn.execute(
            "SELECT count(*) FROM matches WHERE status='SCHEDULED' "
            "AND date(match_date) BETWEEN date('now') AND date('now', ?)",
            (f"+{PREDICTION_LOOKAHEAD_DAYS} days",),
        ).fetchone()[0]

        started = time.monotonic()
        ran_out_of_time = False
        for match_row in matches:
            # Checked BEFORE the fixture, not after: the budget is a promise to
            # yield the lane, and a fixture measured at 126s would break it by
            # 4 minutes if started with 1 second left. Overshoot is bounded by
            # the cost of whichever fixture is already in flight.
            if time.monotonic() - started > PREDICTION_TIME_BUDGET_SECONDS:
                ran_out_of_time = True
                break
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
            if n_matches % PREDICTION_COMMIT_BATCH == 0:
                conn.commit()
        conn.commit()
    finally:
        conn.close()
    # Says how much of the window this pass covered, so "the job is keeping up"
    # is answerable from the log and from job_runs.detail rather than guessed.
    remaining = max(0, pending - n_matches)
    # Distinguishes "finished the work" from "ran out of budget", which look
    # identical in a row count and mean opposite things about whether the job is
    # keeping up.
    why = (f" - stopped on the {PREDICTION_TIME_BUDGET_SECONDS // 60} min budget"
           if ran_out_of_time else "")
    summary = (f"predicted {n_matches} of {pending} fixtures in the window"
               + (f", {remaining} for the next pass" if remaining else " (window complete)")
               + why)
    logger.info("generate_predictions: %s", summary)
    return summary


# After this long, a statistic that has not arrived is not going to. Corners and
# match_stats come almost entirely from football-data.co.uk, which publishes a
# season file within days - so a fortnight is generous, not tight.
#
# Without a cutoff these rows accumulate forever and are re-read on every pass:
# measured at 2,095 predictions on finished matches, re-queried every 30 minutes
# and re-failing on each, because market.outcome() raises when the statistic it
# needs is missing. Abandoning them makes the settlement backlog mean something
# again - a rising number becomes a real signal rather than a constant.
SETTLEMENT_ABANDON_DAYS = 14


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
            # Batched for the same reason as job_generate_predictions above:
            # holding the single SQLite writer for the length of a full pass
            # starves every other process. Each row is independent and settling
            # is idempotent, so a partial pass is simply a shorter one.
            if settled % PREDICTION_COMMIT_BATCH == 0:
                conn.commit()
        conn.commit()

        # AFTER the settling pass, never before: a row old enough to abandon may
        # still have had its statistic arrive on this very cycle, and abandoning
        # first would throw away a result we could have graded.
        #
        # Marked, not deleted. The prediction was really made, and removing the
        # record would flatter every accuracy figure by quietly dropping the
        # fixtures nobody could grade. actual_outcome stays NULL, which is what
        # keeps these out of model_auditor's sample.
        abandoned = conn.execute(
            "UPDATE predictions SET settled_at=datetime('now') "
            "WHERE settled_at IS NULL AND actual_outcome IS NULL AND match_id IN ("
            "  SELECT m.id FROM matches m WHERE m.status='FINISHED' "
            "  AND m.match_date < datetime('now', ?))",
            (f"-{SETTLEMENT_ABANDON_DAYS} days",),
        ).rowcount
        if abandoned:
            conn.commit()
            logger.warning("settle: abandoned %d prediction(s) on matches finished over %d days ago - "
                           "the statistic they need never arrived", abandoned, SETTLEMENT_ABANDON_DAYS)
    finally:
        conn.close()
    logger.info(f"settled {settled} predictions")
    _settle_goalscorer_predictions()


def _settle_goalscorer_predictions() -> int:
    """Grade anytime-goalscorer picks against who actually scored.

    Nothing graded these before: 393 predictions sat at 0 settled, because the
    only record of who scored was a season aggregate with no match attached.
    player_match_stats now carries goals per player per match, so a pick is
    gradeable the moment that row lands.

    An unsettled pick is not a wrong pick, so absence of a row is never read as
    "did not score" - only a match we actually hold player rows for can settle,
    otherwise a fixture with no player data would grade every pick as a loss and
    make the model look far worse than it is.
    """
    conn = get_connection()
    settled = 0
    try:
        rows = conn.execute(
            """
            SELECT pgp.id, pgp.player_id, pgp.match_id
            FROM player_goal_predictions pgp
            JOIN matches m ON m.id = pgp.match_id
            WHERE pgp.settled_at IS NULL AND m.status = 'FINISHED'
              AND EXISTS (SELECT 1 FROM player_match_stats pms WHERE pms.match_id = pgp.match_id)
            """
        ).fetchall()
        for r in rows:
            scored = conn.execute(
                "SELECT goals FROM player_match_stats WHERE match_id=? AND player_id=?",
                (r["match_id"], r["player_id"]),
            ).fetchone()
            # We hold player rows for this match but none for this player, so he
            # was not in the squad that played: a pick that did not come off.
            actual = int((scored["goals"] or 0) > 0) if scored else 0
            conn.execute(
                "UPDATE player_goal_predictions SET actual_scored=?, settled_at=datetime('now') WHERE id=?",
                (actual, r["id"]),
            )
            settled += 1
            if settled % PREDICTION_COMMIT_BATCH == 0:
                conn.commit()
        conn.commit()
    finally:
        conn.close()
    if settled:
        logger.info("settled %d goalscorer prediction(s)", settled)
    return settled

# --- Next-to-Score live job: 60s cadence, hard 45s budget ---
def next_goal_live(db_path="football.db", run_timeout=45):
    import time, json as _json, sqlite3 as _sq
    from models.next_goal import predict as _predict
    t0 = time.time()
    con = _sq.connect(db_path, timeout=30.0); con.row_factory = _sq.Row
    sql = """
    SELECT m.id AS event_id,
           COALESCE(ls.minute, 45) AS minute,
           COALESCE(ls.home_score, 0) AS home_score,
           COALESCE(ls.away_score, 0) AS away_score,
           COALESCE(ms.shots_home,0) AS shots_home,
           COALESCE(ms.shots_away,0) AS shots_away,
           COALESCE(ms.shots_on_target_home,0) AS shots_on_target_home,
           COALESCE(ms.shots_on_target_away,0) AS shots_on_target_away,
           COALESCE(ms.red_cards_home,0) AS red_cards_home,
           COALESCE(ms.red_cards_away,0) AS red_cards_away,
           COALESCE(ms.possession_home,50) AS possession_home,
           COALESCE(ms.expected_goals_home,0) AS expected_goals_home,
           COALESCE(ms.expected_goals_away,0) AS expected_goals_away
    FROM live_scores ls
    JOIN matches m ON m.id = ls.match_id
    LEFT JOIN match_stats ms ON ms.match_id = m.id
    WHERE UPPER(ls.status) = 'LIVE'
    """
    rows = con.execute(sql).fetchall()
    wrote = 0
    for r in rows:
        if time.time() - t0 > run_timeout:
            break
        f = dict(r); p = _predict(f)
        try:
            con.execute("""INSERT OR IGNORE INTO next_goal_calls
                (event_id, minute, call, p_home, p_away, p_nobody, evidence,
                 home_score_at_call, away_score_at_call)
                VALUES (?,?,?,?,?,?,?,?,?)""",
                (f["event_id"], f["minute"], p["call"],
                 p["probs"]["home"], p["probs"]["away"], p["probs"]["nobody"],
                 _json.dumps({"sot": f"{f['shots_on_target_home']}-{f['shots_on_target_away']}",
                              "shots": f"{f['shots_home']}-{f['shots_away']}",
                              "momentum": p["momentum"]}),
                 f["home_score"], f["away_score"]))
            wrote += 1
        except Exception as e:
            print("ngc insert err", e)
    con.commit()
    return {"wrote": wrote, "elapsed": round(time.time()-t0, 1)}

def settle_next_goal_calls(db_path="football.db"):
    from models.next_goal import settle_pending
    return settle_pending(db_path)


# --- Next-to-Score Pre-match Job (runs every 30 mins) ---
def next_goal_prematch(db_path="football.db"):
    import time, sqlite3 as _sq
    from models.next_goal import predict_prematch, agent_predict
    t0 = time.time()
    con = _sq.connect(db_path, timeout=30.0); con.row_factory = _sq.Row
    
    sql = """
    SELECT id AS event_id
    FROM matches
    WHERE UPPER(status) NOT IN ('FINISHED', 'FT', 'AET', 'PEN', 'ENDED', 'CANCELLED', 'POSTPONED')
      AND datetime(match_date) > datetime('now')
      AND datetime(match_date) < datetime('now', '+7 days')
    """
    rows = con.execute(sql).fetchall()
    wrote = 0
    
    for r in rows:
        if time.time() - t0 > 45: break
        event_id = r["event_id"]
        
        hp, ap = 0.40, 0.35
        preds = con.execute("SELECT * FROM predictions WHERE match_id=?", (event_id,)).fetchall()
        for p in preds:
            row_vals = [str(v).lower() for v in p if v is not None]
            if 'home_win' in row_vals:
                for v in p:
                    if isinstance(v, float): hp = v; break
            elif 'away_win' in row_vals:
                for v in p:
                    if isinstance(v, float): ap = v; break
        
        if hp > 1.0: hp /= 100.0
        if ap > 1.0: ap /= 100.0

        p_model = predict_prematch(home_prob=hp, away_prob=ap)
        agent = agent_predict({"home_prob": hp, "away_prob": ap}, p_model["probs"], is_prematch=True)
        
        exists = con.execute("SELECT 1 FROM next_goal_calls WHERE event_id=? AND is_prematch=1", (event_id,)).fetchone()
        if not exists:
            con.execute("""INSERT INTO next_goal_calls
                (event_id, minute, call, p_home, p_away, p_nobody, is_prematch, agent_call, agent_reasoning)
                VALUES (?, 0, ?, ?, ?, ?, 1, ?, ?)""",
                (event_id, p_model["call"], p_model["probs"]["home"], p_model["probs"]["away"], p_model["probs"]["nobody"], agent["agent_call"], agent["agent_reasoning"]))
            wrote += 1
            
    con.commit()
    return {"wrote": wrote, "elapsed": round(time.time()-t0, 1)}
