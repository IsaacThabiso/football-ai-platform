"""APScheduler bootstrap - runs as its own process, separate from Flask.

Running the scheduler in-process with Flask's dev-server reloader would spawn
two competing BackgroundScheduler instances that double-fire every job, so
this is always `python -m scheduler.scheduler_app`, never imported by app/.
"""

import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from apscheduler.events import EVENT_JOB_ERROR, EVENT_JOB_EXECUTED
from apscheduler.executors.pool import ThreadPoolExecutor
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

import ingestion.providers  # noqa: F401 - registers every provider adapter
from scheduler import jobs

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# Written by a SCHEDULED JOB, not by the main loop, and that distinction is the
# whole point. Jobs run on a single-thread executor, so one hung job blocks every
# other job while the main thread carries on sleeping quite happily. A heartbeat
# from the main loop would therefore keep reporting "alive" through exactly the
# failure that matters. Writing it from inside the executor means the file goes
# stale the moment the queue stops draining, which is what scheduler/supervisor.py
# watches for.
HEARTBEAT_PATH = Path(__file__).resolve().parent.parent / "scheduler.heartbeat"
HEARTBEAT_INTERVAL_MINUTES = 2


def _write_heartbeat():
    HEARTBEAT_PATH.write_text(str(time.time()), encoding="utf-8")


def _on_job_event(event):
    """APScheduler swallows job exceptions by default.

    A job that throws on every cycle is then indistinguishable in the log from a
    job that is simply quiet - which is how a broken ingest can run for hours
    looking healthy. Errors are logged with the traceback and recorded in the
    agent_runs ledger so the failure is queryable rather than only greppable.
    """
    if event.exception is None:
        return
    logger.error("job %s raised", event.job_id, exc_info=event.exception)
    try:
        from core.db import get_connection
        conn = get_connection()
        try:
            conn.execute(
                "INSERT INTO agent_runs (agent, match_id, ok, reason, findings, ran_at) "
                "VALUES (?, NULL, 0, ?, 0, datetime('now'))",
                (f"job:{event.job_id}", str(event.exception)[:400]),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception:
        # Never let the failure reporter become a second failure - if the
        # database is locked or the ledger is missing, the log line above is
        # still on disk and the supervisor still sees the heartbeat.
        logger.exception("could not record job failure for %s", event.job_id)


def build_scheduler() -> BackgroundScheduler:
    # A single worker thread: max_instances=1 below only stops one job from
    # overlapping itself, not two DIFFERENT jobs from running concurrently in
    # separate threads - which happened live (job_ingest_tier1_tier2_fixtures
    # and job_ingest_corners both fired at the same instant) and crashed with
    # "database is locked", since every job shares one SQLite writer. Jobs are
    # individually quick enough that serializing them is the simpler fix versus
    # per-call retry/backoff; misfire_grace_time below absorbs the resulting delay.
    scheduler = BackgroundScheduler(timezone="UTC", executors={"default": ThreadPoolExecutor(1)})
    common = {"max_instances": 1, "coalesce": True, "misfire_grace_time": 300}

    scheduler.add_job(jobs.job_ingest_tier1_tier2_fixtures, IntervalTrigger(minutes=15), id="tier1_fixtures", **common)
    scheduler.add_job(jobs.job_rotate_tier3_tier4, IntervalTrigger(hours=1), id="tier3_4_rotation", **common)
    scheduler.add_job(jobs.job_update_results, IntervalTrigger(minutes=30), id="update_results", **common)
    scheduler.add_job(jobs.job_settle_predictions, IntervalTrigger(minutes=30), id="settle_predictions", **common)
    scheduler.add_job(jobs.job_ingest_corners, IntervalTrigger(minutes=45), id="ingest_corners", **common)
    # Was every 20 minutes - moved to once daily. oddsapi_io/odds_api_io were
    # getting rate-limited on nearly every call at that cadence (confirmed live
    # in scheduler2.log: dozens of consecutive key-rotation lines per cycle),
    # burning through both the primary and fallback key's quota every day.
    # Every 6 hours for the unmetered/underused providers. The previous single
    # daily run was set when all four shared one job and the tightest quota
    # dictated the pace; measured live, odds were 36 hours stale while
    # odds_api_io's 2,000/day budget sat at 0%.
    scheduler.add_job(jobs.job_ingest_odds, IntervalTrigger(hours=6), id="ingest_odds", **common)
    scheduler.add_job(jobs.job_ingest_odds_metered, CronTrigger(hour=2, minute=0),
                      id="ingest_odds_metered", **common)
    # Every 6 hours rather than continuously: team news genuinely changes
    # through the week (injuries, suspensions, lineup leaks), but each run
    # spends real search/news quota, and research_ingestion skips fixtures
    # already covered inside its TTL so repeat runs are cheap.
    scheduler.add_job(jobs.job_ingest_match_research, IntervalTrigger(hours=6), id="ingest_research", **common)
    scheduler.add_job(jobs.job_refresh_standings_tier1, CronTrigger(hour=4, minute=0), id="standings_tier1", **common)
    scheduler.add_job(jobs.job_refresh_standings_tier2, CronTrigger(day_of_week="mon,thu", hour=5), id="standings_tier2", **common)
    scheduler.add_job(jobs.job_run_standings_mismatch_scan, CronTrigger(hour=4, minute=30), id="mismatch_scan", **common)
    # Every 3 hours rather than once at 03:00. This is the only feed for
    # player_match_stats, which the goalscorer model needs, and it had a
    # 304-match backlog it could never clear at one pass per day - especially
    # since a single daily run competed with whatever quota the fixture sweeps
    # had already spent. Each pass is bounded, so the extra runs just work
    # through the backlog whenever budget is available.
    scheduler.add_job(jobs.job_ingest_squads_and_player_stats, IntervalTrigger(hours=3), id="squads_player_stats", **common)
    # Lineup/availability news goes stale fast and only matters near kickoff,
    # so this runs more often than the general research sweep but is capped
    # per pass so it can't drain search quota.
    scheduler.add_job(jobs.job_run_agents, IntervalTrigger(hours=4), id="run_agents", **common)
    # Hourly, bounded per run. History is what the models actually lack, and the
    # provider has ~69,000 finished events against the 17,616 we started with,
    # so this keeps closing that gap between retrains without a long blocking pass.
    scheduler.add_job(jobs.job_backfill_history, IntervalTrigger(hours=1), id="backfill_history", **common)
    scheduler.add_job(jobs.job_generate_predictions, IntervalTrigger(minutes=30), id="generate_predictions", **common)
    scheduler.add_job(jobs.job_retrain_models, CronTrigger(day_of_week="sun", hour=3), id="retrain_models", **common)
    scheduler.add_job(jobs.job_test_provider_health, CronTrigger(hour=1), id="provider_health", **common)
    scheduler.add_job(jobs.job_prune_logs, CronTrigger(day_of_week="sun", hour=2), id="prune_logs", **common)
    # Weekly: football-data.co.uk publishes a few times a week, and a finished
    # season's file never changes again - only the season in progress is
    # re-downloaded, everything else is served from the on-disk cache.
    scheduler.add_job(jobs.job_refresh_football_data, CronTrigger(day_of_week="tue", hour=6),
                      id="refresh_football_data", **common)
    # Liveness, and the cheapest job here by a wide margin. Queued behind
    # everything else on the same single-thread executor, so if any job hangs
    # this stops writing and the supervisor notices.
    scheduler.add_job(_write_heartbeat, IntervalTrigger(minutes=HEARTBEAT_INTERVAL_MINUTES),
                      id="heartbeat", **common)
    scheduler.add_job(jobs.job_self_check, IntervalTrigger(hours=6), id="self_check", **common)
    # Wikidata is keyless and each pass is bounded, but stadium capacity and
    # coordinates change on a scale of years, so daily is already generous.
    scheduler.add_job(jobs.job_refresh_club_metadata, CronTrigger(hour=3, minute=30),
                      id="club_metadata", **common)
    # Monthly - a 213MB download, and squad valuations move on a transfer-window
    # timescale rather than a weekly one.
    scheduler.add_job(jobs.job_refresh_kaggle_datasets, CronTrigger(day=1, hour=5),
                      id="kaggle_datasets", **common)
    scheduler.add_job(jobs.job_sync_openfootball, CronTrigger(day_of_week="wed", hour=6),
                      id="openfootball", **common)
    # Daily, after settlement has had a full cycle to score yesterday's matches.
    scheduler.add_job(jobs.job_audit_models, CronTrigger(hour=7, minute=15),
                      id="audit_models", **common)
    # Every 6 hours. The plain date sweep runs every 15 minutes and covers most
    # of this; the gap-driven pass is for leagues that sweep never reaches, so
    # it needs to be regular but not frequent.
    scheduler.add_job(jobs.job_discover_fixtures, IntervalTrigger(hours=6),
                      id="discover_fixtures", **common)
    return scheduler


def main():
    scheduler = build_scheduler()
    scheduler.add_listener(_on_job_event, EVENT_JOB_ERROR | EVENT_JOB_EXECUTED)
    scheduler.start()
    # Written before the first scheduled run so a supervisor starting alongside
    # us does not read a stale file from the previous process and immediately
    # decide this one is already hung.
    _write_heartbeat()
    logger.info("Scheduler started with %d jobs. Ctrl+C to stop.", len(scheduler.get_jobs()))
    try:
        while True:
            time.sleep(60)
    except (KeyboardInterrupt, SystemExit):
        logger.info("Shutting down scheduler...")
        scheduler.shutdown()


if __name__ == "__main__":
    main()
