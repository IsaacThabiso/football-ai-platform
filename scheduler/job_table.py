"""The one definition of what runs, how often, on which lane, and for how long.

This used to be seventy lines of hardcoded scheduler.add_job() calls inside
build_scheduler(), with a second hardcoded list of job names in
app/routes/admin.py and no way at all to run a single job by hand. Three
consequences, all of which cost real time:

  * there was no "run this now". A job on a weekly trigger could only be
    exercised by waiting a week, or by hand-importing whichever underlying
    ingestion function it happened to wrap - which is not the same code path.
  * nothing recorded how long a job was ALLOWED to take, so the supervisor had
    to apply one 45-minute rule to a 3-second heartbeat and a 90-minute
    Wikidata sweep alike (see scheduler/liveness.py).
  * nothing recorded how often a job SHOULD run, so job_self_check could not
    tell a weekly job that had stopped from one that simply was not due.
    _STALE_JOB_MULTIPLIER sat in scheduler/jobs.py, declared and unreferenced,
    waiting for exactly this table.

Everything now reads this list: build_scheduler(), scheduler/run_job.py, the
admin trigger route, and the freshness check.

LANES. All jobs shared one thread because two jobs writing SQLite at the same
instant crashed with "database is locked". Serializing them fixed that and
introduced a new problem: a 90-minute Kaggle download also blocked the
15-minute fixture sweep behind it. So there are two threads, not one and not
many - long, network-bound, low-frequency work goes on `bulk` and leaves the
short high-frequency jobs a lane of their own. Two writers can still collide;
agents/coordinator.py::_write_with_retry is the pattern for handling that where
it matters.
"""

from dataclasses import dataclass
from typing import Callable

from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from scheduler import jobs, liveness

MINUTE = 60
HOUR = 60 * MINUTE
DAY = 24 * HOUR

DEFAULT_LANE = "default"
BULK_LANE = "bulk"
# A third thread, for cheap infrastructure that must never be QUEUED BEHIND real
# work. queue_beat exists to prove the executor drains, and it was sharing the
# one default thread with fifteen jobs - so APScheduler accepted one beat, left
# it queued behind whatever was running, dropped every later one for
# "maximum number of running instances reached (1)", and then discarded the
# queued one as a misfire when the thread finally freed. The signal went silent
# in exactly the circumstances it was built to report on, and last_completed_at
# froze with it.
BEAT_LANE = "beat"


@dataclass(frozen=True)
class Job:
    id: str
    func: Callable
    trigger: object
    #: Seconds this job may run before the supervisor calls it wedged. Sized
    #: from observed runtime with headroom, not guessed - a budget that is too
    #: tight kills healthy work, which is the failure this whole mechanism
    #: exists to stop doing.
    max_runtime: int
    #: Seconds between scheduled runs. Used by job_self_check to decide whether
    #: a job has stopped, not by APScheduler.
    expected_interval: int
    lane: str = DEFAULT_LANE
    #: Whether a restart may run this immediately when it is overdue. True for
    #: everything that fetches data - freshness is the whole point. False for
    #: work heavy enough that running it on an unplanned restart is worse than
    #: waiting for its scheduled slot.
    catch_up: bool = True
    #: Whether a run opens a job_runs row. False only for infrastructure that
    #: writes no data: the queue beat completes 720 times a day, and every one
    #: of those rows is noise in the ledger that job_self_check and
    #: _overdue_job_ids read - as well as a third concurrent SQLite writer, which
    #: is the exact hazard the lane split exists to avoid (see LANES above).
    ledger: bool = True
    note: str = ""


JOBS: tuple[Job, ...] = (
    # ---- fixtures, results, predictions: short, frequent, default lane ----
    Job("tier1_fixtures", jobs.job_ingest_tier1_tier2_fixtures,
        IntervalTrigger(minutes=15), max_runtime=20 * MINUTE, expected_interval=15 * MINUTE),
    Job("tier3_4_rotation", jobs.job_rotate_tier3_tier4,
        IntervalTrigger(hours=1), max_runtime=30 * MINUTE, expected_interval=HOUR),
    Job("update_results", jobs.job_update_results,
        IntervalTrigger(minutes=30), max_runtime=20 * MINUTE, expected_interval=30 * MINUTE),
    Job("settle_predictions", jobs.job_settle_predictions,
        IntervalTrigger(minutes=30), max_runtime=30 * MINUTE, expected_interval=30 * MINUTE),
    # Now fetches full match statistics as well as corners, from the same
    # per-event endpoint - so it makes roughly the same number of requests but
    # keeps every statistic in the response instead of only corner_kicks. The
    # budget is raised because it writes two tables over up to 250 matches.
    # BULK, not default - it was on the fast lane and starving it.
    #
    # This job makes roughly 350 per-match provider calls: match statistics over
    # up to 250 fixtures, then corners over up to 100. Both are count-bounded,
    # and a count does not bound TIME when each unit is a network call - measured
    # 2026-09-06, it ran 247 minutes against its 40-minute budget, and while it
    # held the default lane generate_predictions did not run ONCE in ten hours.
    # 32 executions were skipped that day with "maximum number of running
    # instances reached".
    #
    # That is precisely the lane policy this file already states at the top:
    # long, network-bound, low-frequency work belongs on `bulk`, leaving the
    # short high-frequency jobs a lane of their own. tier1_fixtures every 15
    # minutes, generate_predictions every 30 and update_results every 30 cannot
    # share a lane with something that runs for four hours.
    #
    # The budget stays 40 minutes deliberately. On the bulk lane an overrun no
    # longer blocks the site's freshness, so the supervisor killing it remains
    # the right response to a genuinely stuck run rather than a daily event.
    Job("ingest_corners", jobs.job_ingest_corners,
        IntervalTrigger(minutes=45), max_runtime=40 * MINUTE, expected_interval=45 * MINUTE,
        lane=BULK_LANE),
    # Next-to-Score: lightweight, runs every minute. Hard 45s timeout.
    Job("next_goal_live", jobs.next_goal_live,
        IntervalTrigger(seconds=60), max_runtime=45, expected_interval=60,
        lane=BULK_LANE),
    # Grades pending calls against the live scoreboard.
    Job("settle_next_goal_calls", jobs.settle_next_goal_calls,
        IntervalTrigger(seconds=60), max_runtime=30, expected_interval=60,
        lane=BULK_LANE),
    # Was measured at 5.5 minutes over 418 fixtures. It grew with the window,
    # not with the budget: at 799 fixtures and ~4.2s each it needed ~55 minutes,
    # so it was killed at 45 on three consecutive runs, each time leaving an
    # arbitrary subset of fixtures with no numbers at all.
    #
    # Raising the budget alone would have been the wrong fix. 55 minutes of work
    # on a 30-MINUTE interval means the job never leaves the default lane, and
    # fourteen other jobs live there - including tier1_fixtures, which is what
    # discovers the fixtures this job predicts. The job is bounded per pass
    # instead (jobs.PREDICTION_MAX_PER_PASS), so a pass is ~21 minutes: inside
    # the interval, with the budget kept at 45 as headroom for a slow machine
    # rather than as the thing doing the limiting.
    Job("generate_predictions", jobs.job_generate_predictions,
        IntervalTrigger(minutes=30), max_runtime=45 * MINUTE, expected_interval=30 * MINUTE),

    # ---- standings and health: daily-ish, cheap ----
    Job("standings_tier1", jobs.job_refresh_standings_tier1,
        CronTrigger(hour=4, minute=0), max_runtime=45 * MINUTE, expected_interval=DAY),
    Job("standings_tier2", jobs.job_refresh_standings_tier2,
        CronTrigger(day_of_week="mon,thu", hour=5), max_runtime=45 * MINUTE,
        expected_interval=4 * DAY),
    Job("mismatch_scan", jobs.job_run_standings_mismatch_scan,
        CronTrigger(hour=4, minute=30), max_runtime=30 * MINUTE, expected_interval=DAY),
    Job("provider_health", jobs.job_test_provider_health,
        CronTrigger(hour=1), max_runtime=30 * MINUTE, expected_interval=DAY),
    Job("prune_logs", jobs.job_prune_logs,
        CronTrigger(day_of_week="sun", hour=2), max_runtime=15 * MINUTE, expected_interval=7 * DAY),
    Job("audit_models", jobs.job_audit_models,
        CronTrigger(hour=7, minute=15), max_runtime=30 * MINUTE, expected_interval=DAY),
    # After audit_models, not because it depends on it - because both are the
    # daily "is anything left unattended" cluster. Exists because a retrain
    # updating 25 of 30 .joblib files sat uncommitted for days with nothing
    # between "training finished" and "someone notices git status" - see the
    # job's own docstring for what that cost. catch_up=True deliberately: a
    # missed day is exactly the failure this exists to stop, so running it
    # late is the right behaviour, not a wasted one (contrast retrain_models
    # below, where a missed run is worthless and catch_up is False).
    #
    # Local commit only, never a push - see the job.
    Job("commit_models", jobs.job_commit_retrained_models,
        CronTrigger(hour=7, minute=40), max_runtime=10 * MINUTE, expected_interval=DAY),
    Job("self_check", jobs.job_self_check,
        IntervalTrigger(hours=6), max_runtime=15 * MINUTE, expected_interval=6 * HOUR),
    # Spawns a detached process and returns immediately, so its own budget is
    # tiny - the multi-hour training run it starts is nobody's queue problem.
    #
    # Polled hourly; the JOB decides whether training is owed, by reading how
    # old the newest model in model_registry actually is
    # (jobs.RETRAIN_INTERVAL_DAYS, currently 2). Nearly every run is a cheap
    # no-op that logs how long is left.
    #
    # Deliberately not `IntervalTrigger(days=2)`. An interval is measured from
    # process start, and this scheduler restarts often - six times across two
    # days in the supervisor log - so every restart would reset the countdown
    # and training would be starved indefinitely. Model age cannot be reset by a
    # restart, which is what makes this an actual loop rather than a timer that
    # keeps getting cancelled.
    #
    # catch_up=False because a missed poll is worthless: the next one is an hour
    # away and re-asks the same question. The 5-minute budget covers launching a
    # detached process, not the training itself, which outlives this job.
    Job("retrain_models", jobs.job_retrain_models,
        IntervalTrigger(hours=1), max_runtime=5 * MINUTE,
        expected_interval=HOUR, catch_up=False),

    # ---- bulk lane: long, network-bound, infrequent ----
    Job("ingest_odds", jobs.job_ingest_odds,
        IntervalTrigger(hours=6), max_runtime=HOUR, expected_interval=6 * HOUR, lane=BULK_LANE),
    Job("ingest_odds_metered", jobs.job_ingest_odds_metered,
        CronTrigger(hour=2, minute=0), max_runtime=HOUR, expected_interval=DAY, lane=BULK_LANE),
    Job("ingest_research", jobs.job_ingest_match_research,
        IntervalTrigger(hours=6), max_runtime=90 * MINUTE, expected_interval=6 * HOUR, lane=BULK_LANE),
    Job("squads_player_stats", jobs.job_ingest_squads_and_player_stats,
        IntervalTrigger(hours=3), max_runtime=HOUR, expected_interval=3 * HOUR, lane=BULK_LANE),
    # Runs at half the cadence of the squad fetch above and reads the same
    # feeds, because the question it answers is different: that job asks "who is
    # in this squad", this one asks "and is that where we already had him".
    # Before ingestion/player_identity.py the answer to a mismatch was to invent
    # a second person - which is how Harry Kane ended up a Tottenham goalscorer
    # candidate while playing for Bayern, with his 175 goals split across two
    # ids so neither showed his real rate.
    #
    # Bulk lane: it walks up to 25 clubs and makes a provider call for each.
    Job("reconcile_squads", jobs.job_reconcile_squads,
        IntervalTrigger(hours=6), max_runtime=45 * MINUTE,
        expected_interval=6 * HOUR, lane=BULK_LANE),
    # Eight agents x forty fixtures, each doing its own network calls in
    # sequence. The slowest thing on the queue, and the reason lanes exist.
    Job("run_agents", jobs.job_run_agents,
        IntervalTrigger(hours=4), max_runtime=2 * HOUR, expected_interval=4 * HOUR, lane=BULK_LANE),
    Job("backfill_history", jobs.job_backfill_history,
        IntervalTrigger(hours=1), max_runtime=45 * MINUTE, expected_interval=HOUR, lane=BULK_LANE),
    # Precomputes model inputs for matches that have just finished, so the
    # weekly retrain reads a table instead of spending ~6 hours rebuilding
    # features that cannot change. Bounded per pass; the initial full backfill
    # runs as its own process, not here.
    Job("refresh_features", jobs.job_refresh_features,
        IntervalTrigger(hours=1), max_runtime=45 * MINUTE, expected_interval=HOUR, lane=BULK_LANE),
    # Spends idle web_search capacity on identity questions. 6-hourly rather
    # than hourly: the backlog is finite and shrinking, and the point is to use
    # spare capacity without ever becoming the reason it runs out.
    Job("resolve_entities", jobs.job_resolve_entities,
        IntervalTrigger(hours=6), max_runtime=45 * MINUTE,
        expected_interval=6 * HOUR, lane=BULK_LANE),
    # Runs at half the frequency of fixture discovery and feeds it: a league
    # with no row in league_provider_map cannot be targeted by that job at all,
    # so mapping has to happen first to be worth anything. Daily rather than
    # 6-hourly because provider catalogues change on the scale of seasons, and
    # each pass walks a bounded set of countries.
    # Pure SQL over local tables, so it is cheap and needs no provider budget.
    # Six-hourly rather than daily because the cost of noticing late is that a
    # duplicate league keeps splitting fixtures the whole time it exists.
    Job("check_duplicates", jobs.job_check_duplicates,
        IntervalTrigger(hours=6), max_runtime=15 * MINUTE,
        expected_interval=6 * HOUR, lane=BULK_LANE),
    Job("discover_leagues", jobs.job_discover_leagues,
        IntervalTrigger(hours=24), max_runtime=30 * MINUTE,
        expected_interval=24 * HOUR, lane=BULK_LANE),
    Job("discover_fixtures", jobs.job_discover_fixtures,
        IntervalTrigger(hours=6), max_runtime=90 * MINUTE, expected_interval=6 * HOUR, lane=BULK_LANE),
    # 22 current-season CSVs, not the 522 the initial backfill walked - finished
    # seasons never change and are served from data/raw/football_data/.
    Job("refresh_football_data", jobs.job_refresh_football_data,
        CronTrigger(day_of_week="tue", hour=6), max_runtime=2 * HOUR,
        expected_interval=7 * DAY, lane=BULK_LANE),
    # 60 SPARQL calls at a 60-second timeout each, worst case.
    Job("club_metadata", jobs.job_refresh_club_metadata,
        CronTrigger(hour=3, minute=30), max_runtime=90 * MINUTE, expected_interval=DAY, lane=BULK_LANE),
    # A 213MB download plus a streaming CSV import.
    Job("kaggle_datasets", jobs.job_refresh_kaggle_datasets,
        CronTrigger(day=1, hour=5), max_runtime=3 * HOUR, expected_interval=31 * DAY, lane=BULK_LANE),
    # 3 hours because the first real run took 1h44m: 35 season files, and almost
    # every match in them already exists from football-data.co.uk, so the cost is
    # dedup and team resolution rather than download. Budgeted from that
    # measurement rather than from a guess - an hour would have had the
    # supervisor kill it a little over halfway through.
    Job("openfootball", jobs.job_sync_openfootball,
        CronTrigger(day_of_week="wed", hour=6), max_runtime=3 * HOUR,
        expected_interval=7 * DAY, lane=BULK_LANE),

    # ---- keeping the host awake ----
    # On the BEAT lane, and that is not incidental. Render spins down on absence
    # of inbound HTTP, not on absence of CPU - so an instance twenty minutes into
    # a fixture sweep with no visitors still spins down. Queued behind that sweep
    # on the default lane, this would be dropped exactly when it was the only
    # thing keeping the platform up, which is the failure queue_beat already had.
    #
    # catch_up=False: a missed ping is worthless, the next one is ten minutes
    # away and asks the same question. max_runtime is generous against a 10s
    # timeout - if this ever takes two minutes the pool is wrong, not the ping.
    Job("keep_awake", jobs.job_keep_awake,
        IntervalTrigger(minutes=jobs.KEEP_AWAKE_INTERVAL_MINUTES),
        max_runtime=2 * MINUTE,
        expected_interval=jobs.KEEP_AWAKE_INTERVAL_MINUTES * MINUTE,
        lane=BEAT_LANE, catch_up=False),
)

# Proves the executor is still draining, as distinct from the process being
# alive - see scheduler/liveness.py. Deliberately not in JOBS: it is
# infrastructure, it writes no data, and nothing should offer to "run" it.
QUEUE_BEAT = Job(
    "queue_beat", liveness.queue_beat,
    IntervalTrigger(seconds=liveness.QUEUE_BEAT_INTERVAL_SECONDS),
    max_runtime=5 * MINUTE, expected_interval=liveness.QUEUE_BEAT_INTERVAL_SECONDS,
    lane=BEAT_LANE, ledger=False,
)

BY_ID: dict[str, Job] = {j.id: j for j in JOBS}


def get(job_id: str) -> Job:
    if job_id not in BY_ID:
        raise KeyError(f"unknown job {job_id!r}; known jobs: {', '.join(sorted(BY_ID))}")
    return BY_ID[job_id]
