"""Single canonical schema for football.db. Nothing else creates or alters tables."""

import os
import sqlite3
import time
from pathlib import Path

# Where the database lives. Overridable because the default is NOT on a
# persistent disk once this is deployed.
#
# The repo root is the right place on a laptop and the wrong place in a
# container: the Dockerfile persists /app/data, while this resolves to
# /app/football.db - one directory outside it. Left alone, a redeploy would
# silently reset the database to whatever was baked into the image, taking
# 222,357 matches and 1.37M odds rows with it. Models and the
# football-data.co.uk cache already live under data/ and were never at risk,
# which is exactly what would have made the loss confusing.
#
# Set FOOTBALL_DB_PATH to a path on the mounted volume - e.g.
# /app/data/football.db on Fly, or /var/data/football.db on Render.
DB_PATH = Path(os.getenv("FOOTBALL_DB_PATH")
               or Path(__file__).resolve().parent.parent / "football.db")

SCHEMA = """
-- ============================================================
-- Registries: replaces 4 competing league-ID schemes with 1
-- ============================================================

CREATE TABLE IF NOT EXISTS leagues (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    raw_name TEXT NOT NULL,
    country TEXT NOT NULL,
    name TEXT NOT NULL,
    display_name TEXT NOT NULL,
    normalized_key TEXT NOT NULL UNIQUE,
    tier INTEGER NOT NULL DEFAULT 4,
    gender TEXT NOT NULL DEFAULT 'unknown',
    age_group TEXT NOT NULL DEFAULT 'senior',
    category TEXT NOT NULL DEFAULT 'league',
    is_active INTEGER NOT NULL DEFAULT 1,
    notes TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- ============================================================
-- Core entities (teams before anything that references teams)
-- ============================================================

CREATE TABLE IF NOT EXISTS teams (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    short_name TEXT,
    country TEXT,
    league_id INTEGER REFERENCES leagues(id),
    venue_id INTEGER REFERENCES venues(id),
    wikidata_id TEXT,
    -- Squad strength, from the Kaggle transfermarkt export. Total squad market
    -- value is the single best available proxy for how good a side is that does
    -- not come from results we already model - so unlike form, it carries
    -- information the match history does not already contain.
    squad_market_value_eur INTEGER,
    squad_size INTEGER,
    average_age REAL,
    strength_source TEXT,
    strength_fetched_at TEXT
);

-- Stadium reference data, from Wikidata. Coordinates are the point of it: they
-- give travel distance between two clubs and a location to ask a weather API
-- about, neither of which any configured football provider supplies.
--
-- `source_confidence` records how sure the name match was. A club name maps to
-- several Wikidata entities ("Liverpool F.C." also matches a Montevideo club, a
-- reserves side and an amateur club of the same name), so a row that was
-- matched loosely must be distinguishable from one matched exactly rather than
-- silently presented as equally good.
CREATE TABLE IF NOT EXISTS venues (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    city TEXT,
    country TEXT,
    capacity INTEGER,
    surface TEXT,
    latitude REAL,
    longitude REAL,
    opened TEXT,
    wikidata_id TEXT UNIQUE,
    source_provider TEXT,
    source_confidence TEXT,
    fetched_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS league_provider_map (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    league_id INTEGER NOT NULL REFERENCES leagues(id),
    provider_name TEXT NOT NULL,
    provider_league_id TEXT NOT NULL,
    confidence TEXT NOT NULL DEFAULT 'guessed',
    last_verified_at TEXT,
    UNIQUE(league_id, provider_name)
);

CREATE TABLE IF NOT EXISTS team_provider_map (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    team_id INTEGER NOT NULL REFERENCES teams(id),
    provider_name TEXT NOT NULL,
    provider_team_id TEXT NOT NULL,
    confidence TEXT NOT NULL DEFAULT 'guessed',
    last_verified_at TEXT,
    UNIQUE(team_id, provider_name)
);

CREATE TABLE IF NOT EXISTS league_refresh_state (
    league_id INTEGER PRIMARY KEY REFERENCES leagues(id),
    last_fixtures_fetch_at TEXT,
    last_results_fetch_at TEXT,
    last_standings_fetch_at TEXT,
    last_odds_fetch_at TEXT,
    last_success_provider TEXT,
    consecutive_empty_fetches INTEGER NOT NULL DEFAULT 0,
    coverage_status TEXT NOT NULL DEFAULT 'unknown',
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS matches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    league_id INTEGER REFERENCES leagues(id),
    season TEXT,
    home_team_id INTEGER NOT NULL REFERENCES teams(id),
    away_team_id INTEGER NOT NULL REFERENCES teams(id),
    match_date TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'SCHEDULED',
    home_score INTEGER,
    away_score INTEGER,
    home_score_ht INTEGER,
    away_score_ht INTEGER,
    primary_source TEXT,
    referee TEXT,
    raw_data TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS match_provider_map (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id INTEGER NOT NULL REFERENCES matches(id),
    provider_name TEXT NOT NULL,
    provider_match_id TEXT NOT NULL,
    fetched_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(provider_name, provider_match_id)
);

CREATE TABLE IF NOT EXISTS standings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    league_id INTEGER NOT NULL REFERENCES leagues(id),
    season TEXT,
    team_id INTEGER NOT NULL REFERENCES teams(id),
    rank INTEGER NOT NULL,
    played INTEGER,
    won INTEGER,
    drawn INTEGER,
    lost INTEGER,
    goals_for INTEGER,
    goals_against INTEGER,
    goal_difference INTEGER,
    points INTEGER,
    form TEXT,
    snapshot_date TEXT NOT NULL,
    source_provider TEXT,
    fetched_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS players (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    normalized_name TEXT NOT NULL,
    team_id INTEGER REFERENCES teams(id),
    position TEXT,
    date_of_birth TEXT,
    nationality TEXT,
    source_provider TEXT,
    external_ids TEXT,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Where a player was, and when. players.team_id answers "who is at this club
-- NOW"; this answers "who was at this club THEN", and the two are different
-- questions that were being answered by the same single column.
--
-- Built because a transfer used to create a DUPLICATE PLAYER rather than a
-- move: ingestion/squads_ingestion.py looked a player up by (team_id,
-- normalized_name), so the same man at a new club could never match his own
-- row. Measured 2026-08-20: 1,036 of 7,375 player rows were the same person
-- under more than one club - Harry Kane existed twice, at Bayern and at
-- Tottenham, and the goalscorer page offered him as a Spurs candidate while
-- his scoring record sat split across two ids, so neither one saw his real
-- rate.
--
-- to_date NULL means "still there". A move closes the open row and opens a new
-- one, so the history is a chain rather than a set of overlapping claims, and
-- "which club did he score that for" stays answerable after he leaves.
CREATE TABLE IF NOT EXISTS player_team_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    player_id INTEGER NOT NULL REFERENCES players(id),
    team_id INTEGER NOT NULL REFERENCES teams(id),
    from_date TEXT NOT NULL DEFAULT (datetime('now')),
    to_date TEXT,
    -- Which provider observed the player in this squad, and how much that is
    -- worth. A monthly Kaggle dump saying "Kane plays for Tottenham" is a
    -- statement about the past; a live squad fetch is a statement about now,
    -- and without this column the older one silently won on recency of write.
    source_provider TEXT,
    confidence REAL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(player_id, team_id, from_date)
);

CREATE TABLE IF NOT EXISTS player_match_stats (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    player_id INTEGER NOT NULL REFERENCES players(id),
    match_id INTEGER NOT NULL REFERENCES matches(id),
    team_id INTEGER NOT NULL REFERENCES teams(id),
    minutes_played INTEGER,
    goals INTEGER NOT NULL DEFAULT 0,
    assists INTEGER,
    started INTEGER NOT NULL DEFAULT 0,
    position TEXT,
    source_provider TEXT,
    fetched_at TEXT NOT NULL DEFAULT (datetime('now')),
    -- Shot-level detail from the same Bzzoiro per-match payload that already
    -- carries goals and minutes, so these cost no extra request. They matter
    -- because goals are rare: a striker with 4 shots on target and no goal in a
    -- match is a better bet next week than one who never shot, and a rate built
    -- on goals alone cannot tell those two apart. expected_goals is also the
    -- only per-player xG in the platform - the registry lists SportMonks as the
    -- sole xg source and no SportMonks key is configured.
    expected_goals REAL,
    shots_on_target INTEGER,
    total_shots INTEGER,
    big_chance_missed INTEGER,
    UNIQUE(player_id, match_id)
);

-- Append-only time series: odds movement over time is itself a signal, so
-- every fetch inserts a new row. "Current" odds = latest fetched_at per
-- (match_id, bookmaker, market, selection).
CREATE TABLE IF NOT EXISTS odds (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id INTEGER NOT NULL REFERENCES matches(id),
    bookmaker TEXT NOT NULL,
    market TEXT NOT NULL,
    selection TEXT NOT NULL,
    odds_value REAL NOT NULL,
    source_provider TEXT,
    fetched_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Reworked with an audit trail: a reading is only is_validated=1 when the
-- match is FINISHED and not a 0-0 corruption artifact. Rejected candidates
-- are still inserted (is_validated=0 + a note), never silently dropped.
CREATE TABLE IF NOT EXISTS corners (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id INTEGER NOT NULL REFERENCES matches(id),
    home_corners INTEGER,
    away_corners INTEGER,
    source_provider TEXT,
    is_validated INTEGER NOT NULL DEFAULT 0,
    validation_notes TEXT,
    fetched_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(match_id, source_provider)
);

CREATE TABLE IF NOT EXISTS match_stats (
    match_id INTEGER PRIMARY KEY REFERENCES matches(id),
    possession_home INTEGER,
    possession_away INTEGER,
    shots_home INTEGER,
    shots_away INTEGER,
    shots_on_target_home INTEGER,
    shots_on_target_away INTEGER,
    fouls_home INTEGER,
    fouls_away INTEGER,
    yellow_cards_home INTEGER,
    yellow_cards_away INTEGER,
    red_cards_home INTEGER,
    red_cards_away INTEGER,
    -- Team-level expected goals and chance quality, from the same Bzzoiro
    -- per-event payload that already supplies the columns above. xG is the
    -- strongest single predictor of future scoring in the public literature and
    -- the platform had none: the registry's only `xg` provider is SportMonks,
    -- for which no key is configured.
    expected_goals_home REAL,
    expected_goals_away REAL,
    big_chances_home INTEGER,
    big_chances_away INTEGER,
    source_provider TEXT,
    fetched_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS live_scores (
    match_id INTEGER PRIMARY KEY REFERENCES matches(id),
    home_score INTEGER,
    away_score INTEGER,
    status TEXT,
    minute INTEGER,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- ============================================================
-- Predictions. Only scheduler jobs write here - never a Flask route.
-- ============================================================

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id INTEGER NOT NULL REFERENCES matches(id),
    market TEXT NOT NULL,
    model_name TEXT,
    model_version TEXT NOT NULL,
    predicted_probability REAL NOT NULL,
    confidence_score REAL,
    explanation TEXT,
    odds_probability REAL,
    ensemble_probability REAL,
    ensemble_label TEXT,
    actual_outcome INTEGER,
    is_correct INTEGER,
    settled_at TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(match_id, market, model_version)
);

CREATE TABLE IF NOT EXISTS player_goal_predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id INTEGER NOT NULL REFERENCES matches(id),
    player_id INTEGER NOT NULL REFERENCES players(id),
    team_id INTEGER NOT NULL REFERENCES teams(id),
    lambda_expected_goals REAL,
    probability_score REAL NOT NULL,
    rank_in_match INTEGER,
    model_version TEXT NOT NULL,
    narrative_explanation TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    actual_scored INTEGER,
    settled_at TEXT,
    -- Which agent selected and explained this pick, so the page can attribute
    -- it. Separate from model_version, which identifies the Poisson build that
    -- computed the probability.
    predicted_by TEXT,
    -- Brace, hat-trick, four. Same Poisson lambda as probability_score, just
    -- P(X >= n) at a higher n, so they cost no extra modelling. Stored rather
    -- than recomputed on the page so a settled pick can be graded against the
    -- number that was actually shown.
    probability_2plus REAL,
    probability_3plus REAL,
    probability_4plus REAL,
    UNIQUE(player_id, match_id, model_version)
);

CREATE TABLE IF NOT EXISTS standings_mismatches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id INTEGER NOT NULL REFERENCES matches(id),
    league_id INTEGER NOT NULL REFERENCES leagues(id),
    top_team_id INTEGER NOT NULL REFERENCES teams(id),
    top_team_rank INTEGER NOT NULL,
    bottom_team_id INTEGER NOT NULL REFERENCES teams(id),
    bottom_team_rank INTEGER NOT NULL,
    table_size INTEGER NOT NULL,
    snapshot_date TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(match_id)
);

-- ============================================================
-- AI research context
-- ============================================================

-- Retrieved context for one upcoming fixture: injury/lineup news, recent-form
-- write-ups, player-rating commentary. Feeds the LLM analyst on
-- /star-predictions and the AI scouting section on /goalscorers.
--
-- source_provider and source_url are NOT optional. Everything here comes from
-- a web search or news API rather than a stats feed, so it must stay
-- distinguishable from verified data - per CLAUDE.md, search-sourced player
-- data may never be silently folded into a probability. `kind` separates the
-- query intents ('team_news', 'player_ratings', ...) so one can be refreshed
-- without discarding the others.
CREATE TABLE IF NOT EXISTS match_research (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id INTEGER NOT NULL REFERENCES matches(id),
    kind TEXT NOT NULL,
    title TEXT,
    content TEXT NOT NULL,
    source_provider TEXT NOT NULL,
    source_url TEXT,
    fetched_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(match_id, kind, source_url)
);

-- ============================================================
-- Orchestration / quota tracking
-- ============================================================

CREATE TABLE IF NOT EXISTS api_usage_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    provider_name TEXT NOT NULL,
    called_at TEXT NOT NULL DEFAULT (datetime('now')),
    capability TEXT,
    endpoint TEXT,
    status TEXT NOT NULL,
    http_status INTEGER,
    latency_ms REAL,
    rate_limit_remaining_header TEXT,
    error_message TEXT,
    key_index INTEGER NOT NULL DEFAULT 0
);

-- Season-level scoring aggregates (goals + appearances per competition), as
-- published by football-data.org's /scorers endpoint. Separate from
-- player_match_stats because it is COARSER: no per-match minutes, so a rate
-- derived from it assumes a full 90 per appearance and therefore understates
-- the true per-90 rate for substitutes. Kept apart so that approximation is
-- never silently mistaken for real per-match data.
--
-- Exists because player_match_stats is only obtainable from API-Football,
-- which is capped at 100 calls/day per key, while this source has no daily cap.
CREATE TABLE IF NOT EXISTS player_season_stats (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    player_id INTEGER NOT NULL REFERENCES players(id),
    team_id INTEGER REFERENCES teams(id),
    league_id INTEGER REFERENCES leagues(id),
    season TEXT NOT NULL,
    goals INTEGER,
    assists INTEGER,
    penalties INTEGER,
    played_matches INTEGER,
    -- Actual minutes where the provider reports them. Preferred over
    -- played_matches for the rate, since it needs no assumption about how long
    -- a player was on the pitch.
    minutes_played INTEGER,
    source_provider TEXT NOT NULL,
    fetched_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(player_id, league_id, season, source_provider)
);

-- One row per agent invocation. Exists so that "the agent ran and found
-- nothing" is distinguishable from "the agent never ran" - the exact ambiguity
-- that made star-predictions look like the AI was never wired up, when in fact
-- the call had failed and the template silently rendered an empty string.
-- `reason` is populated on every non-success outcome.
CREATE TABLE IF NOT EXISTS agent_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    agent TEXT NOT NULL,
    match_id INTEGER REFERENCES matches(id),
    ok INTEGER NOT NULL DEFAULT 0,
    findings INTEGER NOT NULL DEFAULT 0,
    reason TEXT,
    ran_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- One row per scheduled job execution, SUCCESS OR FAILURE.
--
-- agent_runs above carries job failures (written as agent='job:<id>'), and that
-- asymmetry turned out to matter: recording only failures makes "this job has
-- been succeeding quietly" and "this job has not run in five days" look
-- identical. Four ingestion sources - Wikidata, Kaggle, OpenFootball and RSS -
-- sat at zero rows for days behind exactly that blind spot, because nothing
-- could answer "when did club_metadata last complete?".
--
-- finished_at is NULL while a job is in flight, which is also how the
-- supervisor tells a job that is merely slow from one that is wedged.
CREATE TABLE IF NOT EXISTS job_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    started_at TEXT NOT NULL DEFAULT (datetime('now')),
    finished_at TEXT,
    ok INTEGER,
    duration_ms REAL,
    detail TEXT
);

-- Precomputed model inputs, one row per finished match.
--
-- Feature building costs ~97ms per match, and every market retrains over the
-- same corpus - so a full retrain spent roughly six hours recomputing values
-- that cannot change, since a finished match's form windows are fixed the
-- moment it ends. Two training runs died to this before it was materialised:
-- one at 18.4 hours with zero of 32 markets written.
--
-- `feature_values` is a JSON ARRAY, not an object, ordered to match
-- features/team_features.py::FEATURE_COLUMNS - roughly a third the bytes of
-- repeating 90 key names on every one of 214k rows. That is only safe because
-- `feature_hash` pins the column list that produced it: change FEATURE_COLUMNS
-- and the hash changes, every row is stale by definition, and
-- features/feature_store.py recomputes rather than silently mapping values onto
-- the wrong names.
--
-- Deliberately not 90 typed columns. The feature set changes often (65 -> 90 in
-- one session), and each change would otherwise be a schema migration on a
-- 214k-row table.
-- Named feature_values, not values: `values` is a SQL keyword and would need
-- quoting in every statement that touches it.
CREATE TABLE IF NOT EXISTS match_features (
    match_id INTEGER PRIMARY KEY REFERENCES matches(id),
    feature_hash TEXT NOT NULL,
    feature_values TEXT NOT NULL,
    computed_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Answers to "which entity is this, really" - cached forever.
--
-- Name matching, not quota, has been the binding constraint again and again:
-- Kaggle matched 230 of 796 clubs, so 566 teams have no squad data; Wikidata
-- matched 38 of 60 and refused 12 as ties ("Bournemouth F.C." vs "AFC
-- Bournemouth"); 96 leagues sit at country 'Unknown' holding 69,347 matches.
-- Search providers can settle those, and they sit at ~10% of capacity.
--
-- Cached because a club's identity does not change. Asking twice spends a
-- provider call to learn something already known, and the whole point of using
-- the idle keys is that they stay idle enough to be there when needed.
--
-- FAILURES ARE CACHED TOO, with a shorter life. A question that returned
-- nothing will usually keep returning nothing, and re-asking it on every pass
-- is how a bounded budget gets spent entirely on the unanswerable.
CREATE TABLE IF NOT EXISTS entity_resolutions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    -- What KIND of thing was being identified: 'team_country', 'league_country',
    -- 'team_alias', 'venue'. Kept open rather than constrained, so a new
    -- resolver does not need a migration.
    kind TEXT NOT NULL,
    query TEXT NOT NULL,
    -- Extra scoping, e.g. the country we already believed. Part of the identity
    -- of the question: "Liverpool" in England and in Uruguay are not the same
    -- lookup.
    context TEXT NOT NULL DEFAULT '',
    resolved_value TEXT,
    confidence REAL,
    -- Which evidence settled it, so a wrong answer can be traced to its source
    -- rather than merely deleted.
    evidence TEXT,
    source_provider TEXT,
    resolved_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(kind, query, context)
);

-- Small key/value scratchpad for resumable ingestion. The history backfill
-- walks ~345 pages of provider results and must pick up where it stopped
-- rather than re-fetching from the start on every scheduler cycle.
CREATE TABLE IF NOT EXISTS ingest_state (
    key TEXT PRIMARY KEY,
    value TEXT,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS model_registry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    market TEXT NOT NULL,
    model_path TEXT,
    trained_at TEXT NOT NULL DEFAULT (datetime('now')),
    n_train INTEGER,
    n_test INTEGER,
    accuracy REAL,
    brier_score REAL,
    log_loss REAL,
    roc_auc REAL,
    -- |mean(predicted) - observed rate| on the held-out slice. Recorded
    -- separately from brier_score because Brier conflates calibration with
    -- discrimination, and accuracy can't see calibration at all: on a
    -- 2.3%-base-rate market an always-"no" model scores 97.7% accuracy.
    calibration_error REAL,
    is_active INTEGER NOT NULL DEFAULT 0,
    notes TEXT
);

-- ============================================================
-- Indexes
-- ============================================================

CREATE INDEX IF NOT EXISTS idx_matches_league_date ON matches(league_id, match_date);
CREATE INDEX IF NOT EXISTS idx_matches_status_date ON matches(status, match_date);
CREATE INDEX IF NOT EXISTS idx_matches_home_team ON matches(home_team_id);
CREATE INDEX IF NOT EXISTS idx_matches_away_team ON matches(away_team_id);
-- Composite indexes for "this team's matches before date X, ordered by date"
-- (features/team_features.py's rolling-form lookups) - without these, SQLite
-- picks idx_matches_status_date and scans every match up to that date instead
-- of seeking directly to this team's rows, which gets slower as history grows.
CREATE INDEX IF NOT EXISTS idx_matches_home_status_date ON matches(home_team_id, status, match_date);
CREATE INDEX IF NOT EXISTS idx_matches_away_status_date ON matches(away_team_id, status, match_date);
-- Covering indexes for "every team's FINISHED-match count" (value_bets.py's
-- history-depth check) - status-leading so status='FINISHED' seeks straight
-- in, and covering (team_id included) so SQLite never touches the base table.
CREATE INDEX IF NOT EXISTS idx_matches_status_home ON matches(status, home_team_id);
CREATE INDEX IF NOT EXISTS idx_matches_status_away ON matches(status, away_team_id);
-- features/team_features.py::_referee_tendency asks "this official's matches
-- before date X" once per (referee, month). Without this it scans all 216k
-- matches on every cache miss, which a full-corpus feature build does thousands
-- of times.
CREATE INDEX IF NOT EXISTS idx_matches_referee ON matches(referee, match_date);
CREATE INDEX IF NOT EXISTS idx_standings_league_season ON standings(league_id, season, snapshot_date);
CREATE INDEX IF NOT EXISTS idx_player_match_stats_player ON player_match_stats(player_id);
CREATE INDEX IF NOT EXISTS idx_player_team_history_player ON player_team_history(player_id);
-- Partial index on the open spells only: "who is in this squad now" is the
-- question asked on every goalscorer prediction, and it is a small slice of a
-- table that only grows.
CREATE INDEX IF NOT EXISTS idx_player_team_history_current
    ON player_team_history(team_id) WHERE to_date IS NULL;
-- The duplicate hunt groups by name, and it walks every player row.
CREATE INDEX IF NOT EXISTS idx_players_normalized_name ON players(normalized_name);
CREATE INDEX IF NOT EXISTS idx_odds_match_market ON odds(match_id, market);
-- odds is an append-only time series, so "current price" means the latest row
-- per (match, bookmaker, market, selection) - one upcoming match already
-- carries 27k rows covering only 3.9k distinct lines (~7 snapshots each).
-- This index matches that exact partition+order so the ROW_NUMBER() window in
-- /odds and /value-bets can be served by an index scan instead of sorting
-- tens of thousands of rows per page load.
CREATE INDEX IF NOT EXISTS idx_odds_latest_price
    ON odds(match_id, bookmaker, market, selection, fetched_at DESC);
CREATE INDEX IF NOT EXISTS idx_match_research_match ON match_research(match_id, kind);
CREATE INDEX IF NOT EXISTS idx_agent_runs_match ON agent_runs(match_id, agent, ran_at DESC);
-- "when did this job last succeed" is the freshness question job_self_check
-- asks about all 27 jobs on every pass, so it seeks per job_id and takes the
-- newest row rather than scanning the ledger.
CREATE INDEX IF NOT EXISTS idx_job_runs_job_time ON job_runs(job_id, started_at DESC);
-- features/feature_store.py sweeps for rows built against a superseded
-- FEATURE_COLUMNS, which is every row the moment the feature set changes.
CREATE INDEX IF NOT EXISTS idx_match_features_hash ON match_features(feature_hash);
CREATE INDEX IF NOT EXISTS idx_corners_match ON corners(match_id);
CREATE INDEX IF NOT EXISTS idx_predictions_match ON predictions(match_id);
CREATE INDEX IF NOT EXISTS idx_predictions_market ON predictions(market);
CREATE INDEX IF NOT EXISTS idx_player_goal_predictions_match ON player_goal_predictions(match_id);
CREATE INDEX IF NOT EXISTS idx_api_usage_provider_time ON api_usage_log(provider_name, called_at);
CREATE INDEX IF NOT EXISTS idx_leagues_tier ON leagues(tier, is_active);
"""


# How long a writer waits for the lock before giving up. Raised from 5s: there
# are now four processes that can hold the SQLite writer - the scheduler's
# default lane, its bulk lane, a manual scheduler/run_job.py run, and Flask -
# and 5 seconds was not enough to survive a long bulk import. Measured: an
# openfootball sync held the writer long enough that a concurrent club_metadata
# run failed outright with "database is locked", throwing away work that had
# already been fetched.
#
# Waiting is strictly better than failing here. Every writer in this codebase
# holds the lock for a short, bounded transaction, so a long wait means
# contention rather than deadlock - and the alternative is discarding data that
# has already been paid for in provider quota (see agents/coordinator.py's
# _write_with_retry, added after a lock discarded 21 fetched news findings).
BUSY_TIMEOUT_MS = 30_000


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=BUSY_TIMEOUT_MS / 1000)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


WRITE_RETRIES = 5
WRITE_BACKOFF_SECONDS = 2.0


def write_with_retry(conn: sqlite3.Connection, write):
    """Run `write(conn)` and commit, waiting out a busy writer rather than failing.

    BUSY_TIMEOUT_MS already makes a writer wait, but it is not always enough:
    up to four processes share this file, and a bulk pass - a feature backfill,
    an openfootball import - can hold the writer past any fixed timeout. What
    happens then is the part worth avoiding, because SQLite raises and the
    caller usually has no retry, so work already done is simply discarded.

    Both observed live: a lock threw away 21 news findings already paid for in
    provider quota, and a feature backfill died after 6,400 rows of computation.
    Neither failure was a deadlock - every writer here holds a short
    transaction - so waiting is always the right move.

    Only retries lock/busy errors. A constraint violation or a schema error is a
    real bug and must surface immediately rather than be attempted five times.
    """
    last_error: Exception | None = None
    for attempt in range(WRITE_RETRIES):
        try:
            result = write(conn)
            conn.commit()
            return result
        except sqlite3.OperationalError as exc:
            message = str(exc).lower()
            if "locked" not in message and "busy" not in message:
                raise
            last_error = exc
            conn.rollback()
            if attempt + 1 < WRITE_RETRIES:
                time.sleep(WRITE_BACKOFF_SECONDS * (attempt + 1))
    raise last_error if last_error else RuntimeError("write failed without an error")


def commit_with_retry(conn: sqlite3.Connection) -> None:
    """Commit already-staged work, waiting out a busy writer.

    Distinct from write_with_retry above, and the difference matters: that one
    rolls back and re-runs the write, which is only possible when the caller
    still has the data to hand. An ingestion loop has already spent a network
    call and staged the inserts, so a rollback would discard prices that cost
    real provider quota to fetch. Retrying the commit alone keeps them - the
    transaction is still intact after a busy error, nothing has been lost yet.

    This is what turned a lock into a lost run: ingest_odds died with "database
    is locked" 126 seconds in, abandoning odds for every fixture it had not yet
    committed, at a moment when only 6 of 388 upcoming matches had a price at
    all.
    """
    last_error: Exception | None = None
    for attempt in range(WRITE_RETRIES):
        try:
            conn.commit()
            return
        except sqlite3.OperationalError as exc:
            message = str(exc).lower()
            if "locked" not in message and "busy" not in message:
                raise
            last_error = exc
            if attempt + 1 < WRITE_RETRIES:
                time.sleep(WRITE_BACKOFF_SECONDS * (attempt + 1))
    raise last_error if last_error else RuntimeError("commit failed without an error")


def _migrate_additive_columns(conn: sqlite3.Connection) -> None:
    """CREATE TABLE IF NOT EXISTS above only shapes brand-new tables - it never
    adds a column to a table that already exists on disk. This is the one
    place (per this module's own rule) that carries a column added to SCHEMA
    forward onto an already-existing database, guarded so it's a no-op once
    applied.
    """
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(api_usage_log)")}
    if "key_index" not in existing:
        conn.execute("ALTER TABLE api_usage_log ADD COLUMN key_index INTEGER NOT NULL DEFAULT 0")

    existing = {row["name"] for row in conn.execute("PRAGMA table_info(model_registry)")}
    if "calibration_error" not in existing:
        conn.execute("ALTER TABLE model_registry ADD COLUMN calibration_error REAL")

    existing = {row["name"] for row in conn.execute("PRAGMA table_info(match_research)")}
    if "confidence" not in existing:
        conn.execute("ALTER TABLE match_research ADD COLUMN confidence REAL")

    # Real minutes turn the season aggregate from an approximation into an
    # exact per-90 rate. football-data.org's scorer tables give goals and
    # appearances only, forcing an "assume a full 90 each time" assumption that
    # understates substitutes; Bzzoiro's per-match player stats carry actual
    # minutes, so where they exist the rate needs no assumption at all.
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(player_season_stats)")}
    if "minutes_played" not in existing:
        conn.execute("ALTER TABLE player_season_stats ADD COLUMN minutes_played INTEGER")

    # Team xG and chance quality, from the per-event payload corners already
    # fetches. See the note on the match_stats definition above.
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(match_stats)")}
    for column, ddl in (("expected_goals_home", "REAL"), ("expected_goals_away", "REAL"),
                        ("big_chances_home", "INTEGER"), ("big_chances_away", "INTEGER")):
        if column not in existing:
            conn.execute(f"ALTER TABLE match_stats ADD COLUMN {column} {ddl}")

    # Which component produced a goalscorer pick, so the page can attribute it
    # instead of presenting an unsourced number. Distinct from model_version:
    # that says which Poisson build computed the probability, this says which
    # agent selected and explained it.
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(player_goal_predictions)")}
    if "predicted_by" not in existing:
        conn.execute("ALTER TABLE player_goal_predictions ADD COLUMN predicted_by TEXT")
    for column in ("probability_2plus", "probability_3plus", "probability_4plus"):
        if column not in existing:
            conn.execute(f"ALTER TABLE player_goal_predictions ADD COLUMN {column} REAL")

    # Shot detail per player-match. Free in the Bzzoiro payload we already
    # request, and the only per-player xG available - the registry's only `xg`
    # provider is SportMonks, which has no key configured.
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(player_match_stats)")}
    for column, ddl in (("expected_goals", "REAL"), ("shots_on_target", "INTEGER"),
                        ("total_shots", "INTEGER"), ("big_chance_missed", "INTEGER")):
        if column not in existing:
            conn.execute(f"ALTER TABLE player_match_stats ADD COLUMN {column} {ddl}")

    # football-data.co.uk carries the referee name for the English and Scottish
    # divisions (measured: populated there, empty everywhere else), which is the
    # only referee feed configured. Stored on the match rather than in its own
    # table because it is one nullable string per match with no other attributes.
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(matches)")}
    if "referee" not in existing:
        conn.execute("ALTER TABLE matches ADD COLUMN referee TEXT")

    # Venue metadata (Wikidata). Coordinates are what the travel and weather
    # agents need and no football provider here supplies.
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(teams)")}
    if "venue_id" not in existing:
        conn.execute("ALTER TABLE teams ADD COLUMN venue_id INTEGER REFERENCES venues(id)")
    if "wikidata_id" not in existing:
        conn.execute("ALTER TABLE teams ADD COLUMN wikidata_id TEXT")
    for column, ddl in (("squad_market_value_eur", "INTEGER"), ("squad_size", "INTEGER"),
                        ("average_age", "REAL"), ("strength_source", "TEXT"),
                        ("strength_fetched_at", "TEXT")):
        if column not in existing:
            conn.execute(f"ALTER TABLE teams ADD COLUMN {column} {ddl}")


def init_db(db_path: Path = DB_PATH) -> None:
    conn = get_connection(db_path)
    try:
        conn.executescript(SCHEMA)
        _migrate_additive_columns(conn)
        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    init_db()
    print(f"Schema initialized at {DB_PATH}")
