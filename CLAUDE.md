# Football AI Platform — Conventions

## Hard rules

- **`core/db.py::init_db()` is the only place tables are created.** Never `ALTER TABLE` or create tables from a script or route — this is exactly what made the legacy schema unmanageable.
- **Only scheduler jobs (`scheduler/jobs.py`) write to `predictions` / `player_goal_predictions` / `standings_mismatches`.** Flask routes are read-only against these tables. The legacy `/dashboard` route logged a prediction on every GET request with no uniqueness constraint, which is why it had 10,960 rows for a handful of real matches — don't reintroduce that.
- **LLM and web-search providers (`llm_narrative`, `web_search` capabilities) can never serve a probability-bearing capability** (`fixtures`, `odds`, `standings`, etc.). This is enforced structurally in `core/provider_registry.py`, not just by convention. An LLM may only phrase an already-computed number, never invent one.
- **Never print, log, or persist a full API key value.** Always mask (first few chars + last 4) in any diagnostic output, including `scripts/test_api_keys.py` and `api_usage_log`.
- **Corners are only trusted when `is_validated=1`** (FINISHED match, not a 0-0 reading). Legacy corner data had silent corruption; training queries must always filter on this.
- **Chronological train/test split is ascending by date, holding out the most recent ~15-20%.** The legacy trainer did this backwards (tested on the oldest data) — don't reintroduce that bug.
- **One global model per market**, not one per league — the long-tail leagues don't have enough data individually; league-environment-rate features let a global model adapt.
- SQLite runs in WAL mode with `busy_timeout=30000` (`core/db.py::BUSY_TIMEOUT_MS`) because up to four processes share `football.db`: the scheduler's two executor lanes, a manual `scheduler/run_job.py`, and Flask. Waiting beats failing — every writer holds a short transaction, so contention is not deadlock, and giving up throws away data already paid for in provider quota.
- **Everything the scheduler runs is declared once in `scheduler/job_table.py`** — cadence, lane, and runtime budget. `build_scheduler()`, `scheduler/run_job.py`, the admin trigger route and the freshness check all read that one list. Don't add a job by calling `add_job` directly, and don't hardcode a second list of job names.
- **Only `model_registry.is_active=1` may serve a model.** Load through `models/base_market_model.py::load_active_model`, never `MarketModel.load` by filename — that is how a model retired for being worse than random kept being served.

## Layout

- `config/` — provider registry (`providers.yaml`), market definitions (`market_definitions.yaml`), the raw league list and its parsing fixups.
- `core/` — db schema, settings, the provider orchestrator/quota tracker.
- `ingestion/` — one adapter per provider under `providers/`, plus the ingestion pipelines that call them through the orchestrator (never directly).
- `features/`, `models/` — feature engineering and the generic per-market training/prediction pipeline.
- `scheduler/` — the only process that ingests data and writes predictions, runs continuously and separately from Flask.
- `app/` — Flask factory + routes, read-only against prediction data.

`_legacy_backup/` is the previous implementation, moved (not deleted) during the rebuild. Don't reference it from live code — it's there for the one-time history backfill and for manual inspection only.
