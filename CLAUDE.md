# Football AI Platform — Conventions

## Hard rules

- **`core/db.py::init_db()` is the only place tables are created.** Never `ALTER TABLE` or create tables from a script or route — this is exactly what made the legacy schema unmanageable.
- **Only scheduler jobs (`scheduler/jobs.py`) write to `predictions` / `player_goal_predictions` / `standings_mismatches`.** Flask routes are read-only against these tables. The legacy `/dashboard` route logged a prediction on every GET request with no uniqueness constraint, which is why it had 10,960 rows for a handful of real matches — don't reintroduce that.
- **LLM and web-search providers (`llm_narrative`, `web_search` capabilities) can never serve a probability-bearing capability** (`fixtures`, `odds`, `standings`, etc.). This is enforced structurally in `core/provider_registry.py`, not just by convention. An LLM may only phrase an already-computed number, never invent one.
- **Never print, log, or persist a full API key value.** Always mask (first few chars + last 4) in any diagnostic output, including `scripts/test_api_keys.py` and `api_usage_log`.
- **Corners are only trusted when `is_validated=1`** (FINISHED match, not a 0-0 reading). Legacy corner data had silent corruption; training queries must always filter on this.
- **Chronological train/test split is ascending by date, holding out the most recent ~15-20%.** The legacy trainer did this backwards (tested on the oldest data) — don't reintroduce that bug.
- **One global model per market**, not one per league — the long-tail leagues don't have enough data individually; league-environment-rate features let a global model adapt.
- SQLite runs in WAL mode with `busy_timeout=5000` because the Flask app and the scheduler are two separate processes sharing `football.db`.

## Layout

- `config/` — provider registry (`providers.yaml`), market definitions (`market_definitions.yaml`), the raw league list and its parsing fixups.
- `core/` — db schema, settings, the provider orchestrator/quota tracker.
- `ingestion/` — one adapter per provider under `providers/`, plus the ingestion pipelines that call them through the orchestrator (never directly).
- `features/`, `models/` — feature engineering and the generic per-market training/prediction pipeline.
- `scheduler/` — the only process that ingests data and writes predictions, runs continuously and separately from Flask.
- `app/` — Flask factory + routes, read-only against prediction data.

`_legacy_backup/` is the previous implementation, moved (not deleted) during the rebuild. Don't reference it from live code — it's there for the one-time history backfill and for manual inspection only.
