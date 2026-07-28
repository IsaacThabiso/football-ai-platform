# Football AI Platform

Autonomous football (soccer) prediction platform. Python + SQLite, free-tier APIs only.

## Setup

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`.env` already exists with real API keys. If starting fresh, copy `.env.example` to `.env` and fill in keys.

## First run

```bash
python core\db.py                          # create the schema
python scripts\parse_leagues.py            # parse config\leagues_raw.txt into the leagues table
python scripts\test_api_keys.py            # verify which providers actually work
python scripts\backfill_legacy_history.py  # import reusable history from _legacy_backup\football.db
python scripts\initial_train_all_markets.py  # bootstrap-train every market model
```

## Running

Two separate processes:

```bash
python run.py                          # Flask web app (http://127.0.0.1:8000)
python -m scheduler.scheduler_app      # background ingestion/prediction scheduler
```

Open `/dashboard`, `/goalscorers`, `/mismatches`, `/leagues`, `/admin/providers`, `/value-bets`, `/star-predictions`.

## Tests

```bash
pytest tests/
```

## Architecture

See `CLAUDE.md` for conventions and `config/providers.yaml` / `config/market_definitions.yaml` for the provider and market registries. Historical context and the original design rationale live in the planning doc used to build this (ask if you need it).

`_legacy_backup/` contains the previous implementation (moved, not deleted) plus a verbatim copy of the original `football.db` — kept for reference and as the source for the one-time history backfill.
