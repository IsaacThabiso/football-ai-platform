# Deploying

One command. No cron entry, no scheduled task, nothing registered with the host
operating system — the restart policy belongs to whatever runs the process, and
everything below it is code.

```bash
python main.py
```

Or with Docker:

```bash
docker compose up -d
```

## What happens on boot, and in this order

| | | why this order |
|---|---|---|
| 1 | schema | `init_db()` is idempotent; every later step assumes its tables |
| 2 | **web server** | started BEFORE any slow work — a deploy host health-checks the port within seconds and would kill a healthy build that trained first |
| 3 | scheduler | 28 jobs, supervised, with catch-up for anything overdue |
| 4 | features + models | on a background thread, so the site serves immediately with the models it already has and swaps to fresh ones when training finishes |

Training runs automatically **only when the models no longer match the current
feature set** — compared by column count against `FEATURE_COLUMNS`, so a deploy
that changes features retrains itself and one that does not starts instantly.

## Self-healing

```
main.py (foreground, PID 1)
  └── watchdog
        ├── supervisor ──> scheduler   (restarted if it crashes, freezes, or wedges a job)
        └── web                        (restarted on HTTP health failure, not just a dead pid)
```

`main.py` never detaches, so the host's own restart policy is the only layer
above it. Killing it takes the whole tree down — verified, including the web
server self-healing after a kill.

## Environment

| Variable | Default | Notes |
|---|---|---|
| `PORT` | 8000 | Set by Heroku/Railway/Render/Fly; takes precedence |
| `WEB_HOST` | `127.0.0.1` | Must be `0.0.0.0` in a container |
| `BOOTSTRAP_TRAIN` | `1` | `0` skips the training check on boot |
| `BOOTSTRAP_FEATURE_LIMIT` | `5000` | Matches per feature pass at boot |

API keys come from `.env` — never committed, never logged, and masked in every
diagnostic (`CLAUDE.md`). Run `python -m scripts.check_config_integrity` to
confirm no key is silently unread before deploying.

## Persist these

`football.db` and `data/` hold the database, the 200MB football-data.co.uk
season cache and the trained model artifacts. Without a volume, a redeploy
starts from an empty database and re-downloads everything.
