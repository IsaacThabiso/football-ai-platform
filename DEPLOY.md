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

On boot, training runs **only when the models no longer match the current
feature set** — compared by column count against `FEATURE_COLUMNS`, so a deploy
that changes features retrains itself and one that does not starts instantly.

## Retraining, and why it is not a 2-day timer

After boot, `retrain_models` is polled **hourly** and retrains whenever the
newest model in `model_registry` is more than **2 days** old
(`scheduler.jobs.RETRAIN_INTERVAL_DAYS`). Nearly every poll is a no-op that logs
how long is left.

It reads the model's *age* rather than counting down from process start on
purpose. An `IntervalTrigger(days=2)` is measured from when the scheduler
started, and this scheduler restarts often — six times across two days in the
supervisor log — so each restart would reset the countdown and training could be
starved indefinitely. Model age survives restarts, which is what makes this a
real loop rather than a timer that keeps getting cancelled.

Two guards:

- A `data/training_in_progress` marker stops a second trainer starting beside
  the first; they would fight over the same model files.
- That marker is aged out after `TRAINING_STALE_HOURS` (12), so a run killed by
  a reboot cannot block retraining forever — a failure that would otherwise look
  exactly like a healthy long run.

An empty registry retrains immediately rather than waiting out the interval, so
a fresh install does not serve nothing for two days.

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
