"""The deployment entrypoint. One command, everything, no host configuration.

    python main.py

Run this and the platform brings itself up: schema, feature store, models,
scheduler, website. It stays in the FOREGROUND on purpose - a container, a
systemd unit, Railway, Render, Fly and Heroku all supervise one process and
restart it if it exits, so the correct shape for a deployed service is exactly
one process that never detaches. start_platform.py is the desktop equivalent
and spawns detached; this does not, and that difference is the whole point.

Nothing here depends on the machine it was written on. There is no scheduled
task, no cron entry, no OS-level registration to forget - the restart policy
belongs to whatever runs this, and everything below it is code.

STARTUP ORDER, and why it is this order:

  1. schema        core/db.py::init_db is idempotent, and every later step
                   assumes its tables exist.
  2. web           started BEFORE any slow work. A deploy platform health-checks
                   the port within seconds of boot and kills the container if
                   nothing answers, so training first would fail the deploy on a
                   healthy build.
  3. scheduler     ingestion and predictions, supervised.
  4. bootstrap     features and models, on a BACKGROUND thread. Both are
                   expensive and neither blocks serving: the site comes up
                   immediately with whatever models it already has, and swaps to
                   fresh ones when training finishes.

Set BOOTSTRAP_TRAIN=0 to skip the training step (useful for a quick restart when
the models are known good).
"""

import logging
import os
import shutil
import signal
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("main")

ROOT = Path(__file__).resolve().parent

# Matches per feature-store pass during bootstrap. Bounded so a cold deploy does
# not sit computing 223k rows before anything else happens - the hourly
# refresh_features job finishes the rest while the platform is already serving.
BOOTSTRAP_FEATURE_LIMIT = int(os.environ.get("BOOTSTRAP_FEATURE_LIMIT", "5000"))

_stopping = threading.Event()


def _bootstrap() -> None:
    """Bring features and models up to date. Runs off the serving path.

    Every step is wrapped: a failure here degrades the platform (older models,
    fewer features) but must never take down a site that is already answering.
    """
    try:
        from core.db import get_connection
        from features.feature_store import FEATURE_HASH, pending_count, refresh_features

        conn = get_connection()
        try:
            pending = pending_count(conn)
            logger.info("bootstrap: feature store hash %s, %d match(es) pending", FEATURE_HASH, pending)
            if pending:
                result = refresh_features(conn, limit=BOOTSTRAP_FEATURE_LIMIT)
                logger.info("bootstrap: features %s", result)
                remaining = pending_count(conn)
                if remaining:
                    logger.info("bootstrap: %d still pending - the hourly refresh_features job "
                                "will finish them", remaining)
        finally:
            conn.close()
    except Exception:
        logger.exception("bootstrap: feature store step failed - continuing with what exists")

    if os.environ.get("BOOTSTRAP_TRAIN", "1") != "1":
        logger.info("bootstrap: BOOTSTRAP_TRAIN=0, leaving the existing models in place")
        return

    try:
        if _models_are_current():
            logger.info("bootstrap: models already match the current feature set - not retraining")
            return
        logger.info("bootstrap: models are stale for this feature set - training now")
        from models.trainer import train_all_markets
        results = train_all_markets()
        deployed = sum(1 for r in results if r.get("deployed"))
        logger.info("bootstrap: trained %d market(s), %d deployed", len(results), deployed)
    except Exception:
        logger.exception("bootstrap: training failed - the previously active models keep serving")


def _models_are_current() -> bool:
    """Whether the live models were built from today's feature set.

    Compares the column count stored inside each artifact against
    FEATURE_COLUMNS. A mismatch means the feature set moved and every active
    model is reading a different vector than the one being computed - which is
    exactly the state a deploy should not ship, and is why this runs
    automatically rather than waiting to be remembered.

    Resolves each artifact by market name, the same way MarketModel.load does,
    and NOT by model_registry.model_path. That column holds whatever absolute
    path the training machine happened to use - the seed database ships rows
    reading C:\\Users\\...\\data\\models\\over_25.joblib - so on any Linux host
    every load raised, this returned False, and a deploy that had perfectly
    good models sitting on disk concluded they were stale and retrained the lot
    on every single boot. Nothing may serve without an is_active=1 row, so the
    registry is still the authority on WHICH markets to check; it is simply not
    the authority on where a file lives on this host.
    """
    import joblib

    from core.db import get_connection
    from features.team_features import FEATURE_COLUMNS
    from models.base_market_model import MODELS_DIR

    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT market FROM model_registry WHERE is_active=1").fetchall()
    finally:
        conn.close()
    if not rows:
        return False
    for row in rows:
        try:
            artifact = joblib.load(MODELS_DIR / f"{row['market']}.joblib")
            if len(artifact["feature_columns"]) != len(FEATURE_COLUMNS):
                return False
        except Exception:
            return False
    return True


def _handle_stop(signum, _frame) -> None:
    logger.info("received signal %s - shutting down", signum)
    _stopping.set()


# A trimmed database committed to the repo: upcoming fixtures, their odds, the
# settled predictions /accuracy is measured from, and all 30 trained models.
# 46MB, against 504MB for the full one, which drops the training corpus - the
# 1.3M historical odds rows and 220k feature rows the site never reads.
SEED_DB = ROOT / "data" / "seed" / "football-seed.db"


def _restore_seed_if_empty() -> None:
    """Put the seed in place when there is no database yet.

    Exists for hosts with no persistent disk. Render's free tier has none, so
    every restart begins from a fresh container - without this the platform
    comes up with an empty schema and serves nothing until hours of ingestion
    have run, on every single restart.

    Only ever runs when the database is ABSENT. A host with a real disk seeds
    once on its first boot and is never touched again, so this cannot overwrite
    accumulated data - which is the one thing it must never do.
    """
    from core.db import DB_PATH

    if DB_PATH.exists() or not SEED_DB.exists():
        return
    try:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SEED_DB, DB_PATH)
        logger.info("seeded %s from %s (%.0f MB)",
                    DB_PATH.name, SEED_DB.name, SEED_DB.stat().st_size / 1048576)
    except OSError:
        # A failure here is survivable: init_db() creates an empty schema and
        # the scheduler fills it. Slow, not broken.
        logger.exception("could not restore the seed database - starting empty")


def main() -> int:
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle_stop)
        except (ValueError, OSError):
            pass  # not every platform allows both in every context

    logger.info("=== football-ai-platform starting ===")

    _restore_seed_if_empty()

    from core.db import init_db
    init_db()
    logger.info("schema ready")

    # Web and scheduler are started by the watchdog, in-process rather than
    # detached, so this stays a single supervised process tree. Killing this
    # process takes the whole platform with it, which is what a host expects.
    from scheduler import watchdog

    threading.Thread(target=_bootstrap, daemon=True, name="bootstrap").start()

    watchdog_thread = threading.Thread(target=watchdog.run, daemon=True, name="watchdog")
    watchdog_thread.start()
    logger.info("watchdog started - it now owns the supervisor and the web server")

    # Foreground forever. The host's restart policy is the only thing above us.
    while not _stopping.is_set():
        time.sleep(5)
        if not watchdog_thread.is_alive():
            logger.error("watchdog thread died - exiting so the host restarts us")
            return 1

    _stop_children()
    logger.info("stopped")
    return 0


def _stop_children() -> None:
    """Take the supervisor and web server down with us.

    They are subprocesses, so without this a container stop would leave them
    orphaned - and on a restart the new supervisor would find a scheduler it did
    not start, which is the double-firing hazard scheduler_app.py warns about.
    The supervisor stops its own scheduler on the way out.
    """
    import subprocess

    from scheduler.supervisor import LOCK_PATH, _pid_alive
    from scheduler.watchdog import WEB_LOCK_PATH

    for name, path in (("supervisor", LOCK_PATH), ("web", WEB_LOCK_PATH)):
        try:
            pid = int(path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
        if not _pid_alive(pid):
            continue
        logger.info("stopping %s (%s)", name, pid)
        try:
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
            else:
                os.kill(pid, signal.SIGTERM)
        except OSError:
            logger.warning("could not stop %s (%s)", name, pid, exc_info=True)


if __name__ == "__main__":
    raise SystemExit(main())
