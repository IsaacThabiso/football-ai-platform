"""Production entrypoint for the website.

    python -m app.serve

run.py starts Flask's development server, which is fine for poking at a page by
hand and wrong for leaving running. Three specific problems, all of which this
platform hit:

  SINGLE-THREADED. One slow request blocks every other page. /features takes
  ~43 seconds on a cold cache, so a single visitor could make the whole site
  look dead - and the odds and value-bets pages are not fast either.

  RELOADER. app.run(use_reloader=True) forks a second process that watches the
  filesystem. Two processes for one server makes "is the site up" ambiguous in
  exactly the way that has already cost this project a day of debugging.

  DEBUG CONSOLE. debug=True serves an interactive Python prompt on any unhandled
  exception. That is a remote code execution hole the moment the port is
  reachable by anything but this machine.

waitress rather than gunicorn because gunicorn does not run on Windows, and
rather than uvicorn because Flask is WSGI, not ASGI. It is pure Python with no
build step.
"""

import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import truststore

truststore.inject_into_ssl()

from waitress import serve  # noqa: E402

from app.main import create_app  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

HOST = os.environ.get("WEB_HOST", "127.0.0.1")
# PORT first: Heroku, Railway, Render and Fly all inject it and route to
# whatever they chose, so honouring WEB_PORT over it would make the app
# unreachable on exactly the hosts that set it. WEB_PORT stays for local runs
# and for hosts that inject nothing.
PORT = int(os.environ.get("PORT") or os.environ.get("WEB_PORT") or "8000")

# Enough to keep a slow page from blocking the rest, small enough that they
# cannot all pile onto SQLite at once - reads are concurrent under WAL, but the
# scheduler is writing to the same file throughout.
THREADS = 8

# Published so the watchdog knows which process owns the port, the same way the
# scheduler publishes scheduler.lock.
LOCK_PATH = Path(__file__).resolve().parent.parent / "web.lock"


def main() -> None:
    LOCK_PATH.write_text(str(os.getpid()), encoding="utf-8")
    app = create_app()
    logger.info("serving on http://%s:%s with %d threads (pid %s)", HOST, PORT, THREADS, os.getpid())
    try:
        serve(app, host=HOST, port=PORT, threads=THREADS, ident="football-ai")
    finally:
        if LOCK_PATH.exists() and LOCK_PATH.read_text(encoding="utf-8").strip() == str(os.getpid()):
            LOCK_PATH.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
