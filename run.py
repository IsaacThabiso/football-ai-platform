"""Development server. To actually serve the site, use app/serve.py.

    python run.py                  # dev: auto-reload, one request at a time
    python -m app.serve            # production: waitress, 8 threads
    python start_platform.py       # everything, supervised

Kept because auto-reload is genuinely useful while editing a template. It is not
what should be left running: the dev server handles one request at a time, so
the /features page alone can hold the whole site for ~43 seconds on a cold
cache, and debug mode serves an interactive Python console on any unhandled
exception.
"""

import truststore

truststore.inject_into_ssl()

from app.main import create_app  # noqa: E402

app = create_app()

if __name__ == "__main__":
    print("development server - use `python -m app.serve` to serve this properly")
    app.run(host="127.0.0.1", port=8000, debug=True, use_reloader=True)
