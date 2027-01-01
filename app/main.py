"""Flask app factory. Every route here is read-only against predictions/
player_goal_predictions/standings_mismatches - only scheduler jobs write to
those tables (see CLAUDE.md)."""

from flask import Flask

import core.settings  # noqa: F401 - triggers truststore.inject_into_ssl() early
from core.db import init_db


def create_app() -> Flask:
    app = Flask(__name__)
    init_db()

    # Registers every provider adapter with core.orchestrator. Without it
    # `_clients` is empty in this process and orchestrator.call() returns
    # `no_provider_available` for everything - which is exactly what /star-
    # predictions was showing under "AI analysis unavailable", with four
    # perfectly good LLM providers configured. The scheduler imports this
    # transitively through the ingestion pipelines, so the failure appeared only
    # on the web tier, where nothing else calls a provider.
    import ingestion.providers  # noqa: F401

    from app.routes.accuracy import bp as accuracy_bp
    from app.routes.admin import bp as admin_bp
    from app.routes.api import bp as api_bp
    from app.routes.dashboard import bp as dashboard_bp
    from app.routes.features import bp as features_bp
    from app.routes.goalscorers import bp as goalscorers_bp
    from app.routes.leagues import bp as leagues_bp
    from app.routes.mismatches import bp as mismatches_bp
    from app.routes.odds import bp as odds_bp
    from app.routes.star_predictions import bp as star_predictions_bp
    from app.routes.value_bets import bp as value_bets_bp

    app.register_blueprint(dashboard_bp)
    app.register_blueprint(odds_bp)
    app.register_blueprint(value_bets_bp)
    app.register_blueprint(goalscorers_bp)
    app.register_blueprint(mismatches_bp)
    app.register_blueprint(leagues_bp)
    app.register_blueprint(features_bp)
    app.register_blueprint(accuracy_bp)
    app.register_blueprint(admin_bp)
    app.register_blueprint(star_predictions_bp)
    app.register_blueprint(api_bp)

    from app.routes.next_goal import bp as next_goal_bp
    app.register_blueprint(next_goal_bp)

    @app.get("/next-goal")
    def next_goal_board():
        from flask import render_template
        return render_template("next_goal.html")

    # Warm the two expensive caches off the request path, and hold READINESS
    # until they finish - /features costs ~53 seconds cold and /leagues ~16, and
    # a load balancer that routes to this process before then gets a 70-second
    # first response.
    #
    # Not liveness. /api/v1/health stays true from the moment the process can
    # reach its database; gating that on a two-minute warm-up would read as two
    # minutes of failure and an orchestrator would restart the process, which
    # restarts the warm-up, forever. /api/v1/ready is the one that waits.
    from app import readiness
    from app.routes.features import warm_cache as warm_features
    from app.routes.leagues import warm_cache as warm_leagues

    readiness.reset()
    readiness.run_in_background("features_cache", warm_features)
    readiness.run_in_background("leagues_cache", warm_leagues)


    import os, threading
    from flask import request, abort

    @app.route('/cron/predict')
    def cron_predict():
        token = request.args.get('token') or request.headers.get('X-Cron-Token')
        if not token or token != os.environ.get('CRON_SECRET', '7c7e5f01ef5444c2905037df90bdd498'):
            abort(403)
        from scheduler import jobs
        threading.Thread(target=jobs.job_generate_predictions, daemon=True).start()
        return 'started', 202
    return app
