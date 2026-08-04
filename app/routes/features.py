"""What the models actually look at, and where each input comes from.

Read-only, like every route here. Deliberately shows coverage alongside the
feature list rather than the feature list alone: "the model uses shots" and "we
hold shots for 117,234 of 214,706 finished matches" are different claims, and
only the second one tells you how much to trust a shots-driven prediction.
"""

import logging
import threading

from flask import Blueprint, render_template

from core.db import get_connection
from features.provenance import build_report

logger = logging.getLogger(__name__)

bp = Blueprint("features", __name__)


def warm_cache() -> None:
    """Fill the provenance cache in the background at startup.

    The sweep takes ~53 seconds against the live database, and without this the
    first person to open the page pays all of it. Doing it on a daemon thread
    means the cost lands while Flask is booting and nobody is waiting, and a
    failure here is logged rather than raised - a cold cache only makes the page
    slow, so it must never stop the app from starting.
    """
    def run():
        conn = get_connection()
        try:
            report = build_report(conn, use_cache=True)
            logger.info("provenance cache warmed in %ss", report["took_seconds"])
        except Exception:
            logger.exception("could not warm the provenance cache - /features will be slow once")
        finally:
            conn.close()

    threading.Thread(target=run, daemon=True, name="provenance-warm").start()


@bp.route("/features")
def features():
    conn = get_connection()
    try:
        # Cached: the full sweep is ~43 seconds of unavoidable aggregates over
        # 1.28M odds rows and every match. See CACHE_TTL_SECONDS.
        report = build_report(conn, use_cache=True)

        # The live-serving gap, which the historical coverage above hides
        # completely. Odds are the strongest input the models have, and almost
        # no UPCOMING fixture carries a price - so the models train on a
        # population where odds are usually present and predict on one where
        # they are usually absent.
        upcoming = conn.execute(
            "SELECT COUNT(*) FROM matches WHERE status='SCHEDULED' "
            "AND date(match_date) BETWEEN date('now') AND date('now','+14 days')"
        ).fetchone()[0]
        upcoming_with_odds = conn.execute(
            "SELECT COUNT(DISTINCT m.id) FROM matches m JOIN odds o ON o.match_id = m.id "
            "WHERE m.status='SCHEDULED' "
            "AND date(m.match_date) BETWEEN date('now') AND date('now','+14 days')"
        ).fetchone()[0]

        active_models = conn.execute(
            "SELECT market, n_train, roc_auc, trained_at FROM model_registry "
            "WHERE is_active=1 ORDER BY roc_auc DESC"
        ).fetchall()
    finally:
        conn.close()

    return render_template(
        "features.html",
        report=report,
        upcoming=upcoming,
        upcoming_with_odds=upcoming_with_odds,
        upcoming_odds_pct=(upcoming_with_odds / upcoming) if upcoming else 0.0,
        active_models=active_models,
    )
