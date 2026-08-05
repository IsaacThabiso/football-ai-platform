"""The full league registry - transparency page making 'which leagues actually
have data' visible instead of assumed."""

import time

from flask import Blueprint, render_template, request

from core.db import get_connection

bp = Blueprint("leagues", __name__)

# Per-league coverage totals, cached.
#
# These aggregate every match, corner, match_stat and odds row - and `odds`
# alone is 1.3M rows - so computing them per request cost 11-12 seconds. They
# also change on the scale of hours, not requests: a league does not gain
# corners between two page loads.
#
# Correlated subqueries per row were tried first and were no better; the work is
# the aggregation itself, not its shape. Caching is the honest fix, and it
# matches what /features already does for the same reason. The page prints when
# it was measured so nobody mistakes it for live.
_COVERAGE_TTL_SECONDS = 600
_coverage_cache: dict = {"at": 0.0, "rows": None}


@bp.route("/leagues")
def leagues():
    tier_filter = request.args.get("tier", "")
    q = request.args.get("q", "").strip()

    coverage = _coverage_by_league()

    conn = get_connection()
    try:
        # Coverage is DERIVED from what is actually held, not read from
        # league_refresh_state.coverage_status. That column only ever recorded
        # whether a STANDINGS fetch succeeded, and everywhere else it is written
        # with INSERT OR IGNORE, so once a row existed it was never updated: 559
        # of 571 leagues read "no data found", including England League One with
        # 13,096 matches and Spain La Liga with 11,821. A derived value cannot
        # drift, because there is nothing to keep in sync.
        #
        # Three levels rather than two, because "we have history" and "we are
        # still receiving fixtures" are different questions and the page was
        # answering neither:
        #   live       a fixture in the last 30 days or scheduled ahead
        #   historical matches on file, but nothing recent
        #   none       genuinely empty
        #
        # The counts themselves come from _coverage_by_league(), cached - this
        # query is only the registry rows.
        query = (
            "SELECT l.id, l.display_name, l.country, l.tier, l.gender, l.age_group, "
            "l.category, l.is_active FROM leagues l WHERE 1=1 "
        )
        params: list = []
        if tier_filter:
            query += "AND l.tier=? "
            params.append(tier_filter)
        if q:
            query += "AND (l.display_name LIKE ? OR l.country LIKE ?) "
            params += [f"%{q}%", f"%{q}%"]
        query += "ORDER BY l.tier ASC, l.country ASC, l.name ASC LIMIT 500"
        rows = [_with_coverage(r, coverage.get(r["id"], {}))
                for r in conn.execute(query, params).fetchall()]

        counts = conn.execute("SELECT tier, COUNT(*) AS c FROM leagues GROUP BY tier ORDER BY tier").fetchall()
    finally:
        conn.close()

    summary = {
        "live": sum(1 for r in rows if r["coverage_status"] == "live"),
        "historical": sum(1 for r in rows if r["coverage_status"] == "historical"),
        "none": sum(1 for r in rows if r["coverage_status"] == "none"),
    }
    return render_template("leagues.html", rows=rows, counts=counts, active_tier=tier_filter,
                           q=q, summary=summary)


# A league with no fixture in this long is not being fed, whatever history it
# holds. Generous enough to survive an off-season break in a single competition.
_LIVE_WINDOW_DAYS = 45


def _with_coverage(row, totals: dict) -> dict:
    """Turn the cached counts into an honest verdict plus what backs it."""
    data = dict(row)
    data.update({"match_count": 0, "last_match": None, "upcoming": 0,
                 "corner_matches": 0, "stat_matches": 0, "odds_matches": 0})
    data.update(totals)
    n = data["match_count"] or 0

    if n == 0:
        data["coverage_status"] = "none"
    elif data["upcoming"] or _recent(data["last_match"]):
        data["coverage_status"] = "live"
    else:
        data["coverage_status"] = "historical"

    # Named separately so the page can say WHAT is held rather than implying
    # that any match count means full coverage. A league with results but no
    # corners cannot support the corners markets, and that should be visible.
    depth = []
    if data["stat_matches"]:
        depth.append(f"cards/shots {data['stat_matches']:,}")
    if data["corner_matches"]:
        depth.append(f"corners {data['corner_matches']:,}")
    if data["odds_matches"]:
        depth.append(f"odds {data['odds_matches']:,}")
    data["depth"] = " · ".join(depth) or ("results only" if n else "")
    return data


def _recent(last_match: str | None) -> bool:
    if not last_match:
        return False
    from datetime import datetime, timedelta
    try:
        when = datetime.fromisoformat(str(last_match)[:19].replace("Z", ""))
    except ValueError:
        return False
    return when >= datetime.now() - timedelta(days=_LIVE_WINDOW_DAYS)


def warm_cache() -> None:
    """Fill the coverage cache in the background at startup.

    The sweep takes ~16 seconds against the live database. Without this the
    first visitor pays all of it, and on a deploy host that is long enough for a
    load balancer to give up on the request.
    """
    import logging
    import threading

    def run():
        try:
            _coverage_by_league()
            logging.getLogger(__name__).info("league coverage cache warmed")
        except Exception:
            logging.getLogger(__name__).exception(
                "could not warm the league coverage cache - /leagues will be slow once")

    threading.Thread(target=run, daemon=True, name="leagues-warm").start()


def _coverage_by_league() -> dict[int, dict]:
    """League id -> coverage totals, recomputed at most every 10 minutes."""
    fresh = time.time() - _coverage_cache["at"] < _COVERAGE_TTL_SECONDS
    if _coverage_cache["rows"] is not None and fresh:
        return _coverage_cache["rows"]

    conn = get_connection()
    try:
        totals: dict[int, dict] = {}
        for r in conn.execute(
            "SELECT league_id, COUNT(*) AS match_count, MAX(match_date) AS last_match, "
            "  SUM(CASE WHEN status='SCHEDULED' AND date(match_date) >= date('now') "
            "           THEN 1 ELSE 0 END) AS upcoming "
            "FROM matches GROUP BY league_id"
        ):
            totals[r["league_id"]] = {
                "match_count": r["match_count"], "last_match": r["last_match"],
                "upcoming": r["upcoming"] or 0,
                "corner_matches": 0, "stat_matches": 0, "odds_matches": 0}

        for sql, field in (
            ("SELECT m.league_id AS lid, COUNT(*) n FROM matches m "
             "JOIN corners c ON c.match_id=m.id AND c.is_validated=1 GROUP BY m.league_id",
             "corner_matches"),
            ("SELECT m.league_id AS lid, COUNT(*) n FROM matches m "
             "JOIN match_stats s ON s.match_id=m.id GROUP BY m.league_id", "stat_matches"),
            ("SELECT m.league_id AS lid, COUNT(DISTINCT o.match_id) n FROM matches m "
             "JOIN odds o ON o.match_id=m.id GROUP BY m.league_id", "odds_matches"),
        ):
            for r in conn.execute(sql):
                if r["lid"] in totals:
                    totals[r["lid"]][field] = r["n"]
    finally:
        conn.close()

    _coverage_cache.update({"at": time.time(), "rows": totals})
    return totals
