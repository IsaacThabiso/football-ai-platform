"""The full league registry - transparency page making 'which leagues actually
have data' visible instead of assumed."""

from flask import Blueprint, render_template, request

from core.db import get_connection

bp = Blueprint("leagues", __name__)


@bp.route("/leagues")
def leagues():
    tier_filter = request.args.get("tier", "")
    q = request.args.get("q", "").strip()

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
        query = (
            "SELECT l.id, l.display_name, l.country, l.tier, l.gender, l.age_group, l.category, l.is_active, "
            "(SELECT COUNT(*) FROM matches m WHERE m.league_id = l.id) AS match_count, "
            "(SELECT MAX(m.match_date) FROM matches m WHERE m.league_id = l.id) AS last_match, "
            "(SELECT COUNT(*) FROM matches m WHERE m.league_id = l.id AND m.status='SCHEDULED' "
            "   AND date(m.match_date) >= date('now')) AS upcoming, "
            # What KIND of data, so a league with results but no corners is not
            # presented as equally covered.
            "(SELECT COUNT(*) FROM matches m JOIN corners c ON c.match_id=m.id AND c.is_validated=1 "
            "   WHERE m.league_id = l.id) AS corner_matches, "
            "(SELECT COUNT(*) FROM matches m JOIN match_stats s ON s.match_id=m.id "
            "   WHERE m.league_id = l.id) AS stat_matches, "
            "(SELECT COUNT(DISTINCT o.match_id) FROM matches m JOIN odds o ON o.match_id=m.id "
            "   WHERE m.league_id = l.id) AS odds_matches "
            "FROM leagues l WHERE 1=1 "
        )
        params: list = []
        if tier_filter:
            query += "AND l.tier=? "
            params.append(tier_filter)
        if q:
            query += "AND (l.display_name LIKE ? OR l.country LIKE ?) "
            params += [f"%{q}%", f"%{q}%"]
        query += "ORDER BY l.tier ASC, l.country ASC, l.name ASC LIMIT 500"
        rows = [_with_coverage(r) for r in conn.execute(query, params).fetchall()]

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


def _with_coverage(row) -> dict:
    """Turn the raw counts into an honest verdict plus what backs it."""
    data = dict(row)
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
