"""Raw bookmaker odds per upcoming fixture, across every market a book quotes.

Distinct from /value-bets, which only surfaces the handful of lines where the
model disagrees with the market by 10pp or more. This is the underlying data:
every fixture, every market, every book.

The odds table is an append-only time series (412k+ rows and growing), so both
queries here stay scoped to one page of match ids. An unscoped scan is exactly
what made /value-bets hang for minutes before it was batched.
"""

from flask import Blueprint, render_template, request

from core.db import get_connection

bp = Blueprint("odds", __name__)

MATCHES_PER_PAGE = 20
LOOKAHEAD_DAYS = 14
# Markets expanded on load; everything else renders collapsed. A busy fixture
# quotes 14+ markets across 100+ books, so expanding all of them produced a
# page with 763 sections that nobody could scan.
DEFAULT_OPEN_MARKETS = {"1x2", "ml", "totals", "goals over/under", "bothteamsscore", "both teams to score"}
# One page can carry ~37,000 distinct live prices. These caps keep the response
# to something a browser can actually render while still showing the best
# available price for every selection - the counts alongside stay truthful
# about what was trimmed.
MAX_BOOKMAKERS_SHOWN = 8
MAX_SELECTIONS_SHOWN = 14


@bp.route("/odds")
def odds():
    league_filter = request.args.get("league")
    market_filter = request.args.get("market")

    conn = get_connection()
    try:
        # Only fixtures that actually have odds - listing hundreds of matches
        # with an empty table under each is noise, not information.
        # EXISTS rather than JOIN+GROUP BY: we only need "has any odds", and
        # counting joined rows would count every historical snapshot (one match
        # showed 27,183 "prices" for 3,878 real lines). The real per-fixture
        # counts are derived below from the deduplicated rows actually shown.
        query = (
            "SELECT m.id, m.match_date, ht.name AS home_name, at.name AS away_name, "
            "       l.display_name AS league_name "
            "FROM matches m "
            "JOIN teams ht ON ht.id=m.home_team_id JOIN teams at ON at.id=m.away_team_id "
            "LEFT JOIN leagues l ON l.id=m.league_id "
            "WHERE m.status='SCHEDULED' AND date(m.match_date) BETWEEN date('now') AND date('now', ?) "
            "AND EXISTS (SELECT 1 FROM odds o WHERE o.match_id = m.id) "
        )
        params: list = [f"+{LOOKAHEAD_DAYS} days"]
        if league_filter:
            query += "AND m.league_id=? "
            params.append(league_filter)
        query += "ORDER BY m.match_date ASC LIMIT ?"
        params.append(MATCHES_PER_PAGE)
        matches = conn.execute(query, params).fetchall()

        match_ids = [m["id"] for m in matches]
        # match_id -> market -> selection -> [(bookmaker, price)]
        by_match: dict[int, dict[str, dict[str, list]]] = {}
        markets_seen: set[str] = set()

        if match_ids:
            placeholders = ",".join("?" * len(match_ids))
            market_clause = ""
            extra: list = []
            if market_filter:
                market_clause = "AND market = ? "
                extra.append(market_filter)
            # Latest price per (match, bookmaker, market, selection) - a book
            # requoting a line must not appear twice.
            #
            # GROUP BY + MAX(fetched_at) rather than a ROW_NUMBER() window:
            # SQLite's bare-column rule returns the other columns from the row
            # that supplied the MAX, and it can satisfy this straight from
            # idx_odds_latest_price. Measured on the live table over one page
            # of 20 fixtures: 0.74s vs 4.34s for the window version, returning
            # byte-identical rows.
            for row in conn.execute(
                f"SELECT match_id, bookmaker, market, selection, odds_value, MAX(fetched_at) AS fetched_at"
                f"  FROM odds WHERE match_id IN ({placeholders}) {market_clause}"
                f" GROUP BY match_id, bookmaker, market, selection"
                f" ORDER BY market, selection, odds_value DESC",
                match_ids + extra,
            ):
                markets_seen.add(row["market"])
                (
                    by_match
                    .setdefault(row["match_id"], {})
                    .setdefault(row["market"], {})
                    .setdefault(row["selection"], [])
                    .append({"bookmaker": row["bookmaker"], "price": row["odds_value"]})
                )

        rows = []
        for match in matches:
            markets = by_match.get(match["id"], {})
            # Sorted so the same market order appears under every fixture,
            # with the headline markets first and open by default.
            ordered = sorted(
                markets.items(),
                key=lambda kv: (kv[0].lower() not in DEFAULT_OPEN_MARKETS, kv[0].lower()),
            )
            market_views = []
            for name, selections in ordered:
                # Rows arrive already sorted by odds_value DESC, so the first
                # quote per selection is the best available price.
                shown = list(selections.items())[:MAX_SELECTIONS_SHOWN]
                market_views.append({
                    "name": name,
                    "selections": [
                        {
                            "name": sel,
                            "best": quotes[0],
                            "quotes": quotes[:MAX_BOOKMAKERS_SHOWN],
                            "n_more": max(0, len(quotes) - MAX_BOOKMAKERS_SHOWN),
                        }
                        for sel, quotes in shown
                    ],
                    "n_selections_hidden": max(0, len(selections) - MAX_SELECTIONS_SHOWN),
                    "open": name.lower() in DEFAULT_OPEN_MARKETS,
                    "n_prices": sum(len(q) for q in selections.values()),
                })

            rows.append({
                "match": match,
                "markets": market_views,
                "n_markets": len(markets),
                "n_prices": sum(len(q) for sel in markets.values() for q in sel.values()),
            })

        leagues = conn.execute(
            "SELECT DISTINCT l.id, l.display_name FROM leagues l JOIN matches m ON m.league_id=l.id "
            "JOIN odds o ON o.match_id=m.id WHERE m.status='SCHEDULED' ORDER BY l.display_name"
        ).fetchall()
    finally:
        conn.close()

    return render_template(
        "odds.html", rows=rows, leagues=leagues, active_league=league_filter,
        all_markets=sorted(markets_seen), active_market=market_filter,
    )
