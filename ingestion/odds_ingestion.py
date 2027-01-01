"""Odds ingestion - append-only (odds movement over time is itself a signal,
see core/db.py's `odds` table comment). Matches an odds-provider's own event
list back to our internal matches by team name + date, since most odds APIs
don't share our match IDs.
"""

import logging
from datetime import date, timedelta

from core.db import commit_with_retry, get_connection
from core.orchestrator import call_specific
from ingestion.common import _qualifiers, normalize
# The conservative name matcher built and tested for football-data.co.uk. Odds
# feeds use the same broadcast short forms, and its guards - every distinctive
# word accounted for, ties refused - are exactly what stops a fixture being
# given another game's prices.
from ingestion.football_data_import import _config as _fduk_config
from ingestion.football_data_import import _pair_match, _tokens

logger = logging.getLogger(__name__)

# Must cover scheduler.jobs.PREDICTION_LOOKAHEAD_DAYS. Was 3 against a 14-day
# prediction window, so most fixtures we predict could never be priced.
ODDS_HORIZON_DAYS = 14

# Odds-API.io rejects a date range wider than roughly ten days - measured, 10
# days returns 1,825 fixtures and 12 days errors. Requests are split into
# windows this wide so the full ODDS_HORIZON_DAYS is still covered.
ODDS_MAX_WINDOW_DAYS = 7

# Odds calls Odds-API.io may make in one run.
#
# The budget is 250/month per key across 4 keys - 1,000 - and this job runs
# once a day, so roughly 33 requests per run are sustainable. Two of those go on
# the fixture-list chunks, leaving 25 with headroom for a month that has already
# spent some of its allowance.
#
# Without this the run would make 191 calls and exhaust the entire monthly quota
# in a single day. The cap is what makes fixing the date-range bug safe: the
# fetch now works, so the spend has to be governed.
MAX_ODDSAPI_IO_ODDS_CALLS = 25


def _find_match(conn, home_name: str, away_name: str, near_date: str | None = None):
    """Our fixture id for a provider's event, or None.

    Exact normalized equality on BOTH names was the only test here, and it is
    the reason odds coverage sat at 13% of the prediction window while
    odds_api_io's 2,000-calls-a-day budget went 0% used. The quota was never the
    constraint - the provider returns its events happily, and we then discarded
    most of them because "Man Utd" is not the string "Manchester United".

    Exact matching measured 55% on football-data.co.uk's names, and odds feeds
    use the same broadcast short forms. So the fallback reuses the matcher built
    and tested for that source, with its guards intact: every distinctive word
    must be accounted for (so "Club Brugge" cannot take Cercle Brugge's prices),
    qualifiers must agree, and a tie is refused.

    Refusing is important here in a way it is not elsewhere. Attaching another
    game's prices to a fixture does not merely lose information - it produces
    confident, specific, wrong odds, and /value-bets would then recommend a bet
    computed from a different match.
    """
    home_n, away_n = normalize(home_name), normalize(away_name)
    rows = _open_fixtures(conn)
    if near_date:
        rows = [r for r in rows if _within_a_day(r["match_date"], near_date)]

    for row in rows:
        if normalize(row["home_name"]) == home_n and normalize(row["away_name"]) == away_n:
            return row["id"]

    return _fuzzy_find_match(rows, home_name, away_name)


# Open fixtures, fetched once per ingestion run rather than once per event.
#
# This query was inside _find_match, so a provider returning a few hundred
# events ran it a few hundred times - each one joining matches to teams twice
# and returning every scheduled fixture, only for the caller to scan the result
# in Python and throw it away. ingest_odds took 1,561 seconds, and a slow odds
# pass is not a cosmetic problem: it is the job that has to finish before the
# strongest feature the models have reaches an upcoming fixture.
#
# Deliberately a plain module-level cache with an explicit reset rather than a
# TTL. An ingestion run is short and its fixture list does not change underneath
# it; a TTL would add a second thing to reason about for no gain.
_FIXTURE_CACHE: list | None = None


# Odds rows already written in THIS run, as
# (match_id, bookmaker, market, selection, odds_value).
#
# Prevention that costs nothing. 943 byte-identical odds rows had accumulated -
# 1,812 from the football-data.co.uk import and 74 from odds_api_io - because
# _store_odds is a plain INSERT and a provider that lists the same price twice
# in one response gets it stored twice.
#
# Deliberately NOT a UNIQUE index. That would enforce it absolutely, but a
# six-column index over 1.37M rows is a large amount of disk and a slower insert
# on the biggest table in the database, to prevent 0.07% of its rows. A set held
# for the length of one run costs no disk, no query and no index maintenance,
# and catches the case these actually come from: the same price written twice
# inside a single pass.
#
# odds_value is part of the key on purpose. The same selection at a DIFFERENT
# price in one snapshot is not a duplicate - it is a different handicap line
# whose line is not stored (see agents/duplicate_guard.py), and dropping those
# would destroy real prices.
_WRITTEN_THIS_RUN: set = set()


def reset_fixture_cache() -> None:
    """Call at the start of an ingestion run, so a long-lived process does not
    match against a stale fixture list."""
    global _FIXTURE_CACHE
    _FIXTURE_CACHE = None
    _WRITTEN_THIS_RUN.clear()


def _open_fixtures(conn) -> list:
    global _FIXTURE_CACHE
    if _FIXTURE_CACHE is None:
        _FIXTURE_CACHE = conn.execute(
            "SELECT m.id, m.match_date, ht.name AS home_name, at.name AS away_name FROM matches m "
            "JOIN teams ht ON ht.id = m.home_team_id JOIN teams at ON at.id = m.away_team_id "
            "WHERE m.status IN ('SCHEDULED', 'LIVE')"
        ).fetchall()
    return _FIXTURE_CACHE


def _within_a_day(match_date: str | None, near_date: str) -> bool:
    """Same +/-1 day window the SQL used, applied in Python now the rows are
    already in hand. Kick-off times cross midnight in either direction depending
    on the provider's timezone, which is why it is a day either side and not an
    exact match."""
    if not match_date:
        return False
    from datetime import date, timedelta
    try:
        theirs = date.fromisoformat(near_date[:10])
        ours = date.fromisoformat(str(match_date)[:10])
    except ValueError:
        return False
    return abs((ours - theirs).days) <= 1


def _fuzzy_find_match(rows, home_name: str, away_name: str):
    """Best fixture whose BOTH sides account for the provider's names, if unique."""
    cfg = _fduk_config()
    noise = frozenset(cfg.get("noise_tokens") or [])
    aliases = cfg.get("token_aliases") or {}

    home_tokens = _tokens(home_name, noise, aliases)
    away_tokens = _tokens(away_name, noise, aliases)
    if not home_tokens or not away_tokens:
        return None
    home_quals, away_quals = _qualifiers(normalize(home_name)), _qualifiers(normalize(away_name))

    scored = []
    for row in rows:
        if _qualifiers(normalize(row["home_name"])) != home_quals:
            continue
        if _qualifiers(normalize(row["away_name"])) != away_quals:
            continue
        home_score, home_missing = _pair_match(home_tokens, _tokens(row["home_name"], noise, aliases))
        away_score, away_missing = _pair_match(away_tokens, _tokens(row["away_name"], noise, aliases))
        # BOTH sides must be fully accounted for. One good match and one loose
        # one is how a fixture between similarly-named clubs gets the wrong
        # prices attached.
        if home_missing or away_missing or not home_score or not away_score:
            continue
        scored.append((home_score + away_score, row["id"]))

    if not scored:
        return None
    scored.sort(reverse=True)
    if len(scored) > 1 and scored[0][0] == scored[1][0]:
        logger.info("odds: %r vs %r matches %d fixtures equally well - refusing to guess",
                    home_name, away_name, len(scored))
        return None
    return scored[0][1]


def _store_odds(conn, match_id: int, bookmaker: str, market: str, selection: str, odds_value: float, provider_name: str):
    """Write one price, unless this run has already written exactly it.

    See _WRITTEN_THIS_RUN for why the guard is in memory rather than a UNIQUE
    index. Returns nothing; callers count what they asked to store, and a
    suppressed duplicate was never new information.
    """
    key = (match_id, bookmaker, market, selection, odds_value)
    if key in _WRITTEN_THIS_RUN:
        return
    _WRITTEN_THIS_RUN.add(key)
    conn.execute(
        "INSERT INTO odds (match_id, bookmaker, market, selection, odds_value, source_provider) VALUES (?,?,?,?,?,?)",
        (match_id, bookmaker, market, selection, odds_value, provider_name),
    )


def _format_line(value: float) -> str:
    """2.5 -> '2.5', 3.0 -> '3', -1.25 -> '-1.25'. Keeps the label identical to
    how OddsPapi already spells the same line, so both providers land on one
    vocabulary in the odds table."""
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return text or "0"


def _store_outcome_row(conn, match_id: int, bookmaker: str, market_name: str, outcome_row: dict) -> int:
    """One Odds-API.io outcome row -> zero or more stored odds rows.

    Line-based markets arrive as {"hdp": 2.5, "over": 1.9, "under": 1.95} - the
    handicap is the LINE, not a price. Storing it verbatim (as this did) both
    invented a bogus "hdp" selection whose odds_value was really a goal line,
    and left the over/under prices with no indication of WHICH line they
    belonged to, since each line is a separate row. Folding the line into the
    selection ("Over 2.5") makes the row self-describing and matches the
    spelling OddsPapi already uses.
    """
    line = outcome_row.get("hdp")
    suffix = ""
    if line is not None:
        try:
            suffix = " " + _format_line(float(line))
        except (TypeError, ValueError):
            return 0  # unparseable line - the prices can't be attributed, so skip

    stored = 0
    for selection, price in outcome_row.items():
        if selection == "hdp":
            continue  # the line itself, already folded into `suffix`
        try:
            price_val = float(price)
        except (TypeError, ValueError):
            continue
        _store_odds(
            conn, match_id, bookmaker, market_name,
            f"{selection.capitalize()}{suffix}", price_val, "odds_api_io",
        )
        stored += 1
    return stored


def ingest_the_odds_api(league_names: list[str] | None = None) -> int:
    league_names = league_names or ["Premier League", "La Liga", "Serie A", "Bundesliga", "Ligue 1", "Champions League"]
    # Fresh fixture list AND a fresh written-this-run set; see _WRITTEN_THIS_RUN.
    # This was the one odds entrypoint that did not reset, which would have let
    # the dedupe set outlive its run in the long-lived scheduler process and
    # suppress a genuinely new price on a later day.
    reset_fixture_cache()
    conn = get_connection()
    count = 0
    try:
        for league_name in league_names:
            r = call_specific("the_odds_api", "odds", league_name=league_name)
            if not r.ok:
                continue
            for event in r.data or []:
                home, away = event.get("home_team"), event.get("away_team")
                if not home or not away:
                    continue
                match_id = _find_match(conn, home, away, event.get("commence_time", "")[:10] or None)
                if not match_id:
                    continue
                for book in event.get("bookmakers", []):
                    for market in book.get("markets", []):
                        for outcome in market.get("outcomes", []):
                            selection = outcome["name"]
                            if market["key"] == "totals" and "point" in outcome:
                                selection = f"{outcome['name']} {outcome['point']}"
                            _store_odds(conn, match_id, book["title"], market["key"], selection, outcome["price"], "the_odds_api")
                            count += 1
            commit_with_retry(conn)  # per-league, not once at the end - see ingest_oddsapi_io_odds for why
    finally:
        conn.close()
    return count


RELEVANT_ODDSAPI_IO_MARKET_TYPES = {"1x2", "bothteamsscore", "totals"}


# OddsPapi's `period` for a whole-match market. Anything else is a segment
# (p1 = first half, p2 = second half) and prices a different event entirely.
FULL_MATCH_PERIOD = "fulltime"


def _build_oddsapi_io_market_catalog() -> dict[int, dict]:
    """OddsPapi identifies markets/outcomes by numeric ID, not name - /v4/markets
    is the ~33k-row catalog that resolves them. Flattened by outcomeId, which is
    genuinely globally unique (verified: 68,689 ids, zero collisions, zero reuse
    across sports), fetched fresh per ingestion run.

    Carries `period`, which the previous version dropped. That omission silently
    pooled whole-match and half-match prices under one label for EVERY market
    type - `1x2` merged Full Time Result with First Half Result, `totals` merged
    Over Under Full Time with Over Under First Half, and `bothteamsscore` did
    the same. The visible symptom was a bimodal `totals / over 2.5`: roughly
    60% of books near 1.45 (the real full-match price) and 40% near 4.0 (the
    first-half price for the same line).
    """
    r = call_specific("oddsapi_io", "markets")
    if not r.ok or not r.data:
        return {}
    catalog: dict[int, dict] = {}
    for market in r.data:
        for outcome in market.get("outcomes", []):
            catalog[outcome["outcomeId"]] = {
                "market_type": market.get("marketType"),
                "handicap": market.get("handicap"),
                "period": market.get("period"),
                "outcome_name": outcome.get("outcomeName"),
            }
    return catalog


def _oddsapi_io_market_label(meta: dict) -> str:
    """Market name that keeps different periods apart.

    Whole-match markets keep the bare type ("totals"), so existing mappings in
    config/odds_market_map.yaml continue to resolve. Segment markets get a
    suffix ("totals_p1"), which keeps the data without letting it contaminate
    the full-match line it is not comparable to.
    """
    market_type = meta["market_type"]
    period = meta.get("period")
    if not period or period == FULL_MATCH_PERIOD:
        return market_type
    return f"{market_type}_{period}"


def _oddsapi_io_fixtures(days_ahead: int) -> list[dict]:
    """Every fixture Odds-API.io offers in the window, fetched in chunks.

    The provider REJECTS a date range wider than about ten days. Measured
    against the live API: 10 days returns 1,825 fixtures, 12 days returns an
    error. This function was asking for the full 14-day prediction window in one
    call, so every scheduled run errored and ingested nothing - which is why
    fixtures beyond three days out carried no odds at all. Not a taper, a hard
    zero, because the request never succeeded.

    The failure was invisible because the caller returned 0 on a failed request
    exactly as it does on an empty one, and an odds run that finds nothing is
    not obviously wrong.

    Seven-day chunks: comfortably inside the observed limit, and two requests
    cover the whole window.
    """
    today = date.today()
    fixtures: list[dict] = []
    start = 0
    while start < days_ahead:
        end = min(start + ODDS_MAX_WINDOW_DAYS, days_ahead)
        r = call_specific(
            "oddsapi_io", "fixtures",
            date_from=(today + timedelta(days=start)).isoformat(),
            date_to=(today + timedelta(days=end)).isoformat(),
        )
        if r.ok and r.data:
            fixtures.extend(r.data)
        else:
            # Named, not swallowed. A chunk that fails is a real gap in the
            # window and the next run should not look identical to a clean one.
            logger.warning("oddsapi_io: fixtures +%dd..+%dd failed (%s)", start, end, r.reason)
        start = end
    return fixtures


def ingest_oddsapi_io_odds(days_ahead: int = ODDS_HORIZON_DAYS) -> int:
    # Fresh fixture list for this run; see _open_fixtures.
    reset_fixture_cache()
    conn = get_connection()
    count = 0
    try:
        catalog = _build_oddsapi_io_market_catalog()
        if not catalog:
            return 0
        fixtures = _oddsapi_io_fixtures(days_ahead)
        if not fixtures:
            return 0
        # Fixtures that ALREADY have a price, from any source. Read once rather
        # than per fixture.
        #
        # This is the whole point of the cap below. 191 of the fixtures offered
        # match ours, but most of the near-term ones are already priced by
        # Bzzoiro (unmetered) and odds_api_io (2,000/day, measured at 9% used).
        # Spending a 250/month/key budget to re-price a fixture that already has
        # odds buys nothing; spending it on one with none is the only thing that
        # moves coverage.
        already_priced = {
            r["match_id"] for r in conn.execute(
                "SELECT DISTINCT match_id FROM odds WHERE match_id IN ("
                "  SELECT id FROM matches WHERE status='SCHEDULED' "
                "  AND datetime(match_date) >= datetime('now'))")
        }

        # Soonest first: a fixture kicking off tomorrow is the one someone is
        # about to bet on, and the one whose price is least likely to move again
        # before it does.
        fixtures.sort(key=lambda f: (f.get("startTime") or ""))

        # Chunks are contiguous and non-overlapping, but a fixture sitting on a
        # boundary date can be returned by both, and paying for its odds twice
        # is pure waste.
        seen: set = set()
        spent = 0
        for fx in fixtures:
            if spent >= MAX_ODDSAPI_IO_ODDS_CALLS:
                logger.info("oddsapi_io: stopping at %d odds calls for this run - monthly budget",
                            spent)
                break
            if fx.get("fixtureId") in seen:
                continue
            seen.add(fx.get("fixtureId"))
            home, away = fx.get("participant1Name"), fx.get("participant2Name")
            if not home or not away:
                continue
            match_id = _find_match(conn, home, away, (fx.get("startTime") or "")[:10] or None)
            if not match_id or match_id in already_priced:
                continue
            spent += 1
            odds_r = call_specific("oddsapi_io", "odds", fixture_id=fx["fixtureId"])
            if not odds_r.ok or not odds_r.data:
                continue
            for bookmaker, book_data in (odds_r.data.get("bookmakerOdds") or {}).items():
                for market_data in (book_data.get("markets") or {}).values():
                    for outcome_id_str, outcome_data in (market_data.get("outcomes") or {}).items():
                        meta = catalog.get(int(outcome_id_str))
                        if not meta or meta["market_type"] not in RELEVANT_ODDSAPI_IO_MARKET_TYPES:
                            continue
                        for player_entry in (outcome_data.get("players") or {}).values():
                            price = player_entry.get("price")
                            if price is None:
                                continue
                            selection = meta["outcome_name"]
                            if meta["market_type"] == "totals" and meta["handicap"]:
                                selection = f"{selection} {meta['handicap']}"
                            _store_odds(
                                conn, match_id, bookmaker, _oddsapi_io_market_label(meta),
                                selection, float(price), "oddsapi_io",
                            )
                            count += 1
            # Per-fixture commit, not one at the very end: call_specific() logs to
            # api_usage_log on its own connection, and this loop makes a network
            # call per fixture - holding a write transaction open across it
            # contends with that logging connection (see corners_ingestion.py's
            # near-identical "database is locked" bug for the full explanation).
            commit_with_retry(conn)
    finally:
        conn.close()
    return count


def ingest_odds_api_io_odds() -> int:
    """Odds-API.io. Only handles the market row shapes confirmed live
    (moneyline: home/draw/away keys, BTTS: yes/no keys) - rows with a 'label'
    key (Correct Score and similar) are skipped rather than guessed at,
    since their shape wasn't confirmed against a real response."""
    # Fresh fixture list for this run; see _open_fixtures.
    reset_fixture_cache()
    conn = get_connection()
    count = 0
    try:
        r = call_specific("odds_api_io", "events", sport="football")
        if not r.ok or not r.data:
            return 0
        pending = [e for e in r.data if e.get("status") == "pending"]
        for ev in pending:
            home, away = ev.get("home"), ev.get("away")
            if not home or not away:
                continue
            match_id = _find_match(conn, home, away, (ev.get("date") or "")[:10] or None)
            if not match_id:
                continue
            odds_r = call_specific("odds_api_io", "odds", event_id=ev["id"])
            if not odds_r.ok or not odds_r.data:
                continue
            for bookmaker, markets in (odds_r.data.get("bookmakers") or {}).items():
                for market in markets:
                    market_name = market.get("name")
                    for outcome_row in market.get("odds", []):
                        if "label" in outcome_row:
                            continue
                        count += _store_outcome_row(conn, match_id, bookmaker, market_name, outcome_row)
            commit_with_retry(conn)  # per-event, not once at the end - see the comment in ingest_oddsapi_io_odds
    finally:
        conn.close()
    return count


# Bzzoiro's own market vocabulary -> the labels the rest of this platform uses,
# so its rows sit alongside the other providers' in config/odds_market_map.yaml
# instead of forming a third dialect.
_BZZOIRO_OUTCOME_LABELS = {"HOME": "1", "DRAW": "X", "AWAY": "2", "YES": "Yes", "NO": "No"}
_BZZOIRO_MARKETS = ("1x2", "totals", "bothteamsscore")


def ingest_bzzoiro_odds(limit: int = 200) -> int:
    """Best available price per outcome, from Bzzoiro's /odds/best/ endpoint.

    Kept as an ADDITIONAL odds source, never the only one. It is attractive -
    no rate limit, 265,722 rows, and it resolves fixtures by event_id rather
    than by name - but the provider is reportedly weighing whether to keep odds
    at all, so nothing may depend on it. Each provider is ingested
    independently, so if this one disappears the others carry on untouched and
    coverage degrades rather than breaks.

    Previously returned zero on every run: it looked for an "outcomes" list and
    a "bookmaker" field, neither of which exists. The real shape, confirmed
    live, is {event_id, home_team, away_team, market, best_odds: [{outcome,
    outcome_name, decimal_odds, bookmaker_slug}]} - the same class of
    guessed-field bug this provider's fixtures parser had.
    """
    # Fresh fixture list for this run; see _open_fixtures.
    reset_fixture_cache()
    conn = get_connection()
    count = 0
    try:
        for market in _BZZOIRO_MARKETS:
            r = call_specific("bzzoiro", "odds", market=market, limit=limit)
            if not r.ok or not r.data:
                continue
            rows = r.data if isinstance(r.data, list) else r.data.get("results", [])
            for row in rows:
                # Match on the provider's own event id where we already hold a
                # mapping - exact, and immune to the name-spelling differences
                # that the fuzzy fallback has to cope with.
                match_id = None
                event_id = row.get("event_id")
                if event_id is not None:
                    mapped = conn.execute(
                        "SELECT match_id FROM match_provider_map "
                        "WHERE provider_name='bzzoiro' AND provider_match_id=?",
                        (str(event_id),),
                    ).fetchone()
                    if mapped:
                        match_id = mapped["match_id"]
                if match_id is None:
                    home, away = row.get("home_team"), row.get("away_team")
                    if not home or not away:
                        continue
                    match_id = _find_match(conn, home, away, (row.get("event_date") or "")[:10] or None)
                if not match_id:
                    continue

                for entry in row.get("best_odds") or []:
                    price = entry.get("decimal_odds")
                    if not price:
                        continue
                    selection = _BZZOIRO_OUTCOME_LABELS.get(entry.get("outcome"), entry.get("outcome") or "")
                    line = entry.get("line")
                    if line is not None:
                        selection = f"{selection} {line}"
                    _store_odds(
                        conn, match_id,
                        entry.get("bookmaker_name") or entry.get("bookmaker_slug") or "bzzoiro",
                        row.get("market") or market, selection, float(price), "bzzoiro",
                    )
                    count += 1
                commit_with_retry(conn)  # per event, never across the next network call
    finally:
        conn.close()
    return count


if __name__ == "__main__":
    import ingestion.providers  # noqa: F401
    print("the_odds_api:", ingest_the_odds_api())
    print("bzzoiro:", ingest_bzzoiro_odds())
    print("oddsapi_io:", ingest_oddsapi_io_odds())
    print("odds_api_io:", ingest_odds_api_io_odds())
