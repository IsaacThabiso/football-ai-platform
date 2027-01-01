"""Recovering which handicap line each price belonged to.

The risk here is not failing to repair a row - it is repairing it WRONG. A price
attached to the wrong line is a confident, specific, usable number that is
false, and /value-bets would turn it into a recommended bet. Leaving a row
unusable costs one row; mislabelling it invents information.

So most of these assert that the walk stays aligned, and that anything it cannot
attribute is left alone.
"""

from scripts.repair_handicap_lines import repair
from tests.conftest import make_league, make_match, make_team

SNAPSHOT = "2026-07-29 15:24:39"


def _fixture(db_conn):
    league = make_league(db_conn)
    home, away = make_team(db_conn, "A", league), make_team(db_conn, "B", league)
    return make_match(db_conn, league, home, away, "2026-07-30T15:00:00")


def _row(db_conn, match_id, selection, value, market="Corners Totals",
         bookmaker="BetWinner", fetched_at=SNAPSHOT):
    db_conn.execute(
        "INSERT INTO odds (match_id, bookmaker, market, selection, odds_value, "
        "source_provider, fetched_at) VALUES (?,?,?,?,?,'odds_api_io',?)",
        (match_id, bookmaker, market, selection, value, fetched_at))


def _selections(db_conn):
    return [(r["selection"], r["odds_value"]) for r in db_conn.execute(
        "SELECT selection, odds_value FROM odds ORDER BY id")]


def test_prices_take_the_line_that_precedes_them(db_conn):
    """The real shape, straight from the database."""
    match = _fixture(db_conn)
    _row(db_conn, match, "hdp", 5.5)
    _row(db_conn, match, "over", 1.024)
    _row(db_conn, match, "under", 6.72)
    _row(db_conn, match, "hdp", 5.75)
    _row(db_conn, match, "over", 1.032)
    _row(db_conn, match, "under", 6.43)
    db_conn.commit()

    stats = repair(dry_run=False, conn=db_conn)

    assert stats["repaired"] == 4
    assert stats["line_rows_removed"] == 2
    assert _selections(db_conn) == [
        ("Over 5.5", 1.024), ("Under 5.5", 6.72),
        ("Over 5.75", 1.032), ("Under 5.75", 6.43),
    ]


def test_the_line_rows_themselves_are_removed(db_conn):
    """`hdp` was never a bet - its odds_value is a corner count, and leaving it
    would keep a goal line masquerading as a price."""
    match = _fixture(db_conn)
    _row(db_conn, match, "hdp", 5.5)
    _row(db_conn, match, "over", 1.024)
    db_conn.commit()

    repair(dry_run=False, conn=db_conn)

    assert not [s for s, _ in _selections(db_conn) if s.lower() == "hdp"]


def test_prices_before_the_first_line_are_left_alone(db_conn):
    """Unattributable. A guess here would put a real price on the wrong line."""
    match = _fixture(db_conn)
    _row(db_conn, match, "over", 1.90)      # no line yet
    _row(db_conn, match, "hdp", 5.5)
    _row(db_conn, match, "under", 6.72)
    db_conn.commit()

    stats = repair(dry_run=False, conn=db_conn)

    assert stats["skipped_no_line"] == 1
    assert ("over", 1.90) in _selections(db_conn), "an unattributable price was rewritten"


def test_non_line_selections_are_untouched(db_conn):
    """A group can carry bets that have no line at all."""
    match = _fixture(db_conn)
    _row(db_conn, match, "hdp", 5.5)
    _row(db_conn, match, "over", 1.024)
    _row(db_conn, match, "1", 2.40, market="1x2")
    db_conn.commit()

    repair(dry_run=False, conn=db_conn)

    assert ("1", 2.40) in _selections(db_conn)


def test_groups_do_not_leak_lines_into_each_other(db_conn):
    """Two snapshots of the same market must not share a carried line."""
    match = _fixture(db_conn)
    _row(db_conn, match, "hdp", 5.5, fetched_at="2026-07-29 10:00:00")
    _row(db_conn, match, "over", 1.10, fetched_at="2026-07-29 10:00:00")
    _row(db_conn, match, "hdp", 9.5, fetched_at="2026-07-29 18:00:00")
    _row(db_conn, match, "over", 1.90, fetched_at="2026-07-29 18:00:00")
    db_conn.commit()

    repair(dry_run=False, conn=db_conn)

    assert _selections(db_conn) == [("Over 5.5", 1.10), ("Over 9.5", 1.90)]


def test_whole_numbers_keep_the_spelling_the_ingester_uses(db_conn):
    """Repaired rows must be indistinguishable from newly written ones, or the
    same line exists under two spellings and nothing groups correctly."""
    match = _fixture(db_conn)
    _row(db_conn, match, "hdp", 3.0)
    _row(db_conn, match, "over", 1.50)
    db_conn.commit()

    repair(dry_run=False, conn=db_conn)

    assert _selections(db_conn) == [("Over 3", 1.50)]


def test_a_dry_run_writes_nothing(db_conn):
    match = _fixture(db_conn)
    _row(db_conn, match, "hdp", 5.5)
    _row(db_conn, match, "over", 1.024)
    db_conn.commit()

    stats = repair(dry_run=True, conn=db_conn)

    assert stats["repaired"] == 1
    assert _selections(db_conn) == [("hdp", 5.5), ("over", 1.024)]


def test_spread_prices_also_take_the_line(db_conn):
    """A Spread is {"hdp": -1.5, "home": 1.9, "away": 1.9} and its line matters
    exactly as much as a total's.

    The first version of this script handled only over/under, so it deleted the
    `hdp` rows in Spread groups while leaving their prices unattributed -
    destroying the line rather than recovering it. That is worse than not
    running at all.
    """
    match = _fixture(db_conn)
    _row(db_conn, match, "hdp", -1.5, market="Spread")
    _row(db_conn, match, "home", 1.90, market="Spread")
    _row(db_conn, match, "away", 1.95, market="Spread")
    db_conn.commit()

    stats = repair(dry_run=False, conn=db_conn)

    assert stats["repaired"] == 2
    assert _selections(db_conn) == [("Home -1.5", 1.90), ("Away -1.5", 1.95)]


def test_a_1x2_group_is_never_touched(db_conn):
    """home/away are 1X2 selections too - but a 1X2 market has no `hdp` row, so
    the walk never reaches it."""
    match = _fixture(db_conn)
    _row(db_conn, match, "1", 2.40, market="1x2")
    _row(db_conn, match, "X", 3.30, market="1x2")
    _row(db_conn, match, "2", 2.90, market="1x2")
    db_conn.commit()

    stats = repair(dry_run=False, conn=db_conn)

    assert stats["repaired"] == 0
    assert _selections(db_conn) == [("1", 2.40), ("X", 3.30), ("2", 2.90)]
