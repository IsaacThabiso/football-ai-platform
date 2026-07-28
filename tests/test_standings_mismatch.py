from datetime import date

from models.standings_mismatch import scan_league
from tests.conftest import make_league, make_match, make_team


def _make_standings(conn, league_id, season, team_ranks, snapshot_date=None):
    snapshot_date = snapshot_date or date.today().isoformat()
    for team_id, rank in team_ranks.items():
        conn.execute(
            "INSERT INTO standings (league_id, season, team_id, rank, played, points, snapshot_date) "
            "VALUES (?,?,?,?,10,20,?)",
            (league_id, season, team_id, rank, snapshot_date),
        )
    conn.commit()


def _upcoming(days_from_now: int = 5) -> str:
    from datetime import timedelta
    return (date.today() + timedelta(days=days_from_now)).isoformat() + "T15:00:00Z"


def test_flags_top3_vs_bottom3_fixture(db_conn):
    league_id = make_league(db_conn)
    teams = [make_team(db_conn, f"Team {i}", league_id) for i in range(10)]  # 10 teams, table_size=10
    ranks = {teams[i]: i + 1 for i in range(10)}
    _make_standings(db_conn, league_id, "2026", ranks)

    match_id = make_match(
        db_conn, league_id, teams[0], teams[9], _upcoming(), status="SCHEDULED"  # rank1 vs rank10
    )

    count = scan_league(db_conn, league_id, "2026")
    assert count == 1
    row = db_conn.execute("SELECT * FROM standings_mismatches WHERE match_id=?", (match_id,)).fetchone()
    assert row["top_team_rank"] == 1
    assert row["bottom_team_rank"] == 10


def test_does_not_flag_midtable_fixture(db_conn):
    league_id = make_league(db_conn)
    teams = [make_team(db_conn, f"Team {i}", league_id) for i in range(10)]
    ranks = {teams[i]: i + 1 for i in range(10)}
    _make_standings(db_conn, league_id, "2026", ranks)

    make_match(db_conn, league_id, teams[4], teams[5], _upcoming(), status="SCHEDULED")  # rank5 vs rank6

    count = scan_league(db_conn, league_id, "2026")
    assert count == 0


def test_skips_tables_smaller_than_minimum_size(db_conn):
    league_id = make_league(db_conn)
    teams = [make_team(db_conn, f"Team {i}", league_id) for i in range(6)]  # only 6 teams - below MIN_TABLE_SIZE
    ranks = {teams[i]: i + 1 for i in range(6)}
    _make_standings(db_conn, league_id, "2026", ranks)

    make_match(db_conn, league_id, teams[0], teams[5], _upcoming(), status="SCHEDULED")

    count = scan_league(db_conn, league_id, "2026")
    assert count == 0


def test_no_standings_returns_zero(db_conn):
    league_id = make_league(db_conn)
    teams = [make_team(db_conn, f"Team {i}", league_id) for i in range(10)]
    make_match(db_conn, league_id, teams[0], teams[9], _upcoming(), status="SCHEDULED")
    assert scan_league(db_conn, league_id, "2026") == 0
