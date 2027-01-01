"""Standings-mismatch scanner - rule-based, not ML. Flags upcoming fixtures
where one side sits in the top 3 of its league table and the other in the
bottom 3, regardless of which side is home/away. Rank-gap correlates with
blowout/high-goal games, so every place this is displayed also joins in that
match's goal-spike probabilities (see app/routes/mismatches.py).
"""

import sqlite3
from datetime import date, timedelta

MIN_TABLE_SIZE = 8
STANDINGS_FRESHNESS_DAYS = 7
LOOKAHEAD_DAYS = 14


def _latest_standings_snapshot(conn: sqlite3.Connection, league_id: int, season: str) -> tuple[str, list] | None:
    snapshot_row = conn.execute(
        "SELECT MAX(snapshot_date) AS d FROM standings WHERE league_id=? AND season=? "
        "AND snapshot_date >= date('now', ?)",
        (league_id, season, f"-{STANDINGS_FRESHNESS_DAYS} days"),
    ).fetchone()
    if not snapshot_row or not snapshot_row["d"]:
        return None
    snapshot_date = snapshot_row["d"]
    rows = conn.execute(
        "SELECT team_id, rank FROM standings WHERE league_id=? AND season=? AND snapshot_date=?",
        (league_id, season, snapshot_date),
    ).fetchall()
    return snapshot_date, rows


def scan_league(conn: sqlite3.Connection, league_id: int, season: str) -> int:
    snapshot = _latest_standings_snapshot(conn, league_id, season)
    if not snapshot:
        return 0
    snapshot_date, standings_rows = snapshot
    table_size = len(standings_rows)
    if table_size < MIN_TABLE_SIZE:
        return 0

    rank_by_team = {r["team_id"]: r["rank"] for r in standings_rows}
    top3_teams = {t for t, r in rank_by_team.items() if r <= 3}
    bottom3_teams = {t for t, r in rank_by_team.items() if r > table_size - 3}

    fixtures = conn.execute(
        "SELECT id, home_team_id, away_team_id FROM matches WHERE league_id=? AND status='SCHEDULED' "
        "AND date(match_date) BETWEEN date('now') AND date('now', ?)",
        (league_id, f"+{LOOKAHEAD_DAYS} days"),
    ).fetchall()

    count = 0
    for fx in fixtures:
        home_id, away_id = fx["home_team_id"], fx["away_team_id"]
        if home_id in top3_teams and away_id in bottom3_teams:
            top_id, bottom_id = home_id, away_id
        elif home_id in bottom3_teams and away_id in top3_teams:
            top_id, bottom_id = away_id, home_id
        else:
            continue

        conn.execute(
            "INSERT INTO standings_mismatches (match_id, league_id, top_team_id, top_team_rank, "
            "bottom_team_id, bottom_team_rank, table_size, snapshot_date) VALUES (?,?,?,?,?,?,?,?) "
            "ON CONFLICT(match_id) DO UPDATE SET top_team_rank=excluded.top_team_rank, "
            "bottom_team_rank=excluded.bottom_team_rank, snapshot_date=excluded.snapshot_date",
            (fx["id"], league_id, top_id, rank_by_team[top_id], bottom_id, rank_by_team[bottom_id],
             table_size, snapshot_date),
        )
        count += 1
    conn.commit()
    return count


def scan_all_leagues(conn: sqlite3.Connection, season: str | None = None) -> dict:
    season = season or str(date.today().year if date.today().month >= 7 else date.today().year - 1)
    results = {}
    leagues = conn.execute("SELECT id, display_name FROM leagues WHERE is_active=1").fetchall()
    for league in leagues:
        n = scan_league(conn, league["id"], season)
        if n:
            results[league["display_name"]] = n
    return results


if __name__ == "__main__":
    from core.db import get_connection
    conn = get_connection()
    print(scan_all_leagues(conn))
    conn.close()
