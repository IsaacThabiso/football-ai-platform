import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.db import get_connection, init_db


@pytest.fixture
def db_conn(tmp_path):
    """A fresh, isolated schema per test - never touches the real football.db."""
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    yield conn
    conn.close()


def make_league(conn, country="Testland", name="Test League", tier=1, normalized_key=None):
    key = normalized_key or f"{country.lower()}|{name.lower()}"
    cur = conn.execute(
        "INSERT INTO leagues (raw_name, country, name, display_name, normalized_key, tier) VALUES (?,?,?,?,?,?)",
        (name, country, name, f"{country}: {name}", key, tier),
    )
    return cur.lastrowid


def make_team(conn, name, league_id=None):
    cur = conn.execute("INSERT INTO teams (name, league_id) VALUES (?, ?)", (name, league_id))
    return cur.lastrowid


def make_match(conn, league_id, home_id, away_id, match_date, status="FINISHED", home_score=None, away_score=None):
    cur = conn.execute(
        "INSERT INTO matches (league_id, home_team_id, away_team_id, match_date, status, home_score, away_score) "
        "VALUES (?,?,?,?,?,?,?)",
        (league_id, home_id, away_id, match_date, status, home_score, away_score),
    )
    return cur.lastrowid
