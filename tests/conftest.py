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


def make_match(conn, league_id, home_id, away_id, match_date, status="FINISHED", home_score=None, away_score=None,
               home_score_ht=None, away_score_ht=None, referee=None):
    cur = conn.execute(
        "INSERT INTO matches (league_id, home_team_id, away_team_id, match_date, status, home_score, away_score, "
        "home_score_ht, away_score_ht, referee) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (league_id, home_id, away_id, match_date, status, home_score, away_score,
         home_score_ht, away_score_ht, referee),
    )
    return cur.lastrowid


def make_match_stats(conn, match_id, yellow_home=2, yellow_away=2, red_home=0, red_away=0,
                     shots_home=12, shots_away=10, sot_home=5, sot_away=3,
                     fouls_home=11, fouls_away=12):
    conn.execute(
        "INSERT INTO match_stats (match_id, yellow_cards_home, yellow_cards_away, red_cards_home, red_cards_away, "
        "shots_home, shots_away, shots_on_target_home, shots_on_target_away, fouls_home, fouls_away, "
        "source_provider) VALUES (?,?,?,?,?,?,?,?,?,?,?,'test')",
        (match_id, yellow_home, yellow_away, red_home, red_away, shots_home, shots_away,
         sot_home, sot_away, fouls_home, fouls_away),
    )
