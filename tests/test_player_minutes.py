"""Expected minutes, and the difference between a rate and a role.

A season aggregate answers "how often does he score WHEN he plays". It says
nothing about whether he is playing. Treating the first as an answer to the
second is how /goalscorers came to rank a player who had not left the bench in
five matches at 18% to score, above players who actually start.

The recent-minutes figure is the corrective, and the tests below pin the one
property that matters: a MEASURED zero must beat an ASSUMED sixty.
"""

from features.player_features import (
    DEFAULT_EXPECTED_MINUTES_BY_POSITION,
    expected_minutes,
    player_scoring_rate,
)
from tests.conftest import make_league, make_match, make_team


def _player(conn, name, team_id, position="F"):
    cur = conn.execute(
        "INSERT INTO players (name, normalized_name, team_id, position) VALUES (?,?,?,?)",
        (name, name.lower(), team_id, position),
    )
    return cur.lastrowid


def _season(conn, player_id, team_id, goals, played, minutes=None):
    conn.execute(
        "INSERT INTO player_season_stats (player_id, team_id, league_id, season, goals, "
        "played_matches, minutes_played, source_provider) VALUES (?,?,NULL,'2025',?,?,?,'test')",
        (player_id, team_id, goals, played, minutes),
    )


def _appearances(conn, player_id, team_id, league_id, other_id, minutes_each, n=5, goals_each=0):
    for i in range(n):
        match = make_match(conn, league_id, team_id, other_id, f"2025-05-{i + 1:02d}T15:00:00",
                           status="FINISHED", home_score=1, away_score=0)
        conn.execute(
            "INSERT INTO player_match_stats (player_id, match_id, team_id, minutes_played, goals, "
            "source_provider) VALUES (?,?,?,?,?,'test')",
            (player_id, match, team_id, minutes_each, goals_each),
        )


def _setup(db_conn):
    league = make_league(db_conn)
    team = make_team(db_conn, "Ours", league)
    other = make_team(db_conn, "Theirs", league)
    return league, team, other


def test_a_benched_player_gets_zero_expected_minutes_not_sixty(db_conn):
    """The exact regression. He scores when he plays; he is not playing.

    Season stats give him a real rate, so the rate alone would rank him highly.
    Five appearances of zero minutes are the measured fact that must win.
    """
    league, team, other = _setup(db_conn)
    player = _player(db_conn, "Benched", team)
    _season(db_conn, player, team, goals=4, played=14, minutes=1200)
    _appearances(db_conn, player, team, league, other, minutes_each=0, n=5)
    db_conn.commit()

    info = player_scoring_rate(db_conn, player, "2026-01-01")
    assert info["goals_per_90"] > 0, "he does score when he plays - the rate is real"
    assert info["avg_minutes_5"] == 0.0
    assert expected_minutes(info, "F") == 0.0, "assumed 60-70 minutes for a player who does not play"


def test_a_fringe_player_is_scaled_down_not_zeroed(db_conn):
    """Ten minutes a game is not zero and not a start - it should read as ten."""
    league, team, other = _setup(db_conn)
    player = _player(db_conn, "Fringe", team)
    _season(db_conn, player, team, goals=3, played=12, minutes=900)
    _appearances(db_conn, player, team, league, other, minutes_each=10, n=5)
    db_conn.commit()

    info = player_scoring_rate(db_conn, player, "2026-01-01")
    assert info["avg_minutes_5"] == 10.0
    assert expected_minutes(info, "F") == 10.0


def test_recent_minutes_override_the_season_average(db_conn):
    """A dropped starter still carries a high season average.

    90 minutes a game across the season, 5 minutes a game lately - the model
    must use the 5.
    """
    league, team, other = _setup(db_conn)
    player = _player(db_conn, "Dropped", team)
    _season(db_conn, player, team, goals=8, played=20, minutes=1800)  # 90 min/appearance
    _appearances(db_conn, player, team, league, other, minutes_each=5, n=5)
    db_conn.commit()

    info = player_scoring_rate(db_conn, player, "2026-01-01")
    assert info["avg_minutes_5"] == 5.0, "used the season average instead of recent form"


def test_no_per_match_history_still_falls_back_to_the_position_default(db_conn):
    """Absence of data is not evidence of absence from the team.

    With nothing recorded we genuinely do not know, and the position default is
    the honest assumption - it must NOT be replaced by zero.
    """
    league, team, _ = _setup(db_conn)
    player = _player(db_conn, "Unknown", team)
    _season(db_conn, player, team, goals=5, played=15)
    db_conn.commit()

    info = player_scoring_rate(db_conn, player, "2026-01-01")
    assert info["avg_minutes_5"] is None
    assert expected_minutes(info, "F") == DEFAULT_EXPECTED_MINUTES_BY_POSITION["F"]


def test_the_scoring_rate_itself_is_unchanged_by_this(db_conn):
    """Only expected minutes moved. The per-90 rate must be untouched."""
    league, team, other = _setup(db_conn)
    player = _player(db_conn, "Rate", team)
    _season(db_conn, player, team, goals=6, played=12)  # no minutes -> goals/played
    _appearances(db_conn, player, team, league, other, minutes_each=4, n=5)
    db_conn.commit()

    info = player_scoring_rate(db_conn, player, "2026-01-01")
    assert info["goals_per_90"] == 6 / 12
    assert info["confidence"] == "season_aggregate"


def test_a_benched_player_ranks_below_one_who_plays(db_conn):
    """The end-to-end property, since that is what the page shows."""
    from models.goalscorer_model import predict_match_goalscorers

    league, team, other = _setup(db_conn)
    benched = _player(db_conn, "Benched", team)
    starter = _player(db_conn, "Starter", team)
    # The benched player has the better SEASON rate - 0.675 goals/90 against the
    # starter's 0.28 - so on rate alone he wins. Only minutes separate them, and
    # the starter must still come out ahead.
    _season(db_conn, benched, team, goals=9, played=15, minutes=1200)
    _season(db_conn, starter, team, goals=4, played=15, minutes=1300)
    _appearances(db_conn, benched, team, league, other, minutes_each=0, n=5)
    # The starter's recent appearances clear MIN_MINUTES_FOR_RATE, so his rate
    # comes from these rows rather than the season table - he has to actually
    # score in them, or his measured rate is correctly zero.
    _appearances(db_conn, starter, team, league, other, minutes_each=85, n=5, goals_each=1)
    db_conn.commit()

    fixture = make_match(db_conn, league, team, other, "2026-02-01T15:00:00", status="SCHEDULED")
    db_conn.commit()

    ranked = predict_match_goalscorers(db_conn, fixture, top_n=5)
    by_name = {r["name"]: r["probability_score"] for r in ranked}
    assert by_name.get("Starter", 0) > by_name.get("Benched", 0), (
        "a better rate must not outrank actually being on the pitch")
