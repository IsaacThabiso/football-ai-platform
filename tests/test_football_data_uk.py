"""football-data.co.uk parsing and team resolution.

The team matcher is the risky part of this source - it turns broadcast short
forms into registry ids, and a wrong answer silently attaches a season of
results to the wrong club. These cases are the ones a dry run against the live
registry actually got wrong before the rules below existed.
"""

import sqlite3

import pytest

from ingestion.football_data_import import (
    _pair_score,
    _resolve_division_teams,
    _resolve_team,
    _tokens,
    parse_date,
    season_label,
)
from ingestion.providers.football_data_uk import FootballDataUKAdapter

# Mirrors config/football_data_uk.yaml. "club" is deliberately absent: it looks
# like a club-form word but is the whole of what distinguishes Club Brugge from
# Cercle Brugge.
NOISE = frozenset({"fc", "afc", "sv", "sc", "vfb", "vfl", "de", "rcd"})
ALIASES = {"utd": "united", "rvs": "rovers", "weds": "wednesday", "munich": "munchen"}


def tok(name):
    return _tokens(name, NOISE, ALIASES)


class TestParseDate:
    def test_four_digit_year(self):
        assert parse_date("15/08/2025", "20:00") == "2025-08-15T20:00:00"

    def test_two_digit_year_2000s(self):
        # "19/08/00" is season 2000/01, not 1900 - the files reach back to 1993
        # so anything below 93 is a 2000s season.
        assert parse_date("19/08/00").startswith("2000-08-19")

    def test_two_digit_year_1990s(self):
        assert parse_date("14/08/93").startswith("1993-08-14")

    def test_missing_time_defaults_to_midnight(self):
        assert parse_date("19/08/00") == "2000-08-19T00:00:00"

    @pytest.mark.parametrize("bad", ["", None, "not-a-date", "15-08-2025"])
    def test_unparseable_returns_none(self, bad):
        assert parse_date(bad) is None


class TestSeasonLabel:
    @pytest.mark.parametrize("code,expected", [
        ("2526", "2025/2026"), ("0001", "2000/2001"), ("9394", "1993/1994"), ("9900", "1999/2000"),
    ])
    def test_label(self, code, expected):
        assert season_label(code) == expected


class TestCsvParsing:
    def test_skips_rows_without_a_result(self):
        csv = ("Div,Date,HomeTeam,AwayTeam,FTHG,FTAG\n"
               "E0,15/08/2025,Liverpool,Bournemouth,4,2\n"
               "E0,16/08/2025,Arsenal,Leeds,,\n"
               "\n")
        rows = FootballDataUKAdapter._parse(csv)
        assert len(rows) == 1
        assert rows[0]["HomeTeam"] == "Liverpool"

    def test_repairs_mojibake(self):
        # Served as text/csv with no charset, so requests decodes UTF-8 bytes as
        # ISO-8859-1 per RFC 2616 and every accented club name arrives
        # doubly-decoded. Reproduced by doing exactly that to a correct name
        # rather than pasting the mangled form, whose bytes include unprintable
        # control characters that do not survive being typed into a source file.
        clean = "Preußen Münster"
        mangled = clean.encode("utf-8").decode("latin-1")
        assert mangled != clean
        csv = ("Div,Date,HomeTeam,AwayTeam,FTHG,FTAG\n"
               f"D2,15/08/2025,{mangled},Hertha,1,0\n")
        assert FootballDataUKAdapter._parse(csv)[0]["HomeTeam"] == clean

    def test_leaves_correct_text_alone(self):
        clean = "Preußen Münster"
        csv = ("Div,Date,HomeTeam,AwayTeam,FTHG,FTAG\n"
               f"D2,15/08/2025,{clean},Hertha,1,0\n")
        assert FootballDataUKAdapter._parse(csv)[0]["HomeTeam"] == clean

    def test_strips_bom_from_first_header(self):
        rows = FootballDataUKAdapter._parse(
            "﻿Div,Date,HomeTeam,AwayTeam,FTHG,FTAG\nE0,15/08/2025,Liverpool,Bournemouth,4,2\n")
        assert rows[0]["Div"] == "E0"


class TestPairScore:
    def test_exact_scores_higher_than_prefix(self):
        assert _pair_score(["manchester"], ["manchester"]) > _pair_score(["man"], ["manchester"])

    def test_prefix_match(self):
        assert _pair_score(tok("Man United"), tok("Manchester United")) > 0

    def test_abbreviation_does_not_reach_the_wrong_club(self):
        united = _pair_score(tok("Man United"), tok("Manchester United"))
        city = _pair_score(tok("Man United"), tok("Manchester City"))
        assert united > city

    def test_long_token_containment(self):
        # "M'gladbach" normalizes to tokens including "gladbach", which only
        # appears as a substring of "monchengladbach".
        assert _pair_score(["gladbach"], ["borussia", "monchengladbach"]) > 0

    def test_short_token_does_not_match_by_containment(self):
        # A 3-char token must be a PREFIX, never an interior substring, or "ath"
        # would match half the registry.
        assert _pair_score(["ath"], ["southampton"]) == 0

    def test_each_candidate_token_consumed_once(self):
        # Two identical query tokens must not both claim the same candidate one.
        assert _pair_score(["united", "united"], ["united"]) == 3


@pytest.fixture()
def conn():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.executescript(
        """
        CREATE TABLE teams (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
                            short_name TEXT, country TEXT, league_id INTEGER);
        CREATE TABLE matches (id INTEGER PRIMARY KEY AUTOINCREMENT, league_id INTEGER,
                              home_team_id INTEGER, away_team_id INTEGER);
        CREATE TABLE team_provider_map (team_id INTEGER, provider_name TEXT,
                                        provider_team_id TEXT, confidence TEXT,
                                        last_verified_at TEXT,
                                        UNIQUE(team_id, provider_name));
        """
    )
    return c


CFG = {"noise_tokens": list(NOISE), "token_aliases": ALIASES, "name_overrides": {}}


def add_team(conn, name, league_id=1, matches=0):
    tid = conn.execute("INSERT INTO teams (name, league_id) VALUES (?,?)", (name, league_id)).lastrowid
    for _ in range(matches):
        conn.execute("INSERT INTO matches (league_id, home_team_id, away_team_id) VALUES (?,?,?)",
                     (league_id, tid, tid))
    return tid


class TestResolveTeam:
    def test_exact_name(self, conn):
        tid = add_team(conn, "Liverpool")
        res = _resolve_team(conn, "Liverpool", "England", 1, CFG, {})
        assert (res.team_id, res.how) == (tid, "exact")

    def test_fuzzy_abbreviation(self, conn):
        united = add_team(conn, "Manchester United")
        add_team(conn, "Manchester City")
        res = _resolve_team(conn, "Man United", "England", 1, CFG, {})
        assert (res.team_id, res.how) == (united, "fuzzy")

    def test_shorter_name_wins_when_scores_tie(self, conn):
        # "Dundee" against "Dundee FC" and "Dundee United": both contain the
        # queried token, but United carries a distinctive one the query never
        # mentioned, so the plain club is the better answer.
        dundee = add_team(conn, "Dundee FC")
        add_team(conn, "Dundee United")
        assert _resolve_team(conn, "Dundee", "Scotland", 1, CFG, {}).team_id == dundee

    def test_refuses_to_guess_between_two_equally_plausible_clubs(self, conn):
        # Same score, same token count, different distinctive tokens - there is
        # no evidence to choose, and picking either would silently file a whole
        # season against the wrong club.
        add_team(conn, "Athletic")
        add_team(conn, "Athens")
        team_id, how, _ = _resolve_team(conn, "Ath", "Spain", 1, CFG, {})
        assert how == "created"
        assert conn.execute("SELECT name FROM teams WHERE id=?", (team_id,)).fetchone()["name"] == "Ath"

    def test_partial_match_cannot_win_unopposed(self, conn):
        # Observed live: "Club Brugge" shares only "Brugge" with "Cercle
        # Brugge", and with no rival candidate it won on that alone and merged
        # two different clubs' histories. A distinctive word left unmatched now
        # disqualifies the candidate outright.
        cercle = add_team(conn, "Cercle Brugge")
        team_id, how, _ = _resolve_team(conn, "Club Brugge", "Belgium", 1, CFG, {})
        assert how == "created"
        assert team_id != cercle

    def test_shared_prefix_word_is_not_enough(self, conn):
        # Same failure through a different door: "St Truiden" and "St. Gilloise"
        # share only "St".
        gilloise = add_team(conn, "St. Gilloise")
        team_id, how, _ = _resolve_team(conn, "St Truiden", "Belgium", 1, CFG, {})
        assert how == "created"
        assert team_id != gilloise

    def test_still_matches_when_every_distinctive_word_is_accounted_for(self, conn):
        # The guard must not block the abbreviations it exists to support.
        brugge = add_team(conn, "Club Brugge KV")
        add_team(conn, "Cercle Brugge")
        assert _resolve_team(conn, "Club Brugge", "Belgium", 1, CFG, {}).team_id == brugge

    def test_collapses_duplicate_registry_rows_onto_the_busier_one(self, conn):
        # The registry holds the same club twice ("Brighton & Hove Albion FC" and
        # "Brighton & Hove Albion"). Both reduce to identical distinctive tokens,
        # so they are one club - refusing would create a third row.
        busy = add_team(conn, "Brighton & Hove Albion FC", matches=40)
        add_team(conn, "Brighton & Hove Albion", matches=2)
        res = _resolve_team(conn, "Brighton", "England", 1, CFG, {})
        assert (res.team_id, res.how) == (busy, "fuzzy_dedup")

    def test_extra_distinctive_token_loses(self, conn):
        # "Barcelona" must not resolve to "RCD Espanyol de Barcelona", which
        # carries a distinctive token the query never mentioned.
        barca = add_team(conn, "FC Barcelona")
        add_team(conn, "RCD Espanyol de Barcelona")
        assert _resolve_team(conn, "Barcelona", "Spain", 1, CFG, {}).team_id == barca

    def test_name_override_wins(self, conn):
        add_team(conn, "Queens Park Rangers")
        cfg = dict(CFG, name_overrides={"qpr": "Queens Park Rangers"})
        assert _resolve_team(conn, "QPR", "England", 1, cfg, {}).how == "override"

    def test_creates_when_pool_is_empty(self, conn):
        team_id, how, _ = _resolve_team(conn, "Telstar", "Netherlands", 99, CFG, {})
        assert how == "created"
        assert conn.execute("SELECT country FROM teams WHERE id=?", (team_id,)).fetchone()["country"] == "Netherlands"

    def test_second_call_uses_the_persisted_mapping(self, conn):
        add_team(conn, "Manchester United")
        add_team(conn, "Manchester City")
        first = _resolve_team(conn, "Man United", "England", 1, CFG, {})
        again = _resolve_team(conn, "Man United", "England", 1, CFG, {})
        assert (again.team_id, again.how) == (first.team_id, "mapped")

    def test_womens_side_never_folds_onto_the_mens(self, conn):
        add_team(conn, "Arsenal")
        team_id, how, _ = _resolve_team(conn, "Arsenal Women", "England", 1, CFG, {})
        assert how == "created"
        assert team_id != conn.execute("SELECT id FROM teams WHERE name='Arsenal'").fetchone()["id"]


class TestDivisionInjectivity:
    """Two different names in one division file are always two different clubs."""

    def test_two_names_never_share_a_team(self, conn):
        # Observed live: "Paris FC" and "Paris SG" both reduced to a "Paris"
        # that matched Paris Saint-Germain. Neither lookup could tell on its own
        # that one of them had to be someone else.
        psg = add_team(conn, "Paris Saint-Germain FC")
        resolved = _resolve_division_teams(
            conn, ["Paris FC", "Paris SG"], "France", 1, CFG, {})
        assert len({r.team_id for r in resolved.values()}) == 2
        # "Paris SG" leaves fewer registry tokens unaccounted for, so it keeps PSG.
        assert resolved["Paris SG"].team_id == psg
        assert resolved["Paris FC"].how == "created"

    def test_stronger_claim_keeps_the_club(self, conn):
        # An exact hit must outrank a fuzzy one regardless of listing order.
        exact = add_team(conn, "Brugge")
        resolved = _resolve_division_teams(
            conn, ["Brugge", "Cercle Brugge"], "Belgium", 1, CFG, {})
        assert resolved["Brugge"].team_id == exact
        assert resolved["Cercle Brugge"].team_id != exact

    def test_leaves_unambiguous_divisions_alone(self, conn):
        arsenal = add_team(conn, "Arsenal")
        chelsea = add_team(conn, "Chelsea")
        resolved = _resolve_division_teams(conn, ["Arsenal", "Chelsea"], "England", 1, CFG, {})
        assert resolved["Arsenal"].team_id == arsenal
        assert resolved["Chelsea"].team_id == chelsea
        assert all(r.how == "exact" for r in resolved.values())
