"""Referee agent: name cleaning, shrinkage, and the retrieve/compute split.

The failure this agent most needs to avoid is confident extremity on no
evidence. A referee with six matches and two bad-tempered derbies would
otherwise be reported as the strictest official in the league.
"""

import sqlite3

import pytest

from agents.referee_agent import (
    MIN_MATCHES_TO_REPORT,
    SHRINKAGE_K,
    RefereeAgent,
    _clean_name,
    _describe,
    referee_profile,
)


@pytest.fixture()
def conn():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.executescript(
        """
        CREATE TABLE matches (id INTEGER PRIMARY KEY AUTOINCREMENT, referee TEXT);
        CREATE TABLE match_stats (match_id INTEGER PRIMARY KEY,
            yellow_cards_home INTEGER, yellow_cards_away INTEGER,
            red_cards_home INTEGER, red_cards_away INTEGER,
            fouls_home INTEGER, fouls_away INTEGER);
        """
    )
    return c


def add_matches(conn, referee, count, cards_each, reds=0, fouls=20):
    for _ in range(count):
        mid = conn.execute("INSERT INTO matches (referee) VALUES (?)", (referee,)).lastrowid
        conn.execute(
            "INSERT INTO match_stats (match_id, yellow_cards_home, yellow_cards_away, "
            "red_cards_home, red_cards_away, fouls_home, fouls_away) VALUES (?,?,?,?,?,?,?)",
            (mid, cards_each // 2, cards_each - cards_each // 2, reds, 0, fouls // 2, fouls // 2),
        )


class TestCleanName:
    @pytest.mark.parametrize("raw,expected", [
        ("A Taylor, England", "A Taylor"),          # API-Football appends country
        ("M Oliver (England)", "M Oliver"),
        ("  P Bankes  ", "P Bankes"),
        ("Referee C Kavanagh", "C Kavanagh"),
        ("", ""),
    ])
    def test_strips_provider_decoration(self, raw, expected):
        assert _clean_name(raw) == expected


class TestShrinkage:
    def test_a_busy_referee_keeps_their_own_rate(self, conn):
        add_matches(conn, "Strict", 80, cards_each=6)
        add_matches(conn, "Other", 200, cards_each=3)
        p = referee_profile(conn, "Strict")
        assert p["cards_per_match_raw"] == 6.0
        # 80 matches is plenty, so the reported figure stays close to their own.
        assert p["cards_per_match"] > 5.5
        assert p["shrinkage_weight"] > 0.85

    def test_a_thin_record_is_pulled_toward_the_league(self, conn):
        add_matches(conn, "Rookie", 5, cards_each=10)     # extreme, tiny sample
        add_matches(conn, "Other", 400, cards_each=3)
        p = referee_profile(conn, "Rookie")
        assert p["cards_per_match_raw"] == 10.0
        # Must land well below the raw figure and above the league baseline.
        assert p["league_cards_per_match"] < p["cards_per_match"] < 10.0
        # Reported to 2dp, so compare at that resolution.
        assert p["shrinkage_weight"] == pytest.approx(5 / (5 + SHRINKAGE_K), abs=0.01)

    def test_shrinkage_is_monotone_in_sample_size(self, conn):
        add_matches(conn, "Few", 6, cards_each=8)
        add_matches(conn, "Many", 90, cards_each=8)
        add_matches(conn, "Other", 300, cards_each=3)
        few, many = referee_profile(conn, "Few"), referee_profile(conn, "Many")
        # Same raw rate, more evidence -> reported closer to the raw rate.
        assert few["cards_per_match_raw"] == many["cards_per_match_raw"]
        assert many["cards_per_match"] > few["cards_per_match"]

    def test_unknown_referee_returns_none(self, conn):
        add_matches(conn, "Known", 10, cards_each=4)
        assert referee_profile(conn, "Nobody") is None

    def test_fouls_per_card_separates_strict_from_card_happy(self, conn):
        # Same cards, very different foul counts: one calls many fouls before
        # reaching for a card, the other does not.
        add_matches(conn, "Lenient", 40, cards_each=4, fouls=40)
        add_matches(conn, "CardHappy", 40, cards_each=4, fouls=12)
        assert referee_profile(conn, "Lenient")["fouls_per_card"] > \
               referee_profile(conn, "CardHappy")["fouls_per_card"]


class TestDescription:
    def test_flags_thin_evidence_in_the_text(self, conn):
        add_matches(conn, "Rookie", 6, cards_each=9)
        add_matches(conn, "Other", 300, cards_each=3)
        text = _describe(referee_profile(conn, "Rookie"))
        assert "6 matches" in text
        assert "pulled toward" in text          # the reader is told it was shrunk

    def test_reports_direction_against_the_league(self, conn):
        add_matches(conn, "Strict", 60, cards_each=7)
        add_matches(conn, "Other", 300, cards_each=3)
        assert "ABOVE the league average" in _describe(referee_profile(conn, "Strict"))


class TestAgentContract:
    def setup_method(self):
        self.agent = RefereeAgent()

    def test_declares_the_capability_it_retrieves_with(self):
        # Without this the coordinator cannot budget-guard it, and the agent
        # would keep calling a provider that is already out of quota.
        assert "fixtures" in self.agent.requires_capabilities

    def test_skips_a_fixture_it_already_covered(self):
        assert self.agent.should_run(
            {"home_name": "A", "away_name": "B", "fresh_kinds": {"referee_intel"}}) is False
        assert self.agent.should_run({"home_name": "A", "away_name": "B", "fresh_kinds": set()}) is True

    def test_needs_both_team_names(self):
        assert self.agent.should_run({"home_name": "A"}) is False

    def test_threshold_is_above_zero(self):
        # Reporting a tendency off one or two matches would be worse than
        # reporting nothing.
        assert MIN_MATCHES_TO_REPORT >= 3
