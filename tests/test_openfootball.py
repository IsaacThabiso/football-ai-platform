"""OpenFootball season parsing.

The important behaviour is what it REFUSES to store. This source lists a whole
season up front, so a file fetched mid-season contains fixtures that have not
been played; recording those as finished 0-0 draws would feed the goals and
corners models results that never happened.
"""

import pytest

from ingestion.openfootball_import import DIVISIONS, _full_time, recent_seasons


class TestFullTime:
    def test_reads_the_full_time_score(self):
        assert _full_time({"ht": [0, 2], "ft": [0, 3]}) == (0, 3)

    def test_half_time_only_is_not_a_result(self):
        # A match in progress has ht but no ft. It must not be stored.
        assert _full_time({"ht": [1, 0]}) == (None, None)

    @pytest.mark.parametrize("value", [None, {}, {"ft": None}, {"ft": [1]}, {"ft": "2-1"}, "2-1"])
    def test_malformed_scores_yield_nothing(self, value):
        assert _full_time(value) == (None, None)

    def test_a_genuine_nil_nil_is_kept(self):
        # 0-0 is a real result and must survive - only a MISSING score is
        # rejected. Conflating the two would silently drop every goalless draw.
        assert _full_time({"ft": [0, 0]}) == (0, 0)


class TestDivisionMapping:
    def test_league_keys_match_the_football_data_pins(self):
        """Both sources must land in the SAME league row.

        If they diverge, one real fixture becomes two rows in two leagues and
        upsert_match cannot tell they are the same match.
        """
        from ingestion.football_data_import import _config
        fduk_keys = {spec["key"] for spec in _config()["divisions"].values()}
        for code, spec in DIVISIONS.items():
            assert spec["key"] in fduk_keys, f"{code} uses a key football-data.co.uk does not"

    def test_every_division_declares_what_it_needs(self):
        for code, spec in DIVISIONS.items():
            assert {"key", "country", "league", "tier"} <= set(spec), code


class TestRecentSeasons:
    def test_shape(self):
        seasons = recent_seasons(3)
        assert len(seasons) == 3
        for season in seasons:
            # OpenFootball's directory form is "2023-24".
            assert len(season) == 7 and season[4] == "-"

    def test_ordered_newest_first(self):
        seasons = recent_seasons(4)
        assert seasons == sorted(seasons, reverse=True)
