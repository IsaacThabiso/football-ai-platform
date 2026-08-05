"""Entity resolution must never write a confident wrong answer.

Every test here pins a failure that actually happened on the first live run.
An unresolved league is visible and fixable; a wrongly resolved one is neither,
so the guards matter more than the hit rate.
"""

import pytest

from ingestion import entity_resolver as er
from ingestion.entity_resolver import (
    NEGATIVE_TTL_DAYS,
    is_international,
    lookup,
    normalise_country,
    remember,
)


class TestCountryVocabulary:
    def test_junk_from_the_leagues_table_is_not_a_country(self):
        """The vocabulary is curated, not read from the table being repaired.

        Deriving it with SELECT DISTINCT country FROM leagues is circular, and
        that table already holds these as countries - which produced
        'Championship -> premier league' and 'Serie A -> serie'.
        """
        for junk in ("premier league", "serie", "caf champions league", "asian cup",
                     "belgian pro league", "australia oceania"):
            assert junk not in er._known_countries(), f"{junk!r} accepted as a country"

    def test_real_countries_are_recognised(self):
        for real in ("netherlands", "portugal", "japan", "south korea",
                     "czech republic", "united arab emirates"):
            assert real in er._known_countries()

    def test_uk_constituent_countries_map_to_football_usage(self):
        """Wikidata says United Kingdom; football says England. Comparing them
        raw rejected every English and Scottish club."""
        assert normalise_country("United Kingdom") == "england"
        assert normalise_country("Czechia") == "czech republic"

    def test_placeholders_resolve_to_nothing(self):
        for junk in ("Unknown", "World", "", "N/A", "Europe"):
            assert normalise_country(junk) is None


class TestInternationalGuard:
    def test_competitions_with_no_country_are_recognised(self):
        """Search answered 'usa' for the World Cup and 'russia' for Club
        Friendlies. Hosting a tournament is not owning it."""
        for name in ("FIFA World Cup", "CONCACAF U20", "UEFA Europa Conference League",
                     "Club Friendlies", "World Cup Qualification CAF", "Copa America 2024"):
            assert is_international(name), name

    def test_domestic_leagues_are_not_flagged(self):
        for name in ("Eredivisie", "Primeira Liga", "Serie A", "J1 League", "Championship"):
            assert not is_international(name), name


class TestCache:
    def test_a_resolved_answer_is_remembered(self, db_conn):
        remember(db_conn, "league_country", "Eredivisie", "netherlands",
                 confidence=0.7, evidence="test", provider="exa")
        hit = lookup(db_conn, "league_country", "Eredivisie")
        assert hit["resolved_value"] == "netherlands"
        assert hit["source_provider"] == "exa"

    def test_a_fresh_failure_is_remembered_so_the_budget_is_not_respent(self, db_conn):
        remember(db_conn, "league_country", "Obscure FC League", None, provider="web_search")
        hit = lookup(db_conn, "league_country", "Obscure FC League")
        assert hit is not None and hit["resolved_value"] is None

    def test_a_stale_failure_is_retried(self, db_conn):
        remember(db_conn, "league_country", "Obscure FC League", None, provider="web_search")
        db_conn.execute(
            "UPDATE entity_resolutions SET resolved_at = datetime('now', ?) WHERE query=?",
            (f"-{NEGATIVE_TTL_DAYS + 1} days", "Obscure FC League"))
        db_conn.commit()
        assert lookup(db_conn, "league_country", "Obscure FC League") is None

    def test_re_resolving_updates_rather_than_duplicating(self, db_conn):
        remember(db_conn, "league_country", "X", None, provider="web_search")
        remember(db_conn, "league_country", "X", "spain", confidence=0.7, provider="exa")
        assert db_conn.execute(
            "SELECT COUNT(*) FROM entity_resolutions WHERE query='X'").fetchone()[0] == 1
        assert lookup(db_conn, "league_country", "X")["resolved_value"] == "spain"

    def test_context_separates_identical_names(self, db_conn):
        """'Liverpool' in England and in Uruguay are different lookups."""
        remember(db_conn, "team_country", "Liverpool", "england", context="eng", provider="exa")
        remember(db_conn, "team_country", "Liverpool", "uruguay", context="uru", provider="exa")
        assert lookup(db_conn, "team_country", "Liverpool", "eng")["resolved_value"] == "england"
        assert lookup(db_conn, "team_country", "Liverpool", "uru")["resolved_value"] == "uruguay"


class TestSearchOutageIsNotAnAnswer:
    def test_an_empty_payload_raises_rather_than_caching_a_negative(self, monkeypatch):
        """sportsrc returned ok=True with an EMPTY body (its TLS cert fails), and
        ten leagues including Eredivisie were recorded as having no country when
        nothing had actually looked. An outage must never become a cached fact."""
        class _Result:
            ok, data, provider, reason = True, None, "sportsrc", None

        monkeypatch.setattr(er, "orchestrator_call", lambda *a, **k: _Result())
        monkeypatch.setattr(er.registry, "for_capability", lambda cap: ["something"])
        with pytest.raises(er.SearchUnavailable):
            er._country_from_search("Eredivisie")

    def test_an_ambiguous_result_resolves_to_nothing(self, monkeypatch):
        """Two countries mentioned equally often means the page is about a
        fixture between them, not about where the league is - which returned
        'canada' for MLS."""
        class _Result:
            ok = True
            data = {"results": ["canada vs usa friendly, canada and usa"]}
            provider, reason = "exa", None

        monkeypatch.setattr(er, "orchestrator_call", lambda *a, **k: _Result())
        monkeypatch.setattr(er.registry, "for_capability", lambda cap: ["something"])
        assert er._country_from_search("MLS") is None


class TestCountryInTheName:
    """The name usually says it, and checking it must come before search.

    Skipping this sent 'Barbados-premier league' to Wales, 'Burkina faso ligue 1'
    to Senegal and 'Fa cup china' to Russia - a search result is a popularity
    contest, and the answer was in the string all along.
    """

    def test_the_obvious_cases(self):
        from ingestion.entity_resolver import country_in_name
        assert country_in_name("Barbados-premier league") == "barbados"
        assert country_in_name("Burkina faso ligue 1") == "burkina faso"
        assert country_in_name("Fa cup china") == "china"
        assert country_in_name("kings league Mexico play offs") == "mexico"

    def test_word_boundaries_stop_niger_matching_inside_nigeria(self):
        from ingestion.entity_resolver import country_in_name
        assert country_in_name("Nigeria Premier League") == "nigeria"
        assert country_in_name("Niger Super Ligue") == "niger"

    def test_longest_match_wins(self):
        """'south korea' must not be shadowed by a bare 'korea' entry."""
        from ingestion.entity_resolver import country_in_name
        assert country_in_name("South Korea K League 1") == "south korea"

    def test_a_name_with_no_country_returns_nothing(self):
        from ingestion.entity_resolver import country_in_name
        assert country_in_name("Championship") is None
        assert country_in_name("Eredivisie") is None
