"""Choosing the right Wikidata entity for a registry club.

This is the whole risk of the Wikidata source. A search for "Liverpool F.C."
returns a Montevideo club, a reserves side and an amateur club of the same name
alongside the one we want, and picking wrong would place a match thousands of
kilometres from where it is played.
"""

from ingestion.club_metadata import choose_entity


def candidate(label, country="England", venue="Anfield", cap="61276", lat="53.43", lon="-2.96"):
    return {"club_label": label, "country": country, "venue_name": venue,
            "venue_wikidata_id": f"Q{abs(hash(label)) % 100000}", "capacity": cap,
            "latitude": lat, "longitude": lon, "surface": "grass",
            "opened": "1884-01-01", "city": "Liverpool",
            "wikidata_id": f"Q{abs(hash(label)) % 99999}"}


class TestChooseEntity:
    def test_picks_the_exact_club(self):
        chosen, reason = choose_entity("Liverpool FC", "England", [candidate("Liverpool F.C.")])
        assert chosen is not None and reason == "matched"

    def test_rejects_a_club_in_another_country(self):
        # "Liverpool F.C. (Montevideo)" is a real Wikidata hit for this search.
        chosen, reason = choose_entity(
            "Liverpool FC", "England",
            [candidate("Liverpool F.C.", country="Uruguay", venue="Belvedere")])
        assert chosen is None

    def test_rejects_a_reserves_side(self):
        chosen, _ = choose_entity(
            "Liverpool FC", "England", [candidate("Liverpool F.C. Reserves and Academy")])
        assert chosen is None

    def test_rejects_a_womens_side(self):
        chosen, _ = choose_entity("Arsenal", "England", [candidate("Arsenal W.F.C. Women")])
        assert chosen is None

    def test_refuses_a_tie_between_two_plausible_clubs(self):
        chosen, reason = choose_entity(
            "Athletic", "Spain",
            [candidate("Athletic", country="Spain"), candidate("Athletic", country="Spain")])
        assert chosen is None
        assert "tie" in reason

    def test_prefers_the_entity_that_actually_has_a_venue(self):
        # An entity with no stadium tells us nothing, so between equal names the
        # useful one wins.
        without = candidate("Liverpool F.C.", venue=None)
        without["venue_name"] = None
        with_venue = candidate("Liverpool F.C.")
        chosen, _ = choose_entity("Liverpool FC", "England", [without, with_venue])
        assert chosen is with_venue

    def test_distinctive_word_left_unmatched_is_refused(self):
        # Same rule as the football-data.co.uk matcher: "Brugge" alone must not
        # absorb "Cercle Brugge".
        chosen, _ = choose_entity("Club Brugge", "Belgium",
                                  [candidate("Cercle Brugge", country="Belgium")])
        assert chosen is None

    def test_unknown_country_does_not_veto(self):
        # leagues.country is 'Unknown' for a large part of the registry, so it
        # must not be treated as a mismatch.
        chosen, _ = choose_entity("Ajax", "Unknown",
                                  [candidate("AFC Ajax", country="Netherlands")])
        assert chosen is not None

    def test_no_candidates_reports_why(self):
        chosen, reason = choose_entity("Anywhere United", "England", [])
        assert chosen is None and reason
