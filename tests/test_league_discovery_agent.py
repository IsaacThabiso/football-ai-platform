"""League name matching, and specifically the ways it must refuse to match.

Every rejection test below is a real false positive the first version of this
matcher produced and wrote to league_provider_map. They are kept as tests
because the failure is silent: a wrongly mapped league quietly files one
competition's fixtures under another, and no page, log or metric would show it.

The asymmetry is deliberate throughout - an unmapped league costs one league's
data, a mismapped one corrupts two.
"""

from agents.league_discovery_agent import (
    _discriminators,
    _same_country,
    best_match,
    name_similarity,
)


class TestRefusals:
    """Each of these scored 100% or close, and each was wrong."""

    def test_english_league_one_is_not_french_ligue_1(self):
        """The original failure: both reduce to a bare tier number.

        "league" and "ligue" are generic, so stripping them left {"1"} on one
        side and a perfect match on the other. A number alone identifies
        nothing.
        """
        assert name_similarity("league 1", "Ligue 1") == 0.0
        assert name_similarity("League One", "Ligue 1") == 0.0

    def test_norwegian_first_division_is_not_ligue_1(self):
        assert name_similarity("1.division", "Ligue 1") == 0.0

    def test_south_australia_is_not_new_south_wales(self):
        """Every one of our tokens appears in theirs; the extra ones are the
        whole point. Coverage alone said 100%."""
        assert name_similarity("Npl south Australia", "Australia New South Wales NPL") == 0.0

    def test_womens_competition_is_not_the_mens(self):
        assert name_similarity("NPL Queensland Women", "NPL Queensland") == 0.0

    def test_age_group_competition_is_not_the_senior_one(self):
        assert name_similarity("NPL NSW U20", "NPL NSW") == 0.0

    def test_division_b_is_not_division_a(self):
        assert name_similarity(
            "FNL 2 - Division B - Group 2", "Russia FNL 2 Division A Gold Group 2") == 0.0

    def test_a_compass_qualifier_is_not_optional(self):
        assert name_similarity("NPL NSW", "Australia Northern NSW NPL") == 0.0

    def test_tier_two_is_not_tier_one(self):
        assert name_similarity("Victoria Premier League 2", "Victoria Premier League") == 0.0


class TestAcceptances:
    """Real pairs that SHOULD map, so the rules are not merely strict."""

    def test_matches_a_more_decorated_provider_name(self):
        assert name_similarity("NPL ACT", "Australia ACT NPL") >= 0.6

    def test_matches_an_exact_name(self):
        assert name_similarity("NPL Queensland", "NPL Queensland") == 1.0

    def test_matches_across_accents_and_punctuation(self):
        assert name_similarity("Brasileirao Serie A", "Brasileirão Série A") >= 0.6

    def test_identical_tier_markers_do_not_block_a_match(self):
        """Discriminators gate on DIFFERENCE, not on being present at all."""
        assert _discriminators("FNL 2 Division B Group 2") == _discriminators(
            "Russia FNL 2 Division B Group 2")
        assert name_similarity("FNL 2 Division B Group 2",
                               "Russia FNL 2 Division B Group 2", "Russia") >= 0.6

    def test_a_country_prefix_on_the_provider_name_is_not_held_against_it(self):
        """Catalogues prefix the country; our names keep it in its own column."""
        assert name_similarity("1. Divisjon", "Norwegian 1. Divisjon", "Norway",
                               country_confirmed=True) >= 0.6
        assert name_similarity("ACT NPL", "Australia ACT NPL", "Australia") >= 0.6

    def test_a_generic_name_needs_a_confirmed_country_on_both_sides(self):
        """"1. Divisjon" identifies a league only once the country is known.

        The same pair must be refused when the catalogue states no country,
        because that is indistinguishable from a first division anywhere.
        """
        assert name_similarity("1. Divisjon", "1. Division", "Norway",
                               country_confirmed=True) >= 0.6
        assert name_similarity("1. Divisjon", "1. Division", "Norway",
                               country_confirmed=False) == 0.0


class TestDiscriminators:
    def test_picks_up_numbers_letters_gender_age_and_compass(self):
        assert "2" in _discriminators("Serie 2")
        assert "b" in _discriminators("Division B")
        assert "women" in _discriminators("Premier League Women")
        assert "u20" in _discriminators("NPL U20")
        assert "north" in _discriminators("North Division")

    def test_ordinary_words_are_not_discriminators(self):
        assert _discriminators("Campeonato Acreano") == set()


class TestCountryGate:
    def test_different_countries_never_match(self):
        assert not _same_country("England", "France")

    def test_missing_country_is_permitted(self):
        """Bzzoiro files continental competitions under Africa/Europe."""
        assert _same_country("England", None)
        assert _same_country(None, "Europe")

    def test_country_substring_counts_as_agreement(self):
        assert _same_country("Korea", "Korea Republic")


class TestBestMatch:
    def test_returns_nothing_rather_than_a_closest_guess(self):
        catalogue = [{"id": 1, "name": "Ligue 1", "country": "France"}]
        entry, score, _, _ = best_match({"name": "league 1", "country": "England"}, catalogue)
        assert entry is None and score == 0.0

    def test_country_filter_applies_before_scoring(self):
        catalogue = [
            {"id": 1, "name": "NPL Queensland", "country": "Brazil"},
            {"id": 2, "name": "NPL Queensland", "country": "Australia"},
        ]
        entry, _, _, _ = best_match({"name": "NPL Queensland", "country": "Australia"}, catalogue)
        assert entry["id"] == 2

    def test_alternate_names_are_searched(self):
        catalogue = [{"id": 9, "name": "Brazil Serie D", "country": "Brazil",
                      "alternates": "Campeonato Acreano, Acreano"}]
        entry, score, matched, strong = best_match(
            {"name": "Campeonato Acreano", "country": "Brazil"}, catalogue)
        assert entry is not None and score >= 0.6
        # The matched STRING must be the alternate, not the primary name -
        # reporting "Brazil Serie D" here would read as an obvious error and
        # hide a correct match.
        assert matched == "Campeonato Acreano"
        assert strong is True

    def test_a_country_only_match_is_reported_but_not_strong(self):
        """Strong gates the automatic write; the proposal is still returned."""
        catalogue = [{"id": 3, "name": "Primera B Metropolitana", "country": "Argentina"}]
        entry, score, _, strong = best_match(
            {"name": "Primera B", "country": "Argentina"}, catalogue)
        assert entry is not None and score >= 0.6
        assert strong is False, "must not be written automatically"
