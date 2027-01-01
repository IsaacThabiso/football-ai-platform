"""Locks in the fix for cross-provider league duplication.

Providers disagree on how to file the same competition: API-Football puts
continental tournaments under country "World", football-data.org under
"Europe", Bzzoiro under "South America". resolve_league() used to filter
candidates by EXACT country string first and only compare names within that
filtered set, so the name comparison never even ran and each provider created
its own leagues row. Live consequence: 370 duplicate matches, and one real
fixture appearing 2-3 times on the dashboard with different predictions.

normalize() separately stripped accents to whitespace instead of folding them,
so "Série A" became "s rie a" and never matched "serie a".
"""

from ingestion.common import normalize, resolve_league
from tests.conftest import make_league


def test_normalize_folds_accents_to_base_letters():
    assert normalize("Série A") == normalize("Serie A")
    assert normalize("Brasileirão") == normalize("Brasileirao")
    assert normalize("Başakşehir") == normalize("Basaksehir")
    assert normalize("Nîmes Olympique") == normalize("Nimes Olympique")


def test_normalize_still_collapses_punctuation_and_case():
    assert normalize("  FC  St.Gallen-1879 ") == "fc st gallen 1879"


def test_same_competition_different_country_taxonomy_resolves_to_one_league(db_conn):
    """The core bug: 'World' vs 'Europe' for the same tournament."""
    existing = make_league(db_conn, country="Europe", name="Conference League")
    resolved = resolve_league(db_conn, "World", "UEFA Europa Conference League", "api_football", "743")
    assert resolved == existing


def test_europa_league_variants_resolve_together(db_conn):
    existing = make_league(db_conn, country="Europe", name="Europa League")
    assert resolve_league(db_conn, "World", "UEFA Europa League", "api_football", "3") == existing


def test_sudamericana_variants_resolve_together(db_conn):
    existing = make_league(db_conn, country="South America", name="Copa Sudamericana")
    assert resolve_league(db_conn, "World", "CONMEBOL Sudamericana", "bzzoiro", "11") == existing


def test_accented_league_name_resolves_to_unaccented_existing(db_conn):
    existing = make_league(db_conn, country="Brazil", name="Serie A")
    resolved = resolve_league(db_conn, "Brazil", "Campeonato Brasileiro Série A", "football_data_org", "2013")
    assert resolved == existing


def test_distinct_competitions_are_not_merged(db_conn):
    """The dangerous failure mode of loose matching - these share the word
    'League' and must stay separate."""
    epl = make_league(db_conn, country="England", name="Premier League")
    ucl = resolve_league(db_conn, "Europe", "UEFA Champions League", "api_football", "2")
    assert ucl != epl


def test_same_name_different_countries_prefers_matching_country(db_conn):
    """Country still breaks ties - it just no longer gates the comparison."""
    england = make_league(db_conn, country="England", name="Premier League", normalized_key="england|premier league")
    russia = make_league(db_conn, country="Russia", name="Premier League", normalized_key="russia|premier league")
    assert resolve_league(db_conn, "Russia", "Premier League", "api_football", "235") == russia
    assert resolve_league(db_conn, "England", "Premier League", "football_data_org", "PL") == england


def test_provider_id_mapping_short_circuits_on_second_call(db_conn):
    """First resolution pins the mapping; the second must reuse it rather than
    re-running fuzzy matching."""
    first = resolve_league(db_conn, "Europe", "Conference League", "api_football", "848")
    second = resolve_league(db_conn, "Somewhere Else Entirely", "Totally Different Name", "api_football", "848")
    assert second == first


def test_unknown_league_still_creates_a_new_row(db_conn):
    make_league(db_conn, country="England", name="Premier League")
    new_id = resolve_league(db_conn, "Bhutan", "Bhutan Premier League Reserve Cup", "bzzoiro", "9001")
    row = db_conn.execute("SELECT country, name FROM leagues WHERE id=?", (new_id,)).fetchone()
    assert row["country"] == "Bhutan"


def test_resolution_is_symmetric_between_providers(db_conn):
    """Whichever provider arrives first, both must land on the same league."""
    a = resolve_league(db_conn, "World", "UEFA Europa Conference League", "api_football", "743")
    b = resolve_league(db_conn, "Europe", "Conference League", "football_data_org", "CL2")
    assert a == b
