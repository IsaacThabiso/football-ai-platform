from ingestion.league_registry import assign_tier, classify, parse_raw_leagues


def _by_key(rows, normalized_key):
    return next(r for r in rows if r["normalized_key"] == normalized_key)


def test_normal_country_colon_league_format():
    rows = parse_raw_leagues("ENGLAND:Premier league", fixups=[])
    row = rows[0]
    assert row["country"] == "England"
    assert row["name"] == "Premier league"
    assert row["is_active"] == 1


def test_reversed_league_colon_country_format():
    """Some source lines are 'League:Country' instead of 'Country:League' -
    both sides are checked against the known-country list to detect this."""
    rows = parse_raw_leagues("Premier league:England", fixups=[])
    row = rows[0]
    assert row["country"] == "England"
    assert row["name"] == "Premier league"


def test_inverted_two_line_pair():
    text = "National league\nSOMALIA"
    rows = parse_raw_leagues(text, fixups=[])
    row = rows[0]
    assert row["country"] == "Somalia"
    assert row["name"] == "National league"
    assert row["is_active"] == 1


def test_orphaned_league_fragment_kept_not_dropped():
    rows = parse_raw_leagues("npl capita:\ninternational friendlies", fixups=[])
    # Neither "npl capita" nor "international friendlies" resolves to a known
    # country, so both are kept as orphaned league fragments rather than dropped.
    assert len(rows) == 2
    assert all(r["is_active"] == 0 for r in rows)
    assert {r["name"] for r in rows} == {"npl capita", "international friendlies"}


def test_country_only_line_with_no_preceding_fragment_is_orphaned():
    rows = parse_raw_leagues("SOMALIA:", fixups=[])
    assert len(rows) == 1
    assert rows[0]["is_active"] == 0
    assert rows[0]["name"] == "(unspecified)"
    assert rows[0]["country"] == "Somalia"


def test_duplicate_entries_deduped():
    text = "GERMANY:Bundesliga\nGERMANY:Bundesliga\nGermany:bundesliga"
    rows = parse_raw_leagues(text, fixups=[])
    assert len(rows) == 1
    assert "also seen as" in (rows[0]["notes"] or "")


def test_fixups_applied_before_parsing():
    rows = parse_raw_leagues("international frendliies", fixups=[("frendliies", "friendlies")])
    assert rows[0]["name"] == "international friendlies"


def test_classify_gender_english_and_german():
    assert classify("Women's Super League")[0] == "women"
    assert classify("Frauen-Bundesliga")[0] == "women"
    assert classify("Premier League")[0] == "men"


def test_classify_youth_and_reserve():
    assert classify("Brasileiro U20")[1] == "youth"
    assert classify("Reserve League - Apertura")[1] == "reserve"
    assert classify("Premier League")[1] == "senior"


def test_tier1_requires_anchored_match_not_substring():
    """'Northern Premier League' must NOT be classified as tier 1 just because
    'premier league' appears as a substring - it's a real, much lower tier
    competition, a false positive this test guards against regressing."""
    gender, age_group, category = classify("Northen premier league")
    tier = assign_tier("ENGLAND", "Northen premier league", gender, age_group, category)
    assert tier != 1

    gender, age_group, category = classify("Premier league")
    tier = assign_tier("ENGLAND", "Premier league", gender, age_group, category)
    assert tier == 1


def test_womens_bundesliga_not_misfiled_as_tier1_mens():
    gender, age_group, category = classify("Frauen-Bundesliga")
    tier = assign_tier("GERMANY", "Frauen-Bundesliga", gender, age_group, category)
    assert tier == 2
