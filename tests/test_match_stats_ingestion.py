"""Flattening one provider payload into match_stats columns.

Every assertion here is about a wrong number being worse than no number. A
missing statistic that reads as NULL costs the model one input; a missing
statistic that reads as 0 tells it a match had no shots, which is a fact that
never happened.
"""

from ingestion.match_stats_ingestion import extract_stats


def _payload(home: dict, away: dict) -> dict:
    return {"event_id": 1, "stats": {"home": home, "away": away}}


def test_flat_statistics_map_to_their_columns():
    out = extract_stats(_payload(
        {"total_shots": 19, "shots_on_target": 7, "fouls": 11, "yellow_cards": 2,
         "ball_possession": 35, "expected_goals": 1.79, "big_chances": 1},
        {"total_shots": 9, "shots_on_target": 3, "fouls": 15, "yellow_cards": 1,
         "ball_possession": 65, "expected_goals": 0.84, "big_chances": 2},
    ))
    assert out["shots_home"] == 19 and out["shots_away"] == 9
    assert out["shots_on_target_home"] == 7
    assert out["possession_home"] == 35
    assert out["expected_goals_home"] == 1.79
    assert out["big_chances_away"] == 2


def test_an_event_with_no_statistics_yields_nothing():
    """Bzzoiro publishes an event when it finishes and fills stats in later.

    An empty block means "not published yet", so it must produce no row at all -
    writing zeros would record a match in which nobody had a shot.
    """
    assert extract_stats(_payload({}, {})) == {}
    assert extract_stats({"event_id": 1, "stats": {}}) == {}
    assert extract_stats({}) == {}
    assert extract_stats(None) == {}


def test_structured_values_are_skipped_not_coerced():
    """Some statistics arrive as {"value","total","pct"} rather than a number.

    Writing `total` or `value` into a column meaning something else would be a
    plausible-looking wrong number, which is the hardest kind to notice.
    """
    out = extract_stats(_payload(
        {"crosses": {"value": 5, "total": 10, "pct": 50}, "yellow_cards": 3},
        {"crosses": {"value": 4, "total": 25, "pct": 16}, "yellow_cards": 1},
    ))
    assert out["yellow_cards_home"] == 3
    assert "crosses" not in str(out)


def test_total_shots_is_derived_when_the_provider_omits_it():
    """Lower-profile events carry the parts but not the total."""
    out = extract_stats(_payload(
        {"shots_on_target": 4, "shots_off_target": 4},
        {"shots_on_target": 6, "shots_off_target": 3},
    ))
    assert out["shots_home"] == 8
    assert out["shots_away"] == 9


def test_derived_total_never_overrides_a_reported_one():
    out = extract_stats(_payload(
        {"total_shots": 19, "shots_on_target": 7, "shots_off_target": 7},
        {"total_shots": 9, "shots_on_target": 3, "shots_off_target": 4},
    ))
    assert out["shots_home"] == 19, "the provider's own total wins"


def test_xg_is_read_from_the_nested_form_when_the_flat_key_is_absent():
    out = extract_stats(_payload(
        {"xg": {"actual": 1.79}, "yellow_cards": 1},
        {"xg": {"actual": 0.84}, "yellow_cards": 0},
    ))
    assert out["expected_goals_home"] == 1.79
    assert out["expected_goals_away"] == 0.84


def test_null_xg_does_not_become_zero():
    """{"xg": {"actual": null}} is "not measured", not "no chances created"."""
    out = extract_stats(_payload(
        {"xg": {"actual": None}, "yellow_cards": 1},
        {"xg": {"actual": None}, "yellow_cards": 0},
    ))
    assert "expected_goals_home" not in out


def test_a_wholly_empty_side_is_treated_as_unpublished():
    """One side with no block at all means a partial payload, not a real match.

    Half a match's statistics look complete once written - nothing downstream
    records that the away column was never reported - so the whole event is
    skipped and retried later instead.
    """
    assert extract_stats(_payload({"yellow_cards": 3, "total_shots": 12}, {})) == {}


def test_a_statistic_missing_from_one_side_records_null_not_zero():
    """Both sides published, but only one carried this key.

    The column must be NULL rather than 0: a model reading 0 fouls believes the
    away side committed none, which is a claim the data never made.
    """
    out = extract_stats(_payload(
        {"yellow_cards": 3, "fouls": 11},
        {"yellow_cards": 1},
    ))
    assert out["fouls_home"] == 11
    assert out["fouls_away"] is None
    assert out["yellow_cards_away"] == 1
