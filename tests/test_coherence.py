"""Locks in the two mathematical invariants that were violated live before
models/coherence.py existed: 1X2 summed to 1.492 on average (wrong for 767 of
767 matches), and the over/under ladder was non-increasing for only 45.5% of
matches - the other 54.5% claimed, for instance, that 6+ goals was MORE likely
than 3+ goals.
"""

import pytest

from models.coherence import (
    _pool_adjacent_violators,
    apply,
    enforce_ladder_monotonicity,
    normalize_exclusive_groups,
)


def test_pava_leaves_already_monotone_input_untouched():
    values = [0.9, 0.6, 0.3, 0.1]
    assert _pool_adjacent_violators(values) == pytest.approx(values)


def test_pava_fixes_strictly_increasing_input():
    # Worst case: exactly backwards. The closest non-increasing sequence to a
    # strictly increasing one is its mean, flat across the board.
    out = _pool_adjacent_violators([0.1, 0.3, 0.6, 0.9])
    assert out == pytest.approx([0.475] * 4)
    assert all(a >= b - 1e-9 for a, b in zip(out, out[1:]))


def test_pava_preserves_mean():
    """PAVA is a least-squares projection, so it must not shift total mass."""
    values = [0.2, 0.5, 0.4, 0.1]
    out = _pool_adjacent_violators(values)
    assert sum(out) == pytest.approx(sum(values))


def test_ladder_fixes_the_real_match_307_violation():
    """The exact numbers observed live for match 307 - increasing, impossible."""
    fixed = enforce_ladder_monotonicity(
        {"over_25": 0.52, "over_35": 0.54, "over_45": 0.58, "over_55": 0.65}
    )
    ladder = [fixed["over_25"], fixed["over_35"], fixed["over_45"], fixed["over_55"]]
    assert all(a >= b - 1e-9 for a, b in zip(ladder, ladder[1:]))


def test_ladder_skips_markets_that_are_absent():
    """A market gated below min samples is missing entirely - it must stay
    missing, not be invented to fill the ladder."""
    fixed = enforce_ladder_monotonicity({"over_25": 0.3, "over_55": 0.9})
    assert set(fixed) == {"over_25", "over_55"}
    assert fixed["over_25"] >= fixed["over_55"] - 1e-9


def test_ladder_noop_with_fewer_than_two_present():
    assert enforce_ladder_monotonicity({"over_25": 0.42}) == {"over_25": 0.42}


def test_corners_and_team_ladders_are_enforced_too():
    fixed = apply({
        "corners_95": 0.35, "corners_105": 0.35, "corners_125": 0.41,
        "corners_135": 0.45, "corners_145": 0.43,
        "team_5plus": 0.10, "team_7plus": 0.30, "team_10plus": 0.50,
    })
    corners = [fixed[f"corners_{k}"] for k in ("95", "105", "125", "135", "145")]
    teams = [fixed[f"team_{k}plus"] for k in ("5", "7", "10")]
    assert all(a >= b - 1e-9 for a, b in zip(corners, corners[1:]))
    assert all(a >= b - 1e-9 for a, b in zip(teams, teams[1:]))


def test_1x2_normalizes_to_one():
    # Real shape observed live: 0.49 + 0.49 + 0.52 = 1.50
    fixed = normalize_exclusive_groups({"home_win": 0.49, "draw": 0.49, "away_win": 0.52})
    assert sum(fixed[m] for m in ("home_win", "draw", "away_win")) == pytest.approx(1.0)


def test_1x2_normalization_preserves_relative_order():
    fixed = normalize_exclusive_groups({"home_win": 0.94, "draw": 0.35, "away_win": 0.04})
    assert fixed["home_win"] > fixed["draw"] > fixed["away_win"]
    assert sum(fixed[m] for m in ("home_win", "draw", "away_win")) == pytest.approx(1.0)


def test_partial_1x2_is_left_alone():
    """Renormalizing an incomplete group would inflate whichever legs exist
    into a fake certainty."""
    original = {"home_win": 0.3, "draw": 0.3}
    assert normalize_exclusive_groups(original) == original


def test_all_zero_1x2_falls_back_to_uniform_not_division_by_zero():
    fixed = normalize_exclusive_groups({"home_win": 0.0, "draw": 0.0, "away_win": 0.0})
    assert sum(fixed[m] for m in ("home_win", "draw", "away_win")) == pytest.approx(1.0)
    assert fixed["home_win"] == pytest.approx(1 / 3)


def test_apply_enforces_both_invariants_together():
    fixed = apply({
        "over_25": 0.52, "over_35": 0.54, "over_45": 0.58, "over_55": 0.65,
        "home_win": 0.49, "draw": 0.49, "away_win": 0.52,
    })
    ladder = [fixed["over_25"], fixed["over_35"], fixed["over_45"], fixed["over_55"]]
    assert all(a >= b - 1e-9 for a, b in zip(ladder, ladder[1:]))
    assert sum(fixed[m] for m in ("home_win", "draw", "away_win")) == pytest.approx(1.0)


def test_apply_never_leaves_a_probability_outside_zero_one():
    fixed = apply({
        "over_25": 0.1, "over_35": 0.99, "over_45": 0.2, "over_55": 0.8,
        "home_win": 0.9, "draw": 0.9, "away_win": 0.9,
    })
    assert all(0.0 <= v <= 1.0 for v in fixed.values())


def test_apply_does_not_mutate_its_input():
    original = {"over_25": 0.1, "over_35": 0.9}
    snapshot = dict(original)
    apply(original)
    assert original == snapshot
