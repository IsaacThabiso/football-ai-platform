"""Cross-market consistency enforcement, applied to a match's full market dict
just before predictions are written.

Every market is trained as an independent binary classifier, which is fine for
fitting but means nothing stops them contradicting each other. Measured on the
live database before this module existed:

  * 1X2 summed to 1.492 on average and was wrong for 767 of 767 matches -
    home/draw/away are mutually exclusive and exhaustive, so they must sum to 1.
  * The over/under ladder was non-monotonic for 418 of 767 matches (54.5%).
    Match 307 read P(o2.5)=0.52, P(o3.5)=0.54, P(o4.5)=0.58, P(o5.5)=0.65 -
    increasing, which is impossible: "6+ goals" is a strict subset of "3+ goals",
    so its probability can never be higher.

Rather than couple the models (which would mean one multinomial model per
family and a much bigger rewrite), this corrects their *output*. Both
corrections are the minimal ones that restore validity:

  * Ladders are projected onto the monotone cone by pool-adjacent-violators,
    which is the least-squares-closest non-increasing sequence to the input.
  * 1X2 is renormalized to sum to exactly 1, preserving relative weights.

Deliberately does NOT invent values for missing markets - a market absent from
the dict (untrained, or gated below min samples) stays absent.
"""

import logging

logger = logging.getLogger(__name__)

# Each tuple is ordered most-likely to least-likely: every later event is a
# strict subset of every earlier one, so probability must be non-increasing
# left to right.
LADDERS: tuple[tuple[str, ...], ...] = (
    ("over_25", "over_35", "over_45", "over_55", "combined_7plus", "combined_10plus"),
    ("corners_95", "corners_105", "corners_125", "corners_135", "corners_145"),
    ("team_5plus", "team_7plus", "team_10plus"),
    ("cards_25", "cards_35", "cards_45"),
    # `red_card` is NOT here. A sending-off is a different event, not a higher
    # rung on the yellow-card line, and forcing it below cards_45 would be
    # arithmetic nonsense.
    ("fh_over_05", "fh_over_15"),
    ("sh_over_05", "sh_over_15"),
)

# Mutually exclusive and exhaustive - exactly one occurs, so these sum to 1.
EXCLUSIVE_GROUPS: tuple[tuple[str, ...], ...] = (
    ("home_win", "draw", "away_win"),
)

# (market, the market it is the exact complement of). Each double chance is
# "everything except one 1X2 outcome", so P(1X) = 1 - P(away_win) exactly.
#
# These are trained independently rather than derived, which is deliberate - a
# directly trained model gets its own calibration instead of inheriting the
# error of another. But independent training means nothing forces them to agree,
# and a page showing "Home or Draw 70%" beside "Away Win 45%" is the same class
# of visible nonsense as 1X2 summing to 1.492.
COMPLEMENTS: tuple[tuple[str, str], ...] = (
    ("dc_home_or_draw", "away_win"),
    ("dc_away_or_draw", "home_win"),
    ("dc_home_or_away", "draw"),
)


def _pool_adjacent_violators(values: list[float]) -> list[float]:
    """Closest non-increasing sequence to `values` in least squares (PAVA).

    Repeatedly averages any adjacent pair that increases, carrying block
    weights so a merged block keeps representing all its original members.
    """
    # Each block is [sum, count]; the block's value is sum/count.
    blocks: list[list[float]] = []
    for v in values:
        blocks.append([v, 1.0])
        # Merge backwards while the previous block is LOWER than this one,
        # which is the violation for a non-increasing sequence.
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] < blocks[-1][0] / blocks[-1][1]:
            s, c = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += c

    out: list[float] = []
    for total, count in blocks:
        out.extend([total / count] * int(count))
    return out


def enforce_ladder_monotonicity(probs: dict[str, float]) -> dict[str, float]:
    """Make each configured ladder non-increasing. Only markets actually
    present in `probs` participate - gaps are skipped, not filled."""
    out = dict(probs)
    for ladder in LADDERS:
        present = [m for m in ladder if m in out and out[m] is not None]
        if len(present) < 2:
            continue
        original = [float(out[m]) for m in present]
        corrected = _pool_adjacent_violators(original)
        if any(abs(a - b) > 1e-9 for a, b in zip(original, corrected)):
            logger.debug(f"coherence: ladder {present} {original} -> {corrected}")
        for market, value in zip(present, corrected):
            out[market] = value
    return out


def normalize_exclusive_groups(probs: dict[str, float]) -> dict[str, float]:
    """Renormalize each mutually-exclusive group to sum to 1, keeping relative
    weights. A group is only touched when every one of its members is present -
    renormalizing a partial 1X2 would silently inflate whichever legs exist."""
    out = dict(probs)
    for group in EXCLUSIVE_GROUPS:
        if not all(m in out and out[m] is not None for m in group):
            continue
        values = [max(float(out[m]), 0.0) for m in group]
        total = sum(values)
        if total <= 0:
            # Degenerate (every leg zero) - fall back to a uniform split rather
            # than dividing by zero or leaving an all-zero group on the page.
            out.update({m: 1.0 / len(group) for m in group})
            continue
        for market, value in zip(group, values):
            out[market] = value / total
    return out


def enforce_complements(probs: dict[str, float]) -> dict[str, float]:
    """Make each double chance the exact complement of its 1X2 outcome.

    The 1X2 leg is authoritative because it has just been renormalized to sum to
    1 with its two siblings, so it carries three markets' worth of agreement.
    The double chance is a single independent estimate, so it yields.

    Only applied when the 1X2 leg is present - a double chance predicted for a
    match with no 1X2 model keeps its own value rather than being blanked.
    """
    out = dict(probs)
    for market, opposite in COMPLEMENTS:
        if market not in out or out[market] is None:
            continue
        if opposite not in out or out[opposite] is None:
            continue
        out[market] = min(max(1.0 - float(out[opposite]), 0.0), 1.0)
    return out


def apply(probs: dict[str, float]) -> dict[str, float]:
    """Full coherence pass for one match's markets.

    Ladders, then exclusive groups, then complements. Order matters: each step
    is a harder constraint than the last, and complements read the 1X2 legs, so
    they must run after those legs have been normalized rather than before.
    """
    return enforce_complements(normalize_exclusive_groups(enforce_ladder_monotonicity(probs)))
