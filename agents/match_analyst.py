"""Match Analyst: read the stored match history and say what the scoreline hides.

The platform records a great deal about matches that have been played - 122,609
rows of shots, shots on target, fouls and cards, and 120,053 validated corner
readings - and until now every one of those rows was consumed only by the
trained models, as numbers in a feature vector. Nothing said anything about them
in words, so a fixture page could show a probability with no account of what the
two sides had actually been doing.

This agent gives that account. For each side it reads the last few matches and
reports measured per-match rates: shots created and conceded, how many were on
target, conversion, discipline, and corners won. Where team expected goals are
available it reports the gap between goals and xG, which is the one number that
says whether a scoring run is likely to continue.

Two things it does NOT do.

It never produces a probability. Every figure here is an average of things that
happened, and it is labelled as such. Per `agents/base.py` and CLAUDE.md, an
agent that invented a probability would be indistinguishable on the page from a
calibrated one, and this codebase has already paid for that mistake once.

It never reads a match on or after the fixture's own date. Everything is
strictly historical, the same rule `features/player_features.py` follows, for
the same reason: a "form" figure that includes the match being predicted is
describing the answer.

Costs no provider quota - every input is already on disk.
"""

import logging

from agents.base import Agent, AgentResult, Finding
from core.db import get_connection

logger = logging.getLogger(__name__)

# Matches per side in the form window. Six is roughly six weeks of league
# football: long enough that one blowout does not define the profile, short
# enough to still describe the current team rather than the season's average.
FORM_WINDOW = 6

# Below this, a per-match average is describing noise. Three matches of cards
# data can differ by a red card and swing the mean by 50%.
MIN_MATCHES_FOR_PROFILE = 3

# Applies to each statistic SEPARATELY, not just to the fixture as a whole.
# Coverage is uneven - match_stats comes almost entirely from football-data.co.uk
# and covers the major European divisions - so a side can have six matches on
# file with shots recorded for one of them. Reporting "14.0 shots" from a single
# match reads exactly like a six-match average and is the more misleading of the
# two, which is why a thin statistic is omitted rather than caveated.
MIN_RECORDED_FOR_RATE = 3

# Goals minus expected goals across the window, beyond which finishing is worth
# calling out. Under a goal and a half, the gap is ordinary variance.
XG_DELTA_NOTABLE = 1.5


def team_profile(conn, team_id: int, before_date: str, window: int = FORM_WINDOW) -> dict | None:
    """Per-match averages for one side over its last `window` finished matches.

    Home and away rows are read from different columns, so each statistic is
    selected by which side this team was - reading `shots_home` regardless
    would report the opponent's shots for every away fixture.
    """
    rows = conn.execute(
        """
        SELECT
            m.home_team_id = ? AS at_home,
            m.home_score, m.away_score,
            s.shots_home, s.shots_away,
            s.shots_on_target_home, s.shots_on_target_away,
            s.yellow_cards_home, s.yellow_cards_away,
            s.red_cards_home, s.red_cards_away,
            s.fouls_home, s.fouls_away,
            s.expected_goals_home, s.expected_goals_away,
            c.home_corners, c.away_corners
        FROM matches m
        LEFT JOIN match_stats s ON s.match_id = m.id
        LEFT JOIN corners c ON c.match_id = m.id AND c.is_validated = 1
        WHERE (m.home_team_id = ? OR m.away_team_id = ?)
          AND m.status = 'FINISHED'
          AND m.match_date < ?
          AND m.home_score IS NOT NULL
        ORDER BY m.match_date DESC
        LIMIT ?
        """,
        (team_id, team_id, team_id, before_date, window),
    ).fetchall()

    if len(rows) < MIN_MATCHES_FOR_PROFILE:
        return None

    def ours(row, home_col, away_col):
        return row[home_col] if row["at_home"] else row[away_col]

    def theirs(row, home_col, away_col):
        return row[away_col] if row["at_home"] else row[home_col]

    def mean(values):
        """Average of the values that exist - None means not recorded.

        Treating a missing statistic as zero would report a match in which
        nobody shot, which is a fact that never happened. A statistic recorded
        for two of six matches is averaged over those two and the count is
        reported alongside it.
        """
        present = [v for v in values if v is not None]
        return (sum(present) / len(present), len(present)) if present else (None, 0)

    def cards_in(row):
        """Yellows plus reds, or None when the match recorded neither."""
        yellow = ours(row, "yellow_cards_home", "yellow_cards_away")
        red = ours(row, "red_cards_home", "red_cards_away")
        if yellow is None and red is None:
            return None
        return (yellow or 0) + (red or 0)

    scored = [ours(r, "home_score", "away_score") for r in rows]
    conceded = [theirs(r, "home_score", "away_score") for r in rows]
    shots, n_shots = mean([ours(r, "shots_home", "shots_away") for r in rows])
    shots_against, _ = mean([theirs(r, "shots_home", "shots_away") for r in rows])
    on_target, n_sot = mean([ours(r, "shots_on_target_home", "shots_on_target_away") for r in rows])
    cards, n_cards = mean([cards_in(r) for r in rows])
    fouls, _ = mean([ours(r, "fouls_home", "fouls_away") for r in rows])
    corners, n_corners = mean([ours(r, "home_corners", "away_corners") for r in rows])

    # Goals per shot on target, over the matches that recorded BOTH. Dividing
    # every goal scored by only the shots we happen to have logged would invent
    # a conversion rate above 100% whenever the stats are patchy.
    paired = [(ours(r, "home_score", "away_score"),
               ours(r, "shots_on_target_home", "shots_on_target_away"))
              for r in rows
              if ours(r, "shots_on_target_home", "shots_on_target_away") is not None]
    sot_total = sum(sot for _, sot in paired)
    conversion = (sum(goals for goals, _ in paired) / sot_total) if sot_total else None

    # xG is summed only over matches that reported it, and compared against
    # goals from those SAME matches - otherwise the gap mixes six matches of
    # goals with two of xG and means nothing.
    with_xg = [r for r in rows if ours(r, "expected_goals_home", "expected_goals_away") is not None]
    xg_delta = None
    if with_xg:
        xg_total = sum(ours(r, "expected_goals_home", "expected_goals_away") for r in with_xg)
        goals_total = sum(ours(r, "home_score", "away_score") for r in with_xg)
        xg_delta = goals_total - xg_total

    return {
        "matches": len(rows),
        "goals_for": sum(scored) / len(rows),
        "goals_against": sum(conceded) / len(rows),
        "shots": shots, "shots_recorded": n_shots,
        "shots_against": shots_against,
        "on_target": on_target, "on_target_recorded": n_sot,
        "cards": cards, "cards_recorded": n_cards,
        "fouls": fouls,
        "corners": corners, "corners_recorded": n_corners,
        "xg_delta": xg_delta, "xg_matches": len(with_xg),
        # Goals per shot on target. The clearest single read on whether a side
        # is scoring because it is creating, or because it is finishing well -
        # and finishing regresses far faster than chance creation does.
        "conversion": conversion,
    }


def _describe(name: str, profile: dict) -> str:
    parts = [f"over {profile['matches']} matches: "
             f"{profile['goals_for']:.1f} scored, {profile['goals_against']:.1f} conceded per match"]

    if profile["shots"] is not None and profile["shots_recorded"] >= MIN_RECORDED_FOR_RATE:
        detail = (f"across the {profile['shots_recorded']} with shot data, "
                  f"{profile['shots']:.1f} shots")
        if profile["on_target"] is not None:
            detail += f" ({profile['on_target']:.1f} on target)"
        if profile["shots_against"] is not None:
            detail += f", facing {profile['shots_against']:.1f}"
        parts.append(detail)

        if profile["conversion"] is not None:
            parts.append(f"scoring {profile['conversion']:.2f} goals per shot on target")

    if profile["corners"] is not None and profile["corners_recorded"] >= MIN_RECORDED_FOR_RATE:
        parts.append(f"{profile['corners']:.1f} corners won")

    if profile["cards"] is not None and profile["cards_recorded"] >= MIN_RECORDED_FOR_RATE:
        card_text = f"{profile['cards']:.1f} cards"
        if profile["fouls"] is not None:
            card_text += f" from {profile['fouls']:.1f} fouls"
        parts.append(card_text)

    delta = profile["xg_delta"]
    if (delta is not None and abs(delta) >= XG_DELTA_NOTABLE
            and profile["xg_matches"] >= MIN_RECORDED_FOR_RATE):
        direction = ("scoring above the chances created, which historically regresses down"
                     if delta > 0 else
                     "creating more than it is scoring, which historically regresses up")
        parts.append(f"{delta:+.1f} against expected goals over "
                     f"{profile['xg_matches']} measured match(es) - {direction}")

    return f"{name} " + "; ".join(parts) + "."


class MatchAnalystAgent(Agent):
    name = "match_analyst"
    description = ("Reads both sides' stored match history - shots, corners, discipline and "
                   "expected goals - and reports measured per-match rates. Produces no "
                   "probability; the numbers on the page come from the trained models.")

    # Reads only stored rows, so there is nothing for the coordinator's budget
    # guard to block.
    requires_capabilities: tuple = ()

    def should_run(self, context: dict) -> bool:
        return bool(context.get("home_team_id") and context.get("away_team_id")
                    and context.get("match_date"))

    def run(self, context: dict) -> AgentResult:
        conn = context.get("conn") or get_connection()
        close_after = "conn" not in context
        try:
            findings = []
            for side, team_id, name in (
                ("home", context["home_team_id"], context.get("home_name", "Home")),
                ("away", context["away_team_id"], context.get("away_name", "Away")),
            ):
                profile = team_profile(conn, team_id, context["match_date"])
                if profile is None:
                    continue
                findings.append(Finding(
                    kind="team_form_analysis",
                    title=f"{name}: form over {profile['matches']} matches",
                    content=_describe(name, profile)
                            + "  [Measured averages of matches already played - not a forecast, "
                              "and not a probability.]",
                    source_provider="match_stats",
                    # Points at the stored evidence rather than a web page. This
                    # agent's source is the database, and claiming a URL it never
                    # fetched would break the provenance rule in base.py.
                    source_url=f"internal://match_stats/team/{team_id}",
                    # Confidence in the READING, driven by sample size. Never a
                    # probability that anything happens.
                    confidence=min(0.9, profile["matches"] / FORM_WINDOW * 0.9),
                ))

            if not findings:
                return self._skip(
                    f"neither side has {MIN_MATCHES_FOR_PROFILE}+ finished matches on file")

            return AgentResult(
                agent=self.name, ok=True,
                summary=f"form profile for {len(findings)} of 2 sides",
                findings=findings,
            )
        finally:
            if close_after:
                conn.close()


agent = MatchAnalystAgent()
