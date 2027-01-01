"""Goalscorer Analyst: reads the per-match scoring history and says what the
rate alone cannot.

The Poisson model in `models/goalscorer_model.py` turns a goals-per-90 rate into
P(scores). That rate is a single number covering a player's whole recorded
history, so two strikers can share it while being in completely different
states: one has scored in three of his last four, the other has not started
since March. `player_match_stats` now carries goals, minutes and shot detail per
appearance, which makes that difference visible for the first time.

This agent reports the difference. It does NOT produce a probability - the
number on the page is the model's, and per `agents/base.py` an agent that
invented one would be indistinguishable from a measured one on the page. What it
adds is form, role and finishing context, each computed from stored rows and
each attributable to them.

Costs no provider quota: every input is already on disk.
"""

import logging

from agents.base import Agent, AgentResult, Finding
from core.db import get_connection

logger = logging.getLogger(__name__)

# Appearances the form window looks back over. Five is roughly a month of
# fixtures - long enough that one blank match does not flip the verdict, short
# enough to still be "recent" rather than a second season average.
FORM_WINDOW = 5

# Appearances required before form is reported at all. Below this, "scored in 1
# of 2" is a coin flip being described as a trend.
MIN_APPEARANCES_FOR_FORM = 4

# Goals minus expected goals, over the form window, beyond which finishing is
# called out as unusual. Under 1.0 the gap is ordinary variance in a handful of
# matches and saying anything about it would be reading noise.
XG_DELTA_NOTABLE = 1.0

# Share of 90 minutes that separates a starter from a substitute. A rate per 90
# is a poor guide to a player who only ever gets 15 of them.
STARTER_MINUTES_SHARE = 0.7

# How many players per fixture are worth describing. The page shows the top 3.
TOP_CANDIDATES = 6


def recent_form(conn, player_id: int, before_date: str, window: int = FORM_WINDOW) -> dict | None:
    """Per-appearance record over the last `window` matches before `before_date`.

    Strictly historical, like everything in `features/player_features.py`: a
    form figure that included the match being predicted would be describing the
    answer rather than forecasting it.
    """
    rows = conn.execute(
        """
        SELECT pms.goals, pms.minutes_played, pms.expected_goals, pms.shots_on_target,
               pms.big_chance_missed, m.match_date
        FROM player_match_stats pms
        JOIN matches m ON m.id = pms.match_id
        WHERE pms.player_id = ? AND m.match_date < ? AND pms.minutes_played IS NOT NULL
        ORDER BY m.match_date DESC
        LIMIT ?
        """,
        (player_id, before_date, window),
    ).fetchall()
    if len(rows) < MIN_APPEARANCES_FOR_FORM:
        return None

    goals = sum(r["goals"] or 0 for r in rows)
    minutes = sum(r["minutes_played"] or 0 for r in rows)
    scored_in = sum(1 for r in rows if (r["goals"] or 0) > 0)
    sot = sum(r["shots_on_target"] or 0 for r in rows)
    missed = sum(r["big_chance_missed"] or 0 for r in rows)

    # xG is only summed over appearances that actually reported it, so a
    # provider gap reads as "unknown" rather than as zero chances created.
    with_xg = [r for r in rows if r["expected_goals"] is not None]
    xg = sum(r["expected_goals"] for r in with_xg) if with_xg else None
    xg_goals = sum(r["goals"] or 0 for r in with_xg) if with_xg else None

    return {
        "appearances": len(rows),
        "goals": goals,
        "minutes": minutes,
        "scored_in": scored_in,
        "shots_on_target": sot,
        "big_chances_missed": missed,
        "avg_minutes": minutes / len(rows),
        "expected_goals": xg,
        # Positive means he has scored more than the chances warranted, which
        # historically regresses down; negative means the chances are being
        # created and not taken, which regresses up. Only comparable against
        # goals from the SAME appearances that reported xG.
        "xg_delta": (xg_goals - xg) if xg is not None else None,
    }


def _verdict(form: dict) -> tuple[str, str]:
    """A short label and the sentence behind it. Qualitative by design."""
    starter = form["avg_minutes"] >= STARTER_MINUTES_SHARE * 90
    parts = []

    if form["scored_in"] >= 3:
        label = "in form"
        parts.append(f"scored in {form['scored_in']} of his last {form['appearances']}")
    elif form["goals"] == 0:
        label = "not scoring"
        parts.append(f"no goals in {form['appearances']} appearances")
    else:
        label = "occasional"
        parts.append(f"{form['goals']} in his last {form['appearances']}")

    parts.append("starting" if starter else
                 f"averaging only {form['avg_minutes']:.0f} minutes")

    delta = form["xg_delta"]
    if delta is not None and abs(delta) >= XG_DELTA_NOTABLE:
        if delta > 0:
            parts.append(f"{delta:+.1f} above expected goals, which tends to regress down")
        else:
            parts.append(f"{delta:+.1f} against expected goals - getting chances without taking them")

    if form["big_chances_missed"] >= 2:
        parts.append(f"{form['big_chances_missed']} big chances missed")

    return label, ", ".join(parts)


class GoalscorerAgent(Agent):
    name = "goalscorer_analyst"
    description = ("Reads each candidate's per-match scoring history - form, minutes, xG "
                   "over/under-performance - and explains what the season rate hides. "
                   "Never produces a probability; the number comes from the Poisson model.")

    # Needs no provider: everything is already stored. Declared empty so the
    # coordinator's budget guard never blocks it - there is nothing to spend.
    requires_capabilities: tuple = ()

    def should_run(self, context: dict) -> bool:
        return bool(context.get("match_id")) and bool(context.get("match_date"))

    def run(self, context: dict) -> AgentResult:
        conn = context.get("conn") or get_connection()
        close_after = "conn" not in context
        try:
            candidates = conn.execute(
                """
                SELECT pgp.player_id, p.name, t.name AS team_name, pgp.probability_score
                FROM player_goal_predictions pgp
                JOIN players p ON p.id = pgp.player_id
                JOIN teams t ON t.id = pgp.team_id
                WHERE pgp.match_id = ?
                ORDER BY pgp.rank_in_match ASC
                LIMIT ?
                """,
                (context["match_id"], TOP_CANDIDATES),
            ).fetchall()

            if not candidates:
                return self._skip("no goalscorer candidates for this fixture yet")

            findings = []
            for c in candidates:
                form = recent_form(conn, c["player_id"], context["match_date"])
                if form is None:
                    continue
                label, detail = _verdict(form)
                findings.append(Finding(
                    kind="goalscorer_form",
                    title=f"{c['name']} ({c['team_name']}): {label}",
                    content=(
                        f"{detail}. Over those {form['appearances']} appearances: "
                        f"{form['goals']} goals in {form['minutes']} minutes, "
                        f"{form['shots_on_target']} shots on target"
                        + (f", {form['expected_goals']:.2f} xG" if form["expected_goals"] is not None else "")
                        + f". Model probability {c['probability_score'] * 100:.0f}% "
                        f"(Poisson, from the goals-per-90 rate - not this agent)."
                    ),
                    source_provider="player_match_stats",
                    # Points at the stored evidence rather than a web page: this
                    # agent's source is the database, and claiming a URL it never
                    # fetched would break the provenance rule in base.py.
                    source_url=f"internal://player_match_stats/player/{c['player_id']}",
                    # Confidence in the FORM READING, driven by sample size - not
                    # a probability that the player scores. Capped below 1.0
                    # because five matches is never certainty.
                    confidence=min(0.9, form["appearances"] / FORM_WINDOW * 0.9),
                ))

            if not findings:
                return self._skip(
                    f"no candidate has {MIN_APPEARANCES_FOR_FORM}+ recorded appearances yet")

            return AgentResult(
                agent=self.name, ok=True,
                summary=f"form read for {len(findings)} of {len(candidates)} candidates",
                findings=findings,
            )
        finally:
            if close_after:
                conn.close()


agent = GoalscorerAgent()
