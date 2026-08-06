"""Goal Volume: how many goals, at the match level and the player level.

The other two agents answer different questions. `match_analyst` reports what
both sides have been doing; `goalscorer_analyst` reports whether a given player
is in form and playing. Neither says how many goals the fixture is likely to
hold, or which player could score more than one - and those are the questions
the over/under ladder and the brace markets are actually about.

Two things it does.

**Match volume.** Expected goals for the fixture, built from each side's
measured scoring and conceding rates and the league's own environment. Lower
divisions and youth competitions are structurally higher-scoring, and a number
that ignores that is wrong in a direction that never corrects itself.

**Player volume.** Which candidates carry a realistic brace or hat-trick. The
Poisson model already produces these - P(X >= 2) and P(X >= 3) off the same
lambda as the anytime market - so the agent's job is to say which are worth
looking at rather than to compute anything new.

It produces no probability of its own. The match figure is an expected COUNT
built from measured averages, and it is labelled as such; the player
percentages are the model's. Per `agents/base.py`, an agent that invented a
probability would be indistinguishable on the page from a calibrated one.

Costs no provider quota - every input is already on disk.
"""

import logging

from agents.base import Agent, AgentResult, Finding
from core.db import get_connection

logger = logging.getLogger(__name__)

# Matches per side used for the scoring and conceding rates. Same window as
# agents/match_analyst.py, so the two agents never quote different form.
FORM_WINDOW = 6

# Below this, an average is describing noise rather than a team.
MIN_MATCHES = 3

# A brace probability worth naming. Below it the player is a longshot and
# listing him is noise dressed as insight - at a lambda of 0.35, P(2+) is 4.9%.
NOTABLE_2PLUS = 0.08

# A hat-trick worth naming at all. Rare by construction: even a lambda of 0.8 -
# a leading striker in a good matchup - gives 4.7%.
NOTABLE_3PLUS = 0.03

# Candidates examined per fixture.
TOP_CANDIDATES = 8


def _side_rates(conn, team_id: int, before_date: str, window: int = FORM_WINDOW):
    """(scored per match, conceded per match) over recent finished matches.

    Strictly before `before_date`, like everything else that feeds a fixture -
    a rate including the match being predicted is describing the answer.
    """
    rows = conn.execute(
        """
        SELECT m.home_team_id = ? AS at_home, m.home_score, m.away_score
        FROM matches m
        WHERE (m.home_team_id = ? OR m.away_team_id = ?)
          AND m.status = 'FINISHED' AND m.match_date < ? AND m.home_score IS NOT NULL
        ORDER BY m.match_date DESC LIMIT ?
        """,
        (team_id, team_id, team_id, before_date, window),
    ).fetchall()
    if len(rows) < MIN_MATCHES:
        return None, None, 0
    scored = [r["home_score"] if r["at_home"] else r["away_score"] for r in rows]
    conceded = [r["away_score"] if r["at_home"] else r["home_score"] for r in rows]
    return sum(scored) / len(rows), sum(conceded) / len(rows), len(rows)


def expected_match_goals(conn, home_team_id: int, away_team_id: int,
                         league_id: int | None, before_date: str) -> dict | None:
    """Expected total goals, and the halves it is built from.

    Each side's expectation pairs its own attack with the opponent's defence -
    the average of "how many this team scores" and "how many that team concedes"
    - which is the standard construction and is symmetric, so it cannot
    disagree with itself depending on which team is called home.
    """
    home_for, home_against, home_n = _side_rates(conn, home_team_id, before_date)
    away_for, away_against, away_n = _side_rates(conn, away_team_id, before_date)
    if home_for is None or away_for is None:
        return None

    from features.team_features import _league_environment_rates
    environment = _league_environment_rates(conn, league_id, before_date)
    league_goals = (environment.get("league_avg_goals_conceded") or 1.4) * 2

    home_expected = (home_for + away_against) / 2
    away_expected = (away_for + home_against) / 2
    total = home_expected + away_expected

    return {
        "home_expected": home_expected,
        "away_expected": away_expected,
        "total": total,
        "league_typical": league_goals,
        "matches_used": min(home_n, away_n),
        # Against the league's own environment, not against a global average.
        # A 3.1-goal expectation is unremarkable in a division that averages 3.2
        # and notable in one that averages 2.4.
        "vs_league": total - league_goals,
    }


def multi_goal_candidates(conn, match_id: int, limit: int = TOP_CANDIDATES) -> list[dict]:
    """Candidates with a brace or hat-trick worth mentioning.

    Read from player_goal_predictions rather than recomputed: the page and the
    agent must quote the same number, and the stored row is the one that will
    be graded.
    """
    rows = conn.execute(
        """
        SELECT p.name, t.name AS team_name, pgp.probability_score,
               pgp.probability_2plus, pgp.probability_3plus, pgp.probability_4plus
        FROM player_goal_predictions pgp
        JOIN players p ON p.id = pgp.player_id
        JOIN teams t ON t.id = pgp.team_id
        WHERE pgp.match_id = ? AND pgp.probability_2plus IS NOT NULL
        ORDER BY pgp.probability_2plus DESC LIMIT ?
        """,
        (match_id, limit),
    ).fetchall()
    return [dict(r) for r in rows if (r["probability_2plus"] or 0) >= NOTABLE_2PLUS]


class GoalVolumeAgent(Agent):
    name = "goal_volume_analyst"
    description = ("Says how many goals a fixture is likely to hold, measured against its own "
                   "league's environment, and which players carry a realistic brace or "
                   "hat-trick. Produces no probability of its own.")

    requires_capabilities: tuple = ()

    def should_run(self, context: dict) -> bool:
        return bool(context.get("home_team_id") and context.get("away_team_id")
                    and context.get("match_date"))

    def run(self, context: dict) -> AgentResult:
        conn = context.get("conn") or get_connection()
        close_after = "conn" not in context
        try:
            findings = []

            volume = expected_match_goals(
                conn, context["home_team_id"], context["away_team_id"],
                context.get("league_id"), context["match_date"])
            if volume is not None:
                comparison = ("above" if volume["vs_league"] > 0.3 else
                              "below" if volume["vs_league"] < -0.3 else "in line with")
                findings.append(Finding(
                    kind="goal_volume",
                    title=f"Expected goals: {volume['total']:.1f}",
                    content=(
                        f"{volume['total']:.1f} goals expected "
                        f"({context.get('home_name', 'home')} {volume['home_expected']:.1f}, "
                        f"{context.get('away_name', 'away')} {volume['away_expected']:.1f}), "
                        f"{comparison} this league's typical {volume['league_typical']:.1f}. "
                        f"Built from each side's last {volume['matches_used']} matches, pairing "
                        f"one team's scoring with the other's conceding. "
                        "An expected COUNT from measured averages - not a probability, and not "
                        "the over/under model's number."
                    ),
                    source_provider="matches",
                    source_url=f"internal://goal_volume/match/{context['match_id']}",
                    confidence=min(0.9, volume["matches_used"] / FORM_WINDOW * 0.9),
                ))

            for c in multi_goal_candidates(conn, context["match_id"]):
                detail = f"{c['probability_2plus'] * 100:.0f}% to score twice"
                if (c["probability_3plus"] or 0) >= NOTABLE_3PLUS:
                    detail += f", {c['probability_3plus'] * 100:.0f}% for a hat-trick"
                findings.append(Finding(
                    kind="multi_goal",
                    title=f"{c['name']} ({c['team_name']}): {detail}",
                    content=(
                        f"{c['name']} - {c['probability_score'] * 100:.0f}% to score, "
                        f"{c['probability_2plus'] * 100:.0f}% for 2+, "
                        f"{(c['probability_3plus'] or 0) * 100:.1f}% for 3+, "
                        f"{(c['probability_4plus'] or 0) * 100:.2f}% for 4+. "
                        "Poisson off the same rate as the anytime market, which assumes goals "
                        "arrive independently - real multi-goal games do not, so these are a "
                        "floor rather than a point estimate."
                    ),
                    source_provider="player_goal_predictions",
                    source_url=f"internal://goal_volume/match/{context['match_id']}/multi",
                    confidence=0.6,
                ))

            if not findings:
                return self._skip("neither side has enough finished matches, and no candidate "
                                  "has a notable multi-goal chance")

            return AgentResult(
                agent=self.name, ok=True,
                summary=(f"{volume['total']:.1f} expected goals" if volume else "no volume estimate")
                        + f", {len(findings) - (1 if volume else 0)} multi-goal candidate(s)",
                findings=findings,
            )
        finally:
            if close_after:
                conn.close()


agent = GoalVolumeAgent()
