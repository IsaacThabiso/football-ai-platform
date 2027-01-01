"""Player Intelligence: who is available, and how much they matter.

Retrieves injuries and suspensions from API-Football, falls back to search when
that quota is spent, and weighs each absence against what the player actually
contributes - because "three players out" means nothing until you know whether
they are the top scorer or the third-choice full-back.

The weighing half only became possible with the Kaggle import. Before it,
player_season_stats held 181 rows across 857 players, so an absence could not be
sized. appearances.csv brings per-match minutes and goals for tens of thousands
of players, which turns "is injured" into "is injured, and was playing 78% of
minutes and scoring every other match".

Availability is a fact and influence is a measured rate. Neither is a
probability, and this agent does not produce one.
"""

import logging
import re

from agents.base import Agent, AgentResult, Finding
from core.db import get_connection
from core.orchestrator import call
from ingestion.research_ingestion import _search_snippets

logger = logging.getLogger(__name__)

# A season's worth of pitch time below which a per-90 rate is noise. Same floor
# the two player ingestion paths already use, so an absence is never sized from
# a couple of substitute appearances.
MIN_MINUTES_FOR_RATE = 270

# Words that mark a player as unavailable rather than merely mentioned. Kept
# narrow: "returns from injury" must not read as an absence, which is why
# `returns?`/`fit again` are checked first and win.
_AVAILABLE_AGAIN = re.compile(
    r"\b(returns?|returned|back in training|fit again|available again|cleared to play)\b", re.I)
_UNAVAILABLE = re.compile(
    r"\b(injur\w+|out for|ruled out|sidelined|suspend\w+|doubtful|will miss|misses)\b", re.I)


def squad_influence(conn, team_id: int, limit: int = 30) -> list[dict]:
    """Players ranked by measured contribution per 90 minutes."""
    rows = conn.execute(
        """
        SELECT p.id, p.name, p.position,
               SUM(COALESCE(s.goals, 0))   AS goals,
               SUM(COALESCE(s.assists, 0)) AS assists,
               SUM(COALESCE(s.minutes_played, 0)) AS minutes,
               SUM(COALESCE(s.played_matches, 0)) AS matches
        FROM players p JOIN player_season_stats s ON s.player_id = p.id
        WHERE p.team_id = ?
        GROUP BY p.id
        HAVING minutes >= ?
        ORDER BY (SUM(COALESCE(s.goals,0)) + SUM(COALESCE(s.assists,0))) * 90.0
                 / NULLIF(SUM(COALESCE(s.minutes_played,0)), 0) DESC
        LIMIT ?
        """,
        (team_id, MIN_MINUTES_FOR_RATE, limit),
    ).fetchall()
    out = []
    for row in rows:
        minutes = row["minutes"] or 0
        if minutes <= 0:
            continue
        out.append({
            "player_id": row["id"], "name": row["name"], "position": row["position"],
            "goals": row["goals"], "assists": row["assists"], "minutes": minutes,
            "goal_involvements_per_90": round((row["goals"] + row["assists"]) * 90.0 / minutes, 3),
            # A rough share of available pitch time - how much of the side this
            # player normally is, which is what makes an absence matter.
            "minutes_share": round(min(minutes / max(row["matches"] * 90.0, 1.0), 1.0), 2),
        })
    return out


def _mentions_absence(text: str, player_name: str) -> bool:
    """True only if the text says this player is OUT, not merely names them."""
    surname = player_name.split()[-1]
    if len(surname) < 4:
        return False
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if surname.lower() not in sentence.lower():
            continue
        if _AVAILABLE_AGAIN.search(sentence):
            return False
        if _UNAVAILABLE.search(sentence):
            return True
    return False


class PlayerAgent(Agent):
    name = "player_intel"
    description = "Availability of the players who actually matter, weighted by measured output."
    requires_capabilities = ("injuries",)

    def should_run(self, context: dict) -> bool:
        if not (context.get("home_team_id") and context.get("away_team_id")):
            return False
        return self.name not in (context.get("fresh_kinds") or set())

    def _retrieve_injuries(self, team_id: int, season: str | None) -> tuple[list[str], str]:
        """(player names reported out, how). Provider first, search second."""
        result = call("injuries", team_id=str(team_id), season=season or "")
        if result.ok and result.data:
            names = []
            for entry in result.data:
                player = (entry or {}).get("player") or {}
                name = player.get("name")
                if name:
                    names.append(name)
            if names:
                return names, "provider"
            return [], "provider_empty"
        return [], "unavailable"

    def run(self, context: dict) -> AgentResult:
        home_id, away_id = context.get("home_team_id"), context.get("away_team_id")
        if not home_id or not away_id:
            return self._skip("missing team ids")

        conn = get_connection()
        try:
            squads = {side: squad_influence(conn, tid)
                      for side, tid in (("home", home_id), ("away", away_id))}
        finally:
            conn.close()

        if not squads["home"] and not squads["away"]:
            return AgentResult(
                agent=self.name, ok=False,
                reason="no player minutes held for either side - cannot size an absence",
            )

        findings: list[Finding] = []
        retrieval: dict[str, str] = {}
        for side, team_id in (("home", home_id), ("away", away_id)):
            key_players = squads[side]
            if not key_players:
                continue
            # Network call with no DB connection open - holding a write
            # transaction across a request is what produced "database is locked"
            # five separate times in this codebase.
            reported_out, how = self._retrieve_injuries(team_id, context.get("season"))
            retrieval[side] = how

            if how == "unavailable":
                team_name = context.get(f"{side}_name") or ""
                snippets = _search_snippets(f"{team_name} injury news team news")
                if snippets:
                    blob = " ".join(f"{s.get('title','')} {s.get('content','')}" for s in snippets)
                    reported_out = [p["name"] for p in key_players
                                    if _mentions_absence(blob, p["name"])]
                    retrieval[side] = "search" if reported_out else "search_empty"

            by_name = {p["name"].lower(): p for p in key_players}
            absent = []
            for name in reported_out:
                match = by_name.get(name.lower())
                if match is None:
                    # Named as out but not among the players we can size - real
                    # and worth noting, but it cannot be weighted.
                    absent.append({"name": name, "goal_involvements_per_90": None})
                else:
                    absent.append(match)
            if not absent:
                continue

            sized = [a for a in absent if a.get("goal_involvements_per_90") is not None]
            lost = sum(a["goal_involvements_per_90"] for a in sized)
            names = ", ".join(a["name"] for a in absent[:6])
            detail = (f"{len(absent)} unavailable: {names}."
                      f" Combined {lost:.2f} goal involvements per 90 among those we can measure"
                      if sized else f"{len(absent)} unavailable: {names}. None of them have enough"
                                    " recorded minutes to size the loss.")
            findings.append(Finding(
                kind=self.name,
                title=f"{context.get(f'{side}_name') or side}: {len(absent)} out",
                content=detail,
                source_provider=f"player:{retrieval.get(side)}",
                # How much of the squad we could actually measure, not a
                # probability of anything.
                confidence=round(len(sized) / len(absent), 2) if absent else 0.0,
            ))

        if not findings:
            return AgentResult(
                agent=self.name, ok=False,
                reason="no absences reported for either side",
                data={"retrieval": retrieval,
                      "squad_sized": {k: len(v) for k, v in squads.items()}},
            )
        return AgentResult(
            agent=self.name, ok=True,
            summary="; ".join(f.title for f in findings),
            findings=findings,
            data={"retrieval": retrieval, "squad_sized": {k: len(v) for k, v in squads.items()}},
        )


agent = PlayerAgent()
