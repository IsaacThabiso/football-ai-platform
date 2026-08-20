"""Squad Reconciler: who is at which club, kept current.

The goalscorer page was offering Harry Kane as a Tottenham candidate while he
played for Bayern. Not because anything failed loudly - because a transfer had
no way to be represented. squads_ingestion looked a player up by (team_id,
normalized_name), so a man at a new club could never match his own row, and the
only thing the database could do with a move was record a second person.

This agent closes that loop against the squad feeds the platform already pays
for. It does NOT depend on a transfers endpoint: `transfers` is declared by one
provider (api_football, whose data endpoints have been returning 403), while
`squads` is served by three configured providers including bzzoiro with eight
keys. Squad membership is the better signal anyway - a transfer IS a player
leaving one squad and appearing in another, and that is observable from the
rosters without asking anyone for a transfer feed.

WHAT IT DOES NOT DO. It never merges two player rows. Deciding that two careers
are one is destructive, irreversible and needs a human - which is why
scripts/merge_duplicate_players.py sits behind an explicit --apply and refuses
the ambiguous cases. Same split as the model auditor and the duplicate guard:
compute every run, act only where the evidence is unambiguous, and escalate the
rest. Here the only automatic action is following a squad sheet, which the
trust rule in ingestion/player_identity.py already bounds.

It produces no probability - it records where people are, and the goalscorer
model does the arithmetic. See agents/base.py.
"""

import logging

from agents.base import Agent, AgentResult, Finding
from core.db import get_connection
from core.orchestrator import call_specific
from ingestion.player_identity import upsert_player

logger = logging.getLogger(__name__)

# Teams to reconcile per run, most imminent fixture first. Bounded because this
# spends provider quota per team and the whole point of a scheduled agent is
# that it comes back - a pass that tried to sweep every club would exhaust a
# daily allowance on clubs that are not playing this week.
MAX_TEAMS_PER_RUN = 25

# Squad providers in the order they are worth asking. bzzoiro first: eight keys
# and no stated per-day limit, against api_football's 100/day across four.
SQUAD_PROVIDERS = ("bzzoiro", "api_football", "thesportsdb")


def teams_with_upcoming_fixtures(conn, limit: int = MAX_TEAMS_PER_RUN) -> list[dict]:
    """Clubs playing soonest, since those are the squads a prediction needs."""
    rows = conn.execute(
        """
        SELECT team_id, name, min(match_date) AS next_match FROM (
            SELECT home_team_id AS team_id, match_date FROM matches
            WHERE status='SCHEDULED' AND date(match_date) >= date('now')
            UNION ALL
            SELECT away_team_id AS team_id, match_date FROM matches
            WHERE status='SCHEDULED' AND date(match_date) >= date('now')
        ) f JOIN teams t ON t.id = f.team_id
        GROUP BY team_id ORDER BY next_match LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


def _provider_squad(conn, team_id: int, provider: str) -> list[dict]:
    """This club's roster from one provider, or [] if it cannot answer."""
    mapping = conn.execute(
        "SELECT provider_team_id FROM team_provider_map WHERE team_id=? AND provider_name=?",
        (team_id, provider),
    ).fetchone()
    if not mapping:
        return []
    result = call_specific(provider, "squads", team_id=mapping["provider_team_id"])
    if not result.ok or not result.data:
        return []

    players = []
    for entry in result.data if isinstance(result.data, list) else [result.data]:
        if isinstance(entry, dict) and entry.get("players"):
            for p in entry["players"]:
                players.append({"name": p.get("name") or p.get("strPlayer"),
                                "position": p.get("position") or p.get("strPosition"),
                                "provider_player_id": p.get("id") or p.get("idPlayer"),
                                "dob": p.get("dateBorn")})
    return [p for p in players if p["name"]]


class SquadReconciler(Agent):
    name = "squad_reconciler"
    description = "Keeps players attached to the club they actually play for"

    def should_run(self, context: dict) -> bool:
        return True

    def run(self, context: dict) -> AgentResult:
        conn = context.get("conn") or get_connection()
        own_conn = "conn" not in context
        moves, checked, ambiguous, squads_read = [], 0, 0, 0
        try:
            for team in teams_with_upcoming_fixtures(conn):
                roster, answered_by = [], None
                for provider in SQUAD_PROVIDERS:
                    roster = _provider_squad(conn, team["team_id"], provider)
                    if roster:
                        answered_by = provider
                        squads_read += 1
                        break
                if not roster:
                    continue

                for entry in roster:
                    player_id = upsert_player(
                        conn, entry["name"], team["team_id"], source_provider=answered_by,
                        position=entry["position"],
                        provider_player_id=entry["provider_player_id"], dob=entry["dob"])
                    checked += 1
                    if player_id is None:
                        # Name matched more than one existing person; the
                        # question is now in entity_resolutions rather than
                        # answered by whichever row sorted first.
                        ambiguous += 1
                        continue
                    moved = conn.execute(
                        "SELECT count(*) FROM player_team_history WHERE player_id=? "
                        "AND to_date IS NOT NULL AND to_date > datetime('now', '-1 hour')",
                        (player_id,)).fetchone()[0]
                    if moved:
                        moves.append((entry["name"], team["name"]))
                conn.commit()

            findings = [
                Finding(kind="transfer", title=f"{name} now at {club}",
                        content=f"{name} appears in {club}'s current squad, having previously "
                                f"been recorded at another club. Their scoring record follows "
                                f"them; player_team_history keeps the old spell.",
                        source_provider="squads", confidence=0.8)
                for name, club in moves[:20]
            ]
            summary = (f"reconciled {checked} squad places across {squads_read} clubs; "
                       f"{len(moves)} move(s), {ambiguous} name(s) too ambiguous to attach")
            logger.info("squad_reconciler: %s", summary)
            return AgentResult(agent=self.name, ok=True, summary=summary, findings=findings,
                               data={"checked": checked, "moves": len(moves),
                                     "ambiguous": ambiguous, "squads_read": squads_read})
        finally:
            if own_conn:
                conn.close()


# Module-level instance, matching every other agent, so the coordinator could
# pick it up later. It is scheduled as its own job rather than run per fixture:
# it sweeps CLUBS, and running it once per fixture would re-read the same squad
# for both sides of every match.
agent = SquadReconciler()
