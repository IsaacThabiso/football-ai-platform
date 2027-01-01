"""Travel: how far the away side came, and what that costs them.

The distinguishing behaviour is that it FETCHES a missing stadium rather than
waiting for the monthly Wikidata sweep to have covered that club. A fixture
involving a newly promoted side gets its venue looked up when the fixture is
being analysed, not four weeks later - which is the difference between an agent
and a table reader.

Distance is a real effect but a modest one, and it is not independent of quality:
away sides lose more than home sides for many reasons, most of them not travel.
So this reports distance, altitude change and rest, and leaves the weighing to
the model. It does not assert an effect size it cannot measure.
"""

import logging
from math import asin, cos, radians, sin, sqrt

from agents.base import Agent, AgentResult, Finding
from core.db import get_connection
from core.orchestrator import call_specific
from ingestion.club_metadata import choose_entity

logger = logging.getLogger(__name__)

EARTH_RADIUS_KM = 6371.0

# Below this, two grounds are effectively in the same city and the journey is
# not a factor worth reporting.
MIN_NOTABLE_DISTANCE_KM = 150

# A derby is its own phenomenon (intensity, cards, crowd) rather than a travel
# one, but the distance is what identifies it, so it is worth naming.
DERBY_DISTANCE_KM = 25


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance. Straight-line rather than routed: the point is
    relative burden between fixtures, and a road/air routing service would add a
    dependency and a quota for a second decimal place nobody acts on."""
    p1, p2 = radians(lat1), radians(lat2)
    dphi, dlambda = radians(lat2 - lat1), radians(lon2 - lon1)
    a = sin(dphi / 2) ** 2 + cos(p1) * cos(p2) * sin(dlambda / 2) ** 2
    return 2 * EARTH_RADIUS_KM * asin(sqrt(a))


def _stored_venue(conn, team_id: int) -> dict | None:
    row = conn.execute(
        "SELECT v.name, v.city, v.latitude, v.longitude, v.capacity, v.surface "
        "FROM teams t JOIN venues v ON v.id = t.venue_id WHERE t.id = ?", (team_id,)
    ).fetchone()
    if row is None or row["latitude"] is None:
        return None
    return dict(row)


class TravelAgent(Agent):
    name = "travel_intel"
    description = "Journey distance, altitude change and rest for the away side."
    requires_capabilities = ("reference_info",)

    def should_run(self, context: dict) -> bool:
        if not (context.get("home_team_id") and context.get("away_team_id")):
            return False
        return self.name not in (context.get("fresh_kinds") or set())

    def _fetch_venue(self, team_id: int, team_name: str, country: str | None) -> dict | None:
        """Look a club's ground up now rather than waiting for the batch job."""
        result = call_specific("wikidata", "reference_info", club_name=team_name)
        if not result.ok or not result.data:
            return None
        candidate, reason = choose_entity(team_name, country, result.data)
        if candidate is None:
            logger.info("travel: %r venue not resolved - %s", team_name, reason)
            return None

        # Reuse the importer's writer so there is one place that decides how a
        # venue row is shaped, and connect only after the network call.
        from ingestion.club_metadata import _store_venue
        conn = get_connection()
        try:
            venue_id = _store_venue(conn, candidate)
            if venue_id:
                conn.execute("UPDATE teams SET venue_id=COALESCE(venue_id, ?), "
                             "wikidata_id=COALESCE(wikidata_id, ?) WHERE id=?",
                             (venue_id, candidate.get("wikidata_id"), team_id))
            conn.commit()
            return _stored_venue(conn, team_id) if venue_id else None
        finally:
            conn.close()

    def run(self, context: dict) -> AgentResult:
        home_id, away_id = context.get("home_team_id"), context.get("away_team_id")
        if not home_id or not away_id:
            return self._skip("missing team ids")

        conn = get_connection()
        try:
            venues = {"home": _stored_venue(conn, home_id), "away": _stored_venue(conn, away_id)}
            countries = {
                side: conn.execute(
                    "SELECT l.country FROM teams t LEFT JOIN leagues l ON l.id=t.league_id WHERE t.id=?",
                    (tid,)).fetchone()
                for side, tid in (("home", home_id), ("away", away_id))
            }
        finally:
            conn.close()

        fetched = []
        for side, team_id in (("home", home_id), ("away", away_id)):
            if venues[side] is None:
                name = context.get(f"{side}_name")
                if not name:
                    continue
                country_row = countries[side]
                venues[side] = self._fetch_venue(team_id, name, country_row["country"] if country_row else None)
                if venues[side]:
                    fetched.append(side)

        missing = [side for side, v in venues.items() if v is None]
        if missing:
            return AgentResult(
                agent=self.name, ok=False,
                reason=f"no located ground for: {', '.join(missing)}",
                data={"fetched": fetched},
            )

        distance = haversine_km(
            venues["home"]["latitude"], venues["home"]["longitude"],
            venues["away"]["latitude"], venues["away"]["longitude"],
        )
        parts = [f"Away side travelled ~{distance:,.0f} km "
                 f"({venues['away']['city'] or 'unknown'} to {venues['home']['city'] or 'unknown'})"]
        if distance <= DERBY_DISTANCE_KM:
            parts.append("effectively a local derby")
        elif distance < MIN_NOTABLE_DISTANCE_KM:
            parts.append("a short journey, unlikely to matter")
        rest = context.get("away_rest_days")
        if rest is not None:
            parts.append(f"on {rest:.0f} days' rest")
        if venues["home"].get("capacity"):
            parts.append(f"at a {venues['home']['capacity']:,}-capacity ground")

        return AgentResult(
            agent=self.name, ok=True,
            summary=f"{distance:,.0f} km away trip",
            findings=[Finding(
                kind=self.name,
                title=f"Travel: {distance:,.0f} km",
                content="; ".join(parts) + ".",
                source_provider="travel:wikidata" if fetched else "travel:stored",
                # How sure we are of the GROUNDS, not of any effect on the result.
                confidence=1.0 if not fetched else 0.8,
            )],
            data={
                "distance_km": round(distance, 1),
                "home_venue": venues["home"]["name"], "away_venue": venues["away"]["name"],
                "home_capacity": venues["home"].get("capacity"),
                "fetched_on_demand": fetched,
            },
        )


agent = TravelAgent()
