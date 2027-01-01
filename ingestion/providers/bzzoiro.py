"""Bzzoiro Sports Data - primary bulk source (fixtures/odds), no stated rate limit."""

from ingestion.providers.base import BaseProviderAdapter


class BzzoiroAdapter(BaseProviderAdapter):
    provider_name = "bzzoiro"

    def fetch_fixtures(self, status: str = "notstarted", date_from: str | None = None,
                        date_to: str | None = None, limit: int = 200, offset: int | None = None, **_):
        params = {"status": status, "limit": limit}
        if date_from:
            params["date_from"] = date_from
        if date_to:
            params["date_to"] = date_to
        # Offset paging is what makes the historical backfill resumable - it
        # walks ~345 pages of finished events and must continue rather than
        # restart on each scheduler cycle.
        if offset:
            params["offset"] = offset
        data = self._request("GET", "/api/v2/events/", params=params)
        if data is None:
            return []
        return data if isinstance(data, list) else data.get("results", [])

    def fetch_leagues(self, limit: int = 200, **_):
        """Thin wrapper so `fetch("leagues")` (the orchestrator's dispatch convention)
        reaches the same endpoint as the pre-existing list_leagues()."""
        return self.list_leagues(limit=limit)

    def fetch_corners(self, event_id: str, **_):
        """Confirmed real shape: GET /api/v2/events/{id}/stats/ ->
        {"stats": {"home": {..., "corner_kicks": N}, "away": {..., "corner_kicks": N}, ...}}.
        Returns None if the event has no corner_kicks reading on either side -
        callers must treat that as "no data", not zero corners."""
        data = self._request("GET", f"/api/v2/events/{event_id}/stats/")
        if not data:
            return None
        stats = data.get("stats") or {}
        home, away = stats.get("home") or {}, stats.get("away") or {}
        if "corner_kicks" not in home or "corner_kicks" not in away:
            return None
        return {"home_corners": home["corner_kicks"], "away_corners": away["corner_kicks"]}

    def fetch_squads(self, team_id: str, limit: int = 100, **_):
        """Squad for a team. Confirmed shape: GET /api/v2/players/?team_id=N ->
        paginated {"count": N, "results": [{id, name, position, jersey_number,
        nationality, availability, rating, ...}]}."""
        data = self._request("GET", "/api/v2/players/", params={"team_id": team_id, "limit": limit})
        if not data:
            return []
        return data if isinstance(data, list) else data.get("results", [])

    def fetch_player_stats(self, player_id: str, limit: int = 50, **_):
        """PER-MATCH statistics for one player.

        Confirmed shape: GET /api/v2/players/{id}/stats/ -> paginated results
        of {player_id, event_id, team_id, minutes_played, goals, goal_assist,
        expected_goals, rating, shots, cards, ...}.

        This is the reason the goalscorer model can work at all: real minutes
        AND goals per appearance, from a provider with no rate limit. The only
        other source for per-match player data is API-Football at 100 calls/day
        per key, which was fully consumed by fixture ingestion before it ever
        delivered a row - player_match_stats sat at zero for that entire time.
        """
        data = self._request("GET", f"/api/v2/players/{player_id}/stats/", params={"limit": limit})
        if not data:
            return []
        return data if isinstance(data, list) else data.get("results", [])

    def fetch_live_scores(self, limit: int = 50, **_):
        data = self._request("GET", "/api/v2/events/live/", params={"limit": limit})
        return (data or {}).get("events", [])

    def fetch_odds(self, event_id: str | None = None, market: str = "1x2", limit: int = 50, **_):
        if event_id:
            return self._request("GET", f"/api/v2/events/{event_id}/odds/")
        return self._request("GET", "/api/v2/odds/best/", params={"market": market, "limit": limit})

    def fetch_predictions_builtin(self, status: str = "upcoming", limit: int = 200, **_):
        return self._request("GET", "/api/v2/predictions/", params={"status": status, "limit": limit})

    def fetch_stats_detailed(self, event_id: str, **_):
        return self._request("GET", f"/api/v2/events/{event_id}/stats/")

    def list_leagues(self, limit: int = 200):
        return self._request("GET", "/api/v2/leagues/", params={"limit": limit})
