"""Entity Sport - demo key = COMPLETED tournaments only. Never used for upcoming/live
fixtures (usable_for: historical_backfill_only in providers.yaml enforces this)."""

from ingestion.providers.base import BaseProviderAdapter


class EntitySportAdapter(BaseProviderAdapter):
    provider_name = "entitysport"

    def fetch_fixtures(self, tournament_id: str, **_):
        data = self._request("GET", f"/tournaments/{tournament_id}/matches")
        return (data or {}).get("response", {}).get("items", [])

    def fetch_standings(self, tournament_id: str, **_):
        data = self._request("GET", f"/tournaments/{tournament_id}/standings")
        return (data or {}).get("response", {}).get("items", [])

    def fetch_squads(self, team_id: str, **_):
        data = self._request("GET", f"/teams/{team_id}/squad")
        return (data or {}).get("response", {}).get("items", [])
