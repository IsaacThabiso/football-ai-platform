"""SportsAPI360 - best-effort, tier/endpoint shape unconfirmed. Nothing depends on this."""

from ingestion.providers.base import BaseProviderAdapter


class SportsApi360Adapter(BaseProviderAdapter):
    provider_name = "sportsapi360"

    def fetch_fixtures(self, date: str | None = None, **_):
        params = {"date": date} if date else {}
        data = self._request("GET", "/fixtures", params=params)
        return (data or {}).get("data", [])

    def fetch_standings(self, league_id: str, **_):
        data = self._request("GET", f"/leagues/{league_id}/standings")
        return (data or {}).get("data", [])
