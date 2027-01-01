"""Sportscore.io - 500 req/month. NEW provider, not_configured until the user signs
up and adds SPORTSCORE_IO_KEY to .env (see providers.yaml)."""

from ingestion.providers.base import BaseProviderAdapter


class SportscoreIoAdapter(BaseProviderAdapter):
    provider_name = "sportscore_io"

    def fetch_fixtures(self, league_id: str, **_):
        data = self._request("GET", f"/events/{league_id}")
        return (data or {}).get("events", [])

    def fetch_results(self, league_id: str, **_):
        data = self._request("GET", f"/events/{league_id}", params={"status": "finished"})
        return (data or {}).get("events", [])

    def fetch_live_scores(self, **_):
        data = self._request("GET", "/events/live")
        return (data or {}).get("events", [])
