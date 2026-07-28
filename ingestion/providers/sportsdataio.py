"""SportsDataIO - best-effort, trial/limited enterprise-focused tier."""

from ingestion.providers.base import BaseProviderAdapter


class SportsDataIOAdapter(BaseProviderAdapter):
    provider_name = "sportsdataio"

    def fetch_standings(self, competition_id: str, season: str, **_):
        return self._request("GET", f"/scores/json/Standings/{competition_id}/{season}") or []

    def fetch_fixtures(self, competition_id: str, date: str, **_):
        return self._request("GET", f"/scores/json/GamesByDate/{competition_id}/{date}") or []

    def list_competitions(self):
        return self._request("GET", "/scores/json/Competitions") or []
