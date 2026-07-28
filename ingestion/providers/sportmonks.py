"""Sportmonks - best-effort only, 14-day trial likely expired. Nothing depends on this."""

from ingestion.providers.base import BaseProviderAdapter


class SportmonksAdapter(BaseProviderAdapter):
    provider_name = "sportmonks"

    def fetch_fixtures(self, date: str | None = None, **_):
        path = f"/fixtures/date/{date}" if date else "/fixtures"
        data = self._request("GET", path)
        return (data or {}).get("data", [])

    def fetch_standings(self, league_id: str, season_id: str, **_):
        data = self._request("GET", f"/standings/season/{season_id}", params={"league_id": league_id})
        return (data or {}).get("data", [])

    def fetch_player_stats(self, player_id: str, **_):
        data = self._request("GET", f"/players/{player_id}")
        return (data or {}).get("data")

    def fetch_xg(self, fixture_id: str, **_):
        data = self._request("GET", f"/fixtures/{fixture_id}", params={"include": "xGFixture"})
        return (data or {}).get("data")
