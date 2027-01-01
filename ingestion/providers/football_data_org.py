"""Football-Data.org - 10 req/min, major European + national leagues, standings+scorers."""

from ingestion.providers.base import BaseProviderAdapter


class FootballDataOrgAdapter(BaseProviderAdapter):
    provider_name = "football_data_org"

    def fetch_fixtures(self, date_from: str | None = None, date_to: str | None = None, competition: str | None = None, **_):
        # /v4/matches covers every competition the token can see for a date range
        # in one call - the legacy code only ever used the per-competition
        # endpoint, needing dozens of calls for the same coverage.
        params = {}
        if date_from:
            params["dateFrom"] = date_from
        if date_to:
            params["dateTo"] = date_to
        if competition:
            params["competitions"] = competition
        data = self._request("GET", "/matches", params=params)
        return (data or {}).get("matches", [])

    def fetch_results(self, competition: str, **_):
        data = self._request("GET", f"/competitions/{competition}/matches", params={"status": "FINISHED"})
        return (data or {}).get("matches", [])

    def fetch_standings(self, competition: str, **_):
        data = self._request("GET", f"/competitions/{competition}/standings")
        return (data or {}).get("standings", [])

    def fetch_top_scorers(self, competition: str, limit: int = 20, **_):
        data = self._request("GET", f"/competitions/{competition}/scorers", params={"limit": limit})
        return (data or {}).get("scorers", [])

    def fetch_team_info(self, team_id: str, **_):
        return self._request("GET", f"/teams/{team_id}")

    def fetch_h2h(self, match_id: str, limit: int = 10, **_):
        data = self._request("GET", f"/matches/{match_id}/head2head", params={"limit": limit})
        return data or {}

    def list_competitions(self):
        data = self._request("GET", "/competitions")
        return (data or {}).get("competitions", [])
