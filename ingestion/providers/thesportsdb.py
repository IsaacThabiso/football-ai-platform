"""TheSportsDB - 100 req/hour, schedules/results/rosters/artwork."""

from ingestion.providers.base import BaseProviderAdapter


class TheSportsDBAdapter(BaseProviderAdapter):
    provider_name = "thesportsdb"

    def _key_path(self, path: str) -> str:
        return f"/{self.provider.api_key or '123'}{path}"

    def fetch_squads(self, team_id: str, **_):
        data = self._request("GET", self._key_path(f"/lookup_all_players.php?id={team_id}"))
        return (data or {}).get("player", []) or []

    def fetch_team_info(self, team_id: str, **_):
        data = self._request("GET", self._key_path(f"/lookupteam.php?id={team_id}"))
        teams = (data or {}).get("teams") or []
        return teams[0] if teams else None

    def search_team(self, name: str, **_):
        data = self._request("GET", self._key_path(f"/searchteams.php?t={name}"))
        return (data or {}).get("teams") or []

    def fetch_fixtures(self, league_id: str, **_):
        data = self._request("GET", self._key_path(f"/eventsnextleague.php?id={league_id}"))
        return (data or {}).get("events") or []

    def fetch_results(self, league_id: str, **_):
        data = self._request("GET", self._key_path(f"/eventspastleague.php?id={league_id}"))
        return (data or {}).get("events") or []
