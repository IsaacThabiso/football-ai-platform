"""OpenLigaDB - keyless, fair-use only, German leagues only (Bundesliga, 2. Bundesliga, 3. Liga)."""

from ingestion.providers.base import BaseProviderAdapter

LEAGUE_SHORTCUTS = {"DE_BUNDESLIGA": "bl1", "DE_2BUNDESLIGA": "bl2", "DE_3LIGA": "bl3"}


class OpenLigaDBAdapter(BaseProviderAdapter):
    provider_name = "openligadb"

    def fetch_fixtures(self, league_code: str, season: str, **_):
        shortcut = LEAGUE_SHORTCUTS.get(league_code, league_code.lower())
        return self._request("GET", f"/getmatchdata/{shortcut}/{season}") or []

    def fetch_results(self, league_code: str, season: str, **_):
        matches = self.fetch_fixtures(league_code, season)
        return [m for m in matches if m.get("matchIsFinished")]

    def fetch_top_scorers(self, league_code: str, season: str, **_):
        # OpenLigaDB has no dedicated scorers endpoint - goals are derived from
        # match goal-events (getgoalsbymatch), aggregated by the ingestion layer.
        shortcut = LEAGUE_SHORTCUTS.get(league_code, league_code.lower())
        matches = self._request("GET", f"/getmatchdata/{shortcut}/{season}") or []
        return matches
