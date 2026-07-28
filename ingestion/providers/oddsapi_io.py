"""OddsAPI.io - odds only. Endpoint structure unconfirmed (see providers.yaml notes) -
kept best-effort; The Odds API + Bzzoiro already cover odds so this isn't load-bearing.
"""

from ingestion.providers.base import BaseProviderAdapter


class OddsApiIoAdapter(BaseProviderAdapter):
    provider_name = "oddsapi_io"

    def fetch_odds(self, match_id: str, **_):
        data = self._request("GET", f"/v4/sports/soccer/events/{match_id}/odds")
        return data or {}
