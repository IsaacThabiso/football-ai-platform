"""OddsPapi (config name oddsapi_io - real brand is OddsPapi, host api.oddspapi.io).
Confirmed against real live responses, not just docs: fixtures/odds use markets
and outcomes identified by numeric IDs, not names - /v4/markets is the catalog
that resolves them (32k+ rows for one sport, spanning every handicap variant),
so callers should fetch it once per run and reuse it rather than per-fixture.
"""

from ingestion.providers.base import BaseProviderAdapter

FOOTBALL_SPORT_ID = 10  # confirmed via GET /v4/sports


class OddsApiIoAdapter(BaseProviderAdapter):
    provider_name = "oddsapi_io"

    def fetch_fixtures(self, date_from: str, date_to: str, has_odds: bool = True, **_):
        data = self._request("GET", "/v4/fixtures", params={
            "sportId": FOOTBALL_SPORT_ID,
            "hasOdds": str(has_odds).lower(),
            "from": date_from,
            "to": date_to,
            "verbosity": 3,  # includes participant1Name/participant2Name directly
        })
        return data or []

    def fetch_odds(self, fixture_id: str, **_):
        return self._request("GET", "/v4/odds", params={"fixtureId": fixture_id}) or {}

    def fetch_markets(self, **_):
        """Catalog: [{marketId, marketName, marketType, handicap, outcomes:[{outcomeId, outcomeName}]}, ...]."""
        return self._request("GET", "/v4/markets", params={"sportId": FOOTBALL_SPORT_ID}) or []
