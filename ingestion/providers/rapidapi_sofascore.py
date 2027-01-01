"""SofaScore via RapidAPI - corner-data fallback. Corner readings must still pass
the is_validated rule in core/db.py regardless of source (see corners_ingestion.py).
"""

from ingestion.providers.base import BaseProviderAdapter


class RapidApiSofascoreAdapter(BaseProviderAdapter):
    provider_name = "rapidapi_sofascore"

    def fetch_corners(self, sofascore_match_id: str, **_):
        data = self._request("GET", f"/matches/get-statistics?matchId={sofascore_match_id}")
        if not data:
            return None
        for period in data.get("statistics", []):
            if period.get("period") != "ALL":
                continue
            for group in period.get("groups", []):
                for item in group.get("statisticsItems", []):
                    if item.get("name") == "Corner kicks":
                        home, away = item.get("home"), item.get("away")
                        if home is None or away is None:
                            return None
                        if not (str(home).isdigit() and str(away).isdigit()):
                            return None
                        return {"home_corners": int(home), "away_corners": int(away)}
        return None

    def fetch_stats_detailed(self, sofascore_match_id: str, **_):
        return self._request("GET", f"/matches/get-statistics?matchId={sofascore_match_id}")
