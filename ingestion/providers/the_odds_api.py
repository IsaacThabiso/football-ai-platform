"""The Odds API - odds only, 500 req/month, 1 sport at a time."""

from ingestion.providers.base import BaseProviderAdapter

LEAGUE_TO_SPORT_KEY = {
    "Premier League": "soccer_epl",
    "La Liga": "soccer_spain_la_liga",
    "Serie A": "soccer_italy_serie_a",
    "Bundesliga": "soccer_germany_bundesliga",
    "Ligue 1": "soccer_france_ligue_one",
    "Champions League": "soccer_uefa_champs_league",
    "Europa League": "soccer_uefa_europa_league",
}


class TheOddsApiAdapter(BaseProviderAdapter):
    provider_name = "the_odds_api"

    def fetch_odds(self, league_name: str | None = None, sport_key: str | None = None, **_):
        key = sport_key or LEAGUE_TO_SPORT_KEY.get(league_name, "soccer")
        data = self._request(
            "GET", f"/sports/{key}/odds",
            params={"regions": "eu", "markets": "h2h,totals,btts", "dateFormat": "iso"},
        )
        return data or []

    def list_sports(self):
        return self._request("GET", "/sports") or []
