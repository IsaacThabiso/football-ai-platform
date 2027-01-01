"""PandaScore - ESPORTS ONLY. It cannot serve association football.

Read this before wiring anything to it. PandaScore's own documentation states it
covers "13 major esports titles" - League of Legends, Counter-Strike, DotA2,
Valorant - and no association football whatsoever. There is no football fixture,
result or odd behind this API.

It is registered anyway because a key was supplied and an unread key is worse
than an honest one: it sits in .env looking configured while nothing reads it,
which is exactly the trap ENTITYSPORT_KEY was in for months.

Two things keep it harmless rather than misleading:

  * config/providers.yaml declares it with `sport: esports`, and
    core/provider_registry.py's hard rule keeps a provider out of any capability
    it does not declare. Nothing in the football ingestion path will ever select
    it.
  * Every method here returns esports data under its real name. Nothing pretends
    these are football matches.

If a use for esports data appears later - a separate market, a sanity check on
the odds pipeline against a different sport - the plumbing is ready. Until then
this is a correctly-labelled shelf item, and that is the point.
"""

from ingestion.providers.base import BaseProviderAdapter


class PandaScoreAdapter(BaseProviderAdapter):
    provider_name = "pandascore"

    def fetch_fixtures(self, videogame: str | None = None, **_):
        """Upcoming ESPORTS matches. `videogame` is a slug such as 'lol' or 'csgo'."""
        path = f"/{videogame}/matches/upcoming" if videogame else "/matches/upcoming"
        return self._request("GET", path, params={"per_page": 50}) or []

    def fetch_results(self, videogame: str | None = None, **_):
        path = f"/{videogame}/matches/past" if videogame else "/matches/past"
        return self._request("GET", path, params={"per_page": 50}) or []

    def fetch_live_scores(self, **_):
        return self._request("GET", "/matches/running", params={"per_page": 50}) or []

    def fetch_leagues(self, **_):
        """Esports leagues. Deliberately not mapped into the football `leagues`
        table - these are tournaments for a different sport entirely."""
        return self._request("GET", "/leagues", params={"per_page": 100}) or []
