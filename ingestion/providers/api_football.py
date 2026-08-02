"""API-Football - broadest league coverage, 100 requests/day is the binding constraint.

Fixture discovery uses date-scoped queries (covers every league in one call)
rather than per-league queries, per the plan's quota arithmetic.
"""

from ingestion.providers.base import BaseProviderAdapter


class ApiFootballAdapter(BaseProviderAdapter):
    provider_name = "api_football"

    def fetch_fixtures(self, date: str | None = None, league_id: str | None = None, season: str | None = None, **_):
        params = {}
        if date:
            params["date"] = date
        if league_id:
            params["league"] = league_id
        if season:
            params["season"] = season
        data = self._request("GET", "/fixtures", params=params)
        return (data or {}).get("response", [])

    def fetch_referee(self, date: str | None = None, league_id: str | None = None,
                      season: str | None = None, **_):
        """Match officials for fixtures matching the query.

        The referee is already in the /fixtures payload this adapter fetches and
        throws away. Exposing it as its own capability means the referee agent
        can ask for exactly that, and one date-scoped call covers every fixture
        that day rather than one call per match - which matters at 100 requests
        a day.

        Returns [{provider_fixture_id, referee, home, away, date}], with entries
        omitted where no official has been appointed yet. An empty list means
        "no appointments published", which is different from a failed call, and
        the orchestrator reports the failure separately.
        """
        out = []
        for entry in self.fetch_fixtures(date=date, league_id=league_id, season=season):
            fixture = entry.get("fixture") or {}
            referee = (fixture.get("referee") or "").strip()
            if not referee:
                continue
            teams = entry.get("teams") or {}
            out.append({
                "provider_fixture_id": fixture.get("id"),
                # API-Football appends the country: "A Taylor, England".
                "referee": referee.split(",")[0].strip(),
                "home": (teams.get("home") or {}).get("name"),
                "away": (teams.get("away") or {}).get("name"),
                "date": (fixture.get("date") or "")[:10],
            })
        return out

    def fetch_standings(self, league_id: str, season: str, **_):
        data = self._request("GET", "/standings", params={"league": league_id, "season": season})
        return (data or {}).get("response", [])

    def fetch_squads(self, team_id: str, **_):
        data = self._request("GET", "/players/squads", params={"team": team_id})
        return (data or {}).get("response", [])

    def fetch_player_stats(self, team_id: str | None = None, player_id: str | None = None, season: str | None = None, **_):
        params = {"season": season} if season else {}
        if team_id:
            params["team"] = team_id
        if player_id:
            params["id"] = player_id
        data = self._request("GET", "/players", params=params)
        return (data or {}).get("response", [])

    def fetch_odds(self, fixture_id: str, **_):
        data = self._request("GET", "/odds", params={"fixture": fixture_id})
        return (data or {}).get("response", [])

    def fetch_h2h(self, team_id_a: str, team_id_b: str, **_):
        data = self._request("GET", "/fixtures/headtohead", params={"h2h": f"{team_id_a}-{team_id_b}"})
        return (data or {}).get("response", [])

    def fetch_injuries(self, team_id: str, season: str, **_):
        data = self._request("GET", "/injuries", params={"team": team_id, "season": season})
        return (data or {}).get("response", [])

    def fetch_lineups(self, fixture_id: str, **_):
        data = self._request("GET", "/fixtures/lineups", params={"fixture": fixture_id})
        return (data or {}).get("response", [])

    def fetch_stats_detailed(self, fixture_id: str, **_):
        data = self._request("GET", "/fixtures/statistics", params={"fixture": fixture_id})
        return (data or {}).get("response", [])

    def fetch_player_match_stats(self, fixture_id: str, **_):
        """Per-player minutes/goals/assists for one specific fixture (distinct
        from fetch_player_stats, which is season-aggregate)."""
        data = self._request("GET", "/fixtures/players", params={"fixture": fixture_id})
        return (data or {}).get("response", [])

    def list_leagues(self, search: str | None = None, country: str | None = None):
        """Not a declared capability - a diagnostic/one-off lookup (mirrors
        football_data_org.py's list_competitions()) for manually resolving a
        specific league's real id, rather than a blind bulk catalog pull."""
        params = {}
        if search:
            params["search"] = search
        if country:
            params["country"] = country
        data = self._request("GET", "/leagues", params=params)
        return (data or {}).get("response", [])
