"""Veikkaus - Finland's national betting operator, direct odds for Finnish football.

Worth being precise about what this adds, because it overlaps something we
already have: Odds-API.io relays Veikkaus prices, and that provider is live with
four keys at roughly 390 of 2,000 daily. So this is not new coverage of a blind
spot.

What it does add:

  * A SECOND, INDEPENDENT quote on Finnish fixtures. models/odds_math.py takes
    the median across books precisely because one stale or illiquid price
    produced a fabricated 85pp "edge" once - and a median over two sources is
    materially more robust than over one.
  * A direct line to the operator. If the relay changes shape or stops, Finnish
    odds do not vanish with it.

Deliberately narrow: `league_restriction` in config/providers.yaml keeps it to
Finnish competitions. Veikkaus prices Finnish football well and has no reason to
be consulted about anything else, so letting the router try it globally would
spend calls on certain misses.

STATUS: the endpoint path is CONFIRMED, the game name is NOT. Probed live:

    /api/sport-open-games/v1/games/{game-name}/draws  -> 400, not 404
    {"code":"BAD_REQUEST","fieldErrors":[{"code":"INVALID_VALUE","field":"game-name"}]}

A 400 rather than a 404 means the route exists and only the `game-name` segment
is wrong. EBET, PITKAVETO, MONIVETO, TULOSVETO, VAKIO and VOITTAJAVETO were all
rejected, so the accepted vocabulary is not guessable from the outside - it
needs the real list from developer.api.veikkaus.fi, which is behind a Veikkaus
account login.

Deliberately left as a documented dead end rather than a plausible-looking
guess. `status: best_effort` in providers.yaml keeps anything from depending on
it, and Odds-API.io already relays Veikkaus prices, so nothing is lost while
this waits. Set GAME_NAME below once the portal confirms the value and it should
work unchanged.
"""

from ingestion.providers.base import BaseProviderAdapter

# The fixed-odds product (Pitkaveto). The lottery and pools games Veikkaus also
# runs carry no per-selection odds worth modelling against. NOT YET VERIFIED -
# see the module docstring.
GAME_NAME = "EBET"


class VeikkausAdapter(BaseProviderAdapter):
    provider_name = "veikkaus"

    def fetch_odds(self, **_):
        """Open fixed-odds selections, football only.

        Veikkaus returns every sport in one draw list, so the football filter is
        applied here rather than pushed to the caller - an odds pipeline asking
        for football should not have to know about ice hockey.
        """
        data = self._request("GET", f"/games/{GAME_NAME}/draws")
        rows = data if isinstance(data, list) else (data or {}).get("draws", [])
        return [row for row in rows if _is_football(row)]


def _is_football(row: dict) -> bool:
    """Veikkaus labels the sport inconsistently across draw types, so check the
    fields it is known to appear in rather than assuming one shape."""
    haystack = " ".join(
        str(row.get(field) or "")
        for field in ("sport", "sportName", "categoryName", "name", "eventName")
    ).lower()
    return "jalkapallo" in haystack or "football" in haystack or "soccer" in haystack
