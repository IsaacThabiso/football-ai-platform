"""Odds-API.io (config name odds_api_io - a genuinely different service from
oddsapi_io/OddsPapi despite similar branding, confirmed via distinct domain
and account behaviour). Confirmed against real live responses:
GET /events returns team names directly (home/away, no lookup needed); the
free tier is hard-locked to exactly 2 account-specific bookmakers with no
documented way to list them upfront - requesting any other bookmaker 403s
with a message that names the allowed ones, which this adapter parses once
and caches rather than hardcoding bookmaker names that could differ per key.
"""

import re

from core.orchestrator import ProviderError
from ingestion.providers.base import BaseProviderAdapter


class OddsApiIoV3Adapter(BaseProviderAdapter):
    provider_name = "odds_api_io"

    def __init__(self):
        super().__init__()
        self._allowed_bookmakers: list[str] | None = None

    def fetch_sports(self, **_):
        return self._request("GET", "/sports") or []

    def fetch_events(self, sport: str = "football", **_):
        return self._request("GET", "/events", params={"sport": sport}) or []

    def _discover_allowed_bookmakers(self, probe_event_id) -> list[str]:
        if self._allowed_bookmakers is not None:
            return self._allowed_bookmakers
        try:
            # Confirmed live: "Bet365" is a valid, recreational bookmaker name
            # the API recognizes, so a free-tier account without it assigned
            # gets the short "Access denied... Allowed: X, Y" message. A "sharp
            # or exchange" bookmaker (e.g. 10BET) instead gets a longer upgrade-
            # pitch message that doesn't name the allowed bookmakers at all, and
            # base.py's _request() truncates error bodies to 200 chars, so a
            # too-long message silently loses the part this regex needs.
            self._request("GET", "/odds", params={"eventId": probe_event_id, "bookmakers": "Bet365"})
            self._allowed_bookmakers = ["Bet365"]  # only reached if that assumption was wrong
        except ProviderError as e:
            match = re.search(r"Allowed:\s*([^.]+)", str(e))
            self._allowed_bookmakers = [b.strip() for b in match.group(1).split(",")] if match else []
        return self._allowed_bookmakers

    def fetch_odds(self, event_id, **_):
        bookmakers = self._discover_allowed_bookmakers(event_id)
        if not bookmakers:
            return {}
        return self._request("GET", "/odds", params={"eventId": event_id, "bookmakers": ",".join(bookmakers)}) or {}
