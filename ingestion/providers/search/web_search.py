"""Web-search providers - context/news only (injuries, lineups, manager comments).
HARD RULE: never a source of a probability, only supporting context for narratives
and as a last-resort, low-confidence squad-list fallback (see models/goalscorer_model.py).
"""

import re

from ingestion.providers.base import BaseProviderAdapter

NAME_RE = re.compile(r"(?:^|\n)\s*(?:\d+\.\s*)?([A-Z][a-z]+ [A-Z][a-z]+)")


class ExaAdapter(BaseProviderAdapter):
    provider_name = "exa"

    def fetch_web_search(self, query: str, num_results: int = 5, **_):
        data = self._request(
            "POST", "/search", json_body={"query": query, "type": "neural", "numResults": num_results}
        )
        return (data or {}).get("results", [])


class TavilyAdapter(BaseProviderAdapter):
    provider_name = "tavily"

    def fetch_web_search(self, query: str, **_):
        data = self._request("POST", "/search", json_body={"query": query})
        return (data or {}).get("results", [])


class FirecrawlAdapter(BaseProviderAdapter):
    provider_name = "firecrawl"

    def fetch_web_search(self, query: str, limit: int = 5, **_):
        data = self._request(
            "POST", "/search",
            json_body={"query": query, "sources": ["web"], "limit": limit, "scrapeOptions": {"onlyMainContent": True}},
        )
        return (data or {}).get("results", [])


class SerpApiAdapter(BaseProviderAdapter):
    provider_name = "serpapi"

    def fetch_web_search(self, query: str, **_):
        data = self._request("GET", "/search", params={"q": query, "engine": "google"})
        return (data or {}).get("organic_results", [])


class SerpstackAdapter(BaseProviderAdapter):
    provider_name = "serpstack"

    def fetch_web_search(self, query: str, **_):
        data = self._request("GET", "/search", params={"query": query})
        return (data or {}).get("organic_results", [])


class SportSRCAdapter(BaseProviderAdapter):
    provider_name = "sportsrc"
    FALLBACK_BASE_URLS = ["https://api.sportsrc.com/v2", "https://sportsrc.com/api/v2"]

    def fetch_web_search(self, query: str, **_):
        # Try the configured base_url first, then the legacy fallback host -
        # test_api_keys.py found the primary host unreachable, this provider
        # is best_effort/not depended on regardless.
        for base in self.FALLBACK_BASE_URLS:
            original = self.provider.base_url
            self.provider.base_url = base
            try:
                return self._request("GET", "/search", params={"q": query}) or []
            except Exception:
                continue
            finally:
                self.provider.base_url = original
        return []
