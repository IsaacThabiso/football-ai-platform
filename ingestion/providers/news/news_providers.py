"""News headlines only - no fixtures/stats. Context for narratives, never a probability source."""

from ingestion.providers.base import BaseProviderAdapter


class GNewsAdapter(BaseProviderAdapter):
    provider_name = "gnews"

    def fetch_news(self, query: str | None = None, max_results: int = 10, **_):
        params = {"category": "sports", "max": max_results}
        if query:
            params["q"] = query
        data = self._request("GET", "/top-headlines" if not query else "/search", params=params)
        return (data or {}).get("articles", [])


class NewsApiAdapter(BaseProviderAdapter):
    provider_name = "newsapi"

    def fetch_news(self, query: str | None = None, page_size: int = 10, **_):
        if query:
            data = self._request("GET", "/everything", params={"q": query, "pageSize": page_size})
        else:
            data = self._request("GET", "/top-headlines", params={"category": "sports", "pageSize": page_size})
        return (data or {}).get("articles", [])


class CurrentsApiAdapter(BaseProviderAdapter):
    provider_name = "currentsapi"

    def fetch_news(self, query: str | None = None, **_):
        if query:
            data = self._request("GET", "/search", params={"keywords": query, "category": "sports"})
        else:
            data = self._request("GET", "/latest-news", params={"category": "sports"})
        return (data or {}).get("news", [])


class NewsDataIoAdapter(BaseProviderAdapter):
    provider_name = "newsdata_io"

    def fetch_news(self, query: str | None = None, **_):
        """newsdata.io returns {"status": "success", "results": [...]}.

        The free tier rejects `category` combined with `q` (400 "parameter
        category can not be used with q"), so the query path sends `q` alone -
        confirmed against a live response rather than assumed.
        """
        if query:
            params = {"q": query, "language": "en"}
        else:
            params = {"category": "sports", "language": "en"}
        data = self._request("GET", "/latest", params=params)
        return (data or {}).get("results", [])
