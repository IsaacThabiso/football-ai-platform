"""Wikipedia REST API - reference_info only (club history, managers, stadiums).
Must use the official API with a descriptive User-Agent, never raw HTML scraping.
"""

from ingestion.providers.base import BaseProviderAdapter


class WikipediaAdapter(BaseProviderAdapter):
    provider_name = "wikipedia"

    def fetch_reference_info(self, title: str, **_):
        safe_title = title.strip().replace(" ", "_")
        return self._request("GET", f"/page/summary/{safe_title}")
