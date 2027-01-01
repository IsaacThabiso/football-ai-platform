"""Shared HTTP plumbing for provider adapters.

Concrete adapters subclass BaseProviderAdapter and implement one method per
capability they support (fetch_fixtures, fetch_standings, etc). The generic
`.fetch(capability, **kwargs)` - the interface core/orchestrator.py calls -
dispatches to the matching method by name.
"""

import urllib.parse

import requests

from core.orchestrator import ProviderError, ProviderTimeoutError, RateLimitError
from core.provider_registry import registry


def repair_mojibake(text: str) -> str:
    """Undo a UTF-8 body that was decoded as ISO-8859-1.

    requests follows RFC 2616 and falls back to ISO-8859-1 for a text/* response
    that declares no charset, which is how "Preußen Münster" arrives as
    "PreuÃen MÃ¼nster" and "Kovač" as "KovaÄ". Round-tripping through latin-1
    recovers the original bytes. If the text was decoded correctly, the encode
    raises and the original is returned untouched, so this is safe to apply
    unconditionally.

    Hit on two independent feeds - football-data.co.uk's CSVs and several RSS
    feeds - so it lives here rather than in either adapter.
    """
    try:
        return text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


class BaseProviderAdapter:
    provider_name: str = ""

    def __init__(self):
        self.provider = registry.get(self.provider_name)

    def _headers(self, extra: dict | None = None) -> dict:
        headers = dict(extra or {})
        auth = self.provider.auth or {}
        key = self.provider.api_key
        if auth.get("type") == "header" and key:
            headers[auth["name"]] = f"{auth.get('prefix', '')}{key}"
        elif auth.get("type") == "rapidapi" and key:
            host = urllib.parse.urlparse(self.provider.base_url or "").netloc
            headers["X-RapidAPI-Key"] = key
            headers["X-RapidAPI-Host"] = host
        if self.provider.requires_user_agent:
            headers.setdefault(
                "User-Agent",
                "football-ai-platform/1.0 (https://github.com/local/football-ai-platform; "
                "local research project) python-requests",
            )
            headers.setdefault("Accept", "application/json")
        return headers

    def _params(self, extra: dict | None = None) -> dict:
        params = dict(extra or {})
        auth = self.provider.auth or {}
        key = self.provider.api_key
        if auth.get("type") == "query" and key:
            params[auth["name"]] = key
        return params

    def _body(self, extra: dict | None = None) -> dict | None:
        auth = self.provider.auth or {}
        key = self.provider.api_key
        if auth.get("type") != "body":
            return dict(extra) if extra else None
        body = dict(extra or {})
        body[auth["name"]] = key
        return body

    def _request(
        self,
        method: str,
        path: str,
        params: dict | None = None,
        json_body: dict | None = None,
        headers: dict | None = None,
        timeout: int = 15,
    ):
        url = f"{self.provider.base_url or ''}{path}"
        try:
            resp = requests.request(
                method,
                url,
                headers=self._headers(headers),
                params=self._params(params),
                json=self._body(json_body),
                timeout=timeout,
            )
        except requests.exceptions.Timeout as e:
            raise ProviderTimeoutError(str(e)) from e
        except requests.exceptions.RequestException as e:
            raise ProviderError(str(e)) from e

        if resp.status_code == 429:
            raise RateLimitError(f"{self.provider_name} rate limited", headers=dict(resp.headers))
        if resp.status_code >= 400:
            # 200 chars previously silently truncated a real error message mid-
            # sentence (odds_api_io's "Allowed: X, Y" bookmaker list landed past
            # that cutoff for one message template but not another), breaking
            # logic that parsed the message. Not unbounded - still a diagnostic
            # message, not a full page body - just less trigger-happy about it.
            raise ProviderError(
                f"{self.provider_name} HTTP {resp.status_code}: {resp.text[:500]}",
                http_status=resp.status_code,
            )
        try:
            return resp.json()
        except ValueError:
            return resp.text

    def fetch(self, capability: str, **kwargs):
        method = getattr(self, f"fetch_{capability}", None)
        if method is None:
            raise ProviderError(f"{self.provider_name} does not implement capability {capability!r}")
        return method(**kwargs)
