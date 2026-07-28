"""Capability+quota-aware provider router with automatic fallback.

Distinguishes HARD FAILURE (exception/429/quota-exhaustion - this module's job,
falls back to the next candidate) from SOFT EMPTY RESULT (200 with zero rows -
the caller decides whether to also try the next provider or accept "confirmed
empty" for that league/date). Never selects an llm_narrative/web_search-only
provider for a probability-bearing capability - that's enforced structurally
in core/provider_registry.py, not just here.

Ingestion provider adapters (ingestion/providers/*.py) register a client at
import time via register_client(); this module never imports the ingestion
package directly, keeping core/ free of a dependency on ingestion/.
"""

import time
from dataclasses import dataclass, field
from typing import Any

from core.provider_registry import Provider, registry
from core.quota_tracker import has_remaining_quota, record_call


class ProviderError(Exception):
    def __init__(self, message: str, http_status: int | None = None):
        super().__init__(message)
        self.http_status = http_status


class RateLimitError(ProviderError):
    def __init__(self, message: str, headers: dict | None = None, http_status: int = 429):
        super().__init__(message, http_status=http_status)
        self.headers = headers or {}


class ProviderTimeoutError(ProviderError):
    pass


_clients: dict[str, Any] = {}


def register_client(provider_name: str, client: Any) -> None:
    """Ingestion provider adapters call this at import time to register their fetch client.

    `client` must implement `.fetch(capability: str, **kwargs) -> Any`, raising
    RateLimitError/ProviderError/ProviderTimeoutError on failure.
    """
    _clients[provider_name] = client


def registered_providers() -> list[str]:
    return list(_clients.keys())


@dataclass
class CallResult:
    ok: bool
    data: Any = None
    provider: str | None = None
    reason: str | None = None
    tried: list = field(default_factory=list)


def get_provider_for(capability: str, league: dict | None = None, exclude: tuple = ()) -> Provider | None:
    candidates = [p for p in registry.for_capability(capability) if p.name not in exclude]

    if league is not None:
        filtered = []
        for p in candidates:
            if p.league_restriction:
                provider_code = (league.get("provider_codes") or {}).get(p.name)
                if provider_code is None or provider_code not in p.league_restriction:
                    continue
            filtered.append(p)
        candidates = filtered

    for p in candidates:
        if has_remaining_quota(p):
            return p
    return None


def call(capability: str, league: dict | None = None, **kwargs) -> CallResult:
    """Try providers for `capability` in priority order until one succeeds or all are exhausted."""
    tried: list[str] = []
    while True:
        provider = get_provider_for(capability, league=league, exclude=tuple(tried))
        if provider is None:
            return CallResult(ok=False, reason="no_provider_available", tried=tried)

        client = _clients.get(provider.name)
        if client is None:
            # Adapter not implemented/registered yet - skip without burning a quota slot.
            tried.append(provider.name)
            continue

        start = time.monotonic()
        try:
            data = client.fetch(capability, **kwargs)
        except RateLimitError as e:
            record_call(
                provider.name, capability, status="rate_limited", http_status=e.http_status,
                latency_ms=(time.monotonic() - start) * 1000, error_message=str(e),
            )
            tried.append(provider.name)
            continue
        except ProviderTimeoutError as e:
            record_call(
                provider.name, capability, status="timeout",
                latency_ms=(time.monotonic() - start) * 1000, error_message=str(e),
            )
            tried.append(provider.name)
            continue
        except ProviderError as e:
            record_call(
                provider.name, capability, status="error", http_status=e.http_status,
                latency_ms=(time.monotonic() - start) * 1000, error_message=str(e),
            )
            tried.append(provider.name)
            continue

        record_call(
            provider.name, capability, status="ok",
            latency_ms=(time.monotonic() - start) * 1000,
        )
        return CallResult(ok=True, data=data, provider=provider.name, tried=tried)


def call_specific(provider_name: str, capability: str, **kwargs) -> CallResult:
    """Quota-checked call to one NAMED provider - no fallback selection.

    For ingestion pipelines that deliberately query several complementary
    sources every cycle (e.g. Bzzoiro AND API-Football AND Football-Data.org,
    each covering a different slice of leagues) rather than treating them as
    a single fallback chain for the same request.
    """
    provider = registry.get(provider_name)
    if not provider.is_configured:
        return CallResult(ok=False, provider=provider_name, reason="not_configured")
    if not has_remaining_quota(provider):
        return CallResult(ok=False, provider=provider_name, reason="quota_exhausted")

    client = _clients.get(provider_name)
    if client is None:
        return CallResult(ok=False, provider=provider_name, reason="adapter_not_registered")

    start = time.monotonic()
    try:
        data = client.fetch(capability, **kwargs)
    except RateLimitError as e:
        record_call(provider_name, capability, status="rate_limited", http_status=e.http_status,
                    latency_ms=(time.monotonic() - start) * 1000, error_message=str(e))
        return CallResult(ok=False, provider=provider_name, reason="rate_limited")
    except ProviderTimeoutError as e:
        record_call(provider_name, capability, status="timeout",
                    latency_ms=(time.monotonic() - start) * 1000, error_message=str(e))
        return CallResult(ok=False, provider=provider_name, reason="timeout")
    except ProviderError as e:
        record_call(provider_name, capability, status="error", http_status=e.http_status,
                    latency_ms=(time.monotonic() - start) * 1000, error_message=str(e))
        return CallResult(ok=False, provider=provider_name, reason="error")

    record_call(provider_name, capability, status="ok", latency_ms=(time.monotonic() - start) * 1000)
    return CallResult(ok=True, data=data, provider=provider_name)
