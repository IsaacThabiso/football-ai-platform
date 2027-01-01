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

import inspect
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from core.provider_registry import Provider, registry
from core.quota_tracker import has_any_key_remaining_quota, has_remaining_quota, record_call

logger = logging.getLogger(__name__)

_KEY_ROTATION_STATUSES = (401, 403, 429)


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


def _cannot_serve(client: Any, capability: str, kwargs: dict) -> str | None:
    """Why this adapter cannot answer this call, or None if it can.

    Two questions, both answerable without touching the network:

    1. Does a `fetch_<capability>` method exist at all? A provider can advertise
       a capability in providers.yaml that its adapter never implemented.
    2. Does the caller have the arguments that method requires? Adapters need
       heterogeneous kwargs - SportsDataIO's fetch_fixtures wants a
       competition_id that a date-scoped sweep has no way to know - and calling
       anyway just raises TypeError one frame later.

    Asking first rather than catching afterwards is what stops a provider that
    was never a candidate from being recorded as one. It is not about saving
    quota: neither failure ever reached the network. It is about the log meaning
    something, so that a real outage is visible instead of buried under hundreds
    of impossible calls a day.
    """
    method = getattr(client, f"fetch_{capability}", None)
    if method is None:
        return f"no fetch_{capability} method"

    try:
        parameters = inspect.signature(method).parameters
    except (TypeError, ValueError):
        # Un-introspectable callable - let the call proceed and fail honestly
        # rather than excluding a provider on a technicality.
        return None

    missing = [
        name for name, p in parameters.items()
        if p.default is inspect.Parameter.empty
        and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        and name not in kwargs
    ]
    return f"missing required argument(s): {', '.join(missing)}" if missing else None


@dataclass
class CallResult:
    ok: bool
    data: Any = None
    provider: str | None = None
    reason: str | None = None
    tried: list = field(default_factory=list)


def get_provider_for(
    capability: str, league: dict | None = None, exclude: tuple = (), historical: bool = False
) -> Provider | None:
    candidates = [p for p in registry.for_capability(capability) if p.name not in exclude]

    if not historical:
        # entitysport's demo key only sees COMPLETED tournaments (providers.yaml:
        # usable_for: historical_backfill_only) - must never be picked for a
        # live/upcoming-fixtures request. This was previously documented in a
        # comment but never actually enforced by code.
        candidates = [p for p in candidates if "historical_backfill_only" not in (p.usable_for or [])]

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
        if has_any_key_remaining_quota(p):
            return p
    return None


def _call_one_provider(provider: Provider, client: Any, capability: str, **kwargs) -> tuple[bool, Any, ProviderError | None]:
    """Call `provider`, rotating through its configured fallback keys (never a
    different provider) on an auth/rate-limit-shaped failure (401/403/429).

    Never logs a key value - only the key's position in the provider's list,
    per the platform's hard rule against persisting secrets in diagnostics.
    """
    provider.reset_key_index()
    num_keys = len(provider.all_api_keys) or 1
    last_error: ProviderError | None = None

    for attempt in range(num_keys):
        if not has_remaining_quota(provider, key_index=attempt):
            # This specific key is already at its own daily/hourly cap - skip
            # it without spending a real HTTP call (which would either fail
            # anyway or just pad a counter we already know is full), and try
            # the next configured key instead. This is what actually makes a
            # fallback key add capacity rather than just resilience to a
            # transient 401/429 mid-call.
            last_error = ProviderError(f"{provider.name} key #{attempt} quota exhausted")
            if attempt + 1 < num_keys and provider.advance_key():
                logger.info(f"{provider.name}: key #{provider.active_key_index} - key #{attempt} already at its quota limit")
                continue
            return False, None, last_error

        start = time.monotonic()
        try:
            data = client.fetch(capability, **kwargs)
        except RateLimitError as e:
            record_call(
                provider.name, capability, status="rate_limited", http_status=e.http_status,
                latency_ms=(time.monotonic() - start) * 1000, error_message=str(e), key_index=attempt,
            )
            last_error = e
            if attempt + 1 < num_keys and provider.advance_key():
                logger.info(f"{provider.name}: key #{provider.active_key_index} after rate limit on key #{attempt}")
                continue
            return False, None, last_error
        except ProviderTimeoutError as e:
            record_call(
                provider.name, capability, status="timeout",
                latency_ms=(time.monotonic() - start) * 1000, error_message=str(e), key_index=attempt,
            )
            return False, None, e
        except TypeError as e:
            # Adapters have heterogeneous required kwargs (e.g. sportsdataio's
            # fetch_fixtures/fetch_standings require competition_id, which a
            # generic date-scoped caller never passes) - a signature mismatch
            # here means "this candidate isn't callable with these args", not
            # a real provider failure, so it must not crash the whole run.
            #
            # Recorded as `incompatible`, NOT `error`. It used to be `error`,
            # and the consequence was that the admin page showed SportsDataIO
            # at 100% failure with four perfectly good keys: 325 of its calls in
            # a day were this, plus 215 for rss and 23 for thesportsdb. Three
            # providers looked broken, and a real outage would have been
            # invisible among them. A provider that cannot serve a call has not
            # failed - it was never a candidate.
            record_call(
                provider.name, capability, status="incompatible",
                latency_ms=(time.monotonic() - start) * 1000, error_message=f"signature mismatch: {e}", key_index=attempt,
            )
            return False, None, ProviderError(f"{provider.name} incompatible call signature: {e}")
        except ProviderError as e:
            record_call(
                provider.name, capability, status="error", http_status=e.http_status,
                latency_ms=(time.monotonic() - start) * 1000, error_message=str(e), key_index=attempt,
            )
            last_error = e
            if e.http_status in _KEY_ROTATION_STATUSES and attempt + 1 < num_keys and provider.advance_key():
                logger.info(f"{provider.name}: key #{provider.active_key_index} after HTTP {e.http_status} on key #{attempt}")
                continue
            return False, None, last_error
        else:
            record_call(
                provider.name, capability, status="ok",
                latency_ms=(time.monotonic() - start) * 1000, key_index=attempt,
            )
            return True, data, None

    return False, None, last_error


def call(
    capability: str, league: dict | None = None, historical: bool = False, exclude: tuple = (), **kwargs
) -> CallResult:
    """Try providers for `capability` in priority order until one succeeds or all are exhausted.

    `exclude` seeds providers to skip up front - for a caller that already
    tried some of them directly via call_specific() and doesn't want a wasted
    repeat attempt on the same provider before reaching the next candidate.
    """
    tried: list[str] = list(exclude)
    while True:
        provider = get_provider_for(capability, league=league, exclude=tuple(tried), historical=historical)
        if provider is None:
            return CallResult(ok=False, reason="no_provider_available", tried=tried)

        client = _clients.get(provider.name)
        if client is None:
            # Adapter not implemented/registered yet - skip without burning a quota slot.
            tried.append(provider.name)
            continue

        if (why := _cannot_serve(client, capability, kwargs)) is not None:
            # Checked BEFORE the call, so it never reaches the network, never
            # writes a row to api_usage_log, and never makes a working provider
            # read as broken on the admin page.
            #
            # Both cases were live. SportsDataIO advertises six capabilities and
            # implements two; the other four raised "does not implement
            # capability" on every attempt - 36 a day for injuries alone. The
            # two it does implement require a competition_id that the generic
            # date-scoped caller has no way to supply, and it holds zero rows in
            # league_provider_map, so they can never succeed either: 256
            # selections a day, all of them impossible before they started.
            logger.debug("%s cannot serve %s: %s", provider.name, capability, why)
            tried.append(provider.name)
            continue

        ok, data, _ = _call_one_provider(provider, client, capability, **kwargs)
        if ok:
            return CallResult(ok=True, data=data, provider=provider.name, tried=tried)
        tried.append(provider.name)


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
    if not has_any_key_remaining_quota(provider):
        return CallResult(ok=False, provider=provider_name, reason="quota_exhausted")

    client = _clients.get(provider_name)
    if client is None:
        return CallResult(ok=False, provider=provider_name, reason="adapter_not_registered")

    ok, data, error = _call_one_provider(provider, client, capability, **kwargs)
    if ok:
        return CallResult(ok=True, data=data, provider=provider_name)
    reason = "error"
    if isinstance(error, RateLimitError):
        reason = "rate_limited"
    elif isinstance(error, ProviderTimeoutError):
        reason = "timeout"
    return CallResult(ok=False, provider=provider_name, reason=reason)
