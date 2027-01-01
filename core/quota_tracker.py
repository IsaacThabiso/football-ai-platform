"""Rolling-window quota tracking against the durable, restart-safe api_usage_log table.

A call only counts once a real HTTP response (or timeout) comes back - callers
must not call record_call() for connection failures that never reached the
provider (DNS failure, connection refused), since those never consumed real
quota. Windows are rolling (trailing N seconds from now), not calendar buckets,
so we never have to guess a provider's exact reset time.

Quota is tracked per (provider_name, key_index), not just per provider_name.
Each of a provider's configured keys (env_key + fallback_env_keys) is its own
credential with its own real quota at the provider's end - counting every key's
calls into one shared bucket meant a provider's fallback keys never actually
added capacity: once the shared counter hit the limit, has_remaining_quota()
refused every further call regardless of which key would have served it,
confirmed live for api_football (2 unused fallback keys, but the shared
counter alone already blocked all further calls for the day).
"""

import logging
import sqlite3
import time

from core.db import get_connection, write_with_retry
from core.provider_registry import Provider

logger = logging.getLogger(__name__)

WINDOW_SECONDS = {"minute": 60, "hour": 3600, "day": 86400, "month": 2_592_000}

# Statuses that never reached the provider and therefore never spent quota.
# `incompatible` is a signature mismatch caught before the HTTP call - the
# adapter could not serve the requested capability with those arguments (see
# core/orchestrator.py). Counting those against a budget would have charged
# sportsdataio for 325 calls a day it never made.
#
# rate_limited and timeout are NOT here on purpose: both mean the request was
# sent and the provider answered, or failed to, which is a real use of the
# budget from their side.
NON_BILLABLE_STATUSES = ("incompatible",)
_NOT_BILLABLE = " AND status NOT IN ({}) ".format(",".join("?" * len(NON_BILLABLE_STATUSES)))


def has_remaining_quota(provider: Provider, key_index: int = 0, conn: sqlite3.Connection | None = None) -> bool:
    if not provider.limits:
        return True
    own_conn = conn is None
    conn = conn or get_connection()
    try:
        for limit in provider.limits:
            seconds = WINDOW_SECONDS[limit.window]
            row = conn.execute(
                "SELECT COUNT(*) AS c FROM api_usage_log "
                "WHERE provider_name = ? AND key_index = ? AND called_at >= datetime('now', ?)"
                + _NOT_BILLABLE,
                (provider.name, key_index, f"-{seconds} seconds", *NON_BILLABLE_STATUSES),
            ).fetchone()
            if row["c"] >= limit.max_requests:
                return False
        return True
    finally:
        if own_conn:
            conn.close()


def has_any_key_remaining_quota(provider: Provider, conn: sqlite3.Connection | None = None) -> bool:
    """Provider-level eligibility check: True if the provider has no declared
    limits, or if AT LEAST ONE of its configured keys still has room. Used
    wherever the orchestrator decides "is this provider worth trying at all"
    before it knows which specific key will end up serving the call.
    """
    if not provider.limits:
        return True
    num_keys = len(provider.all_api_keys) or 1
    own_conn = conn is None
    conn = conn or get_connection()
    try:
        return any(has_remaining_quota(provider, key_index=i, conn=conn) for i in range(num_keys))
    finally:
        if own_conn:
            conn.close()


def record_call(
    provider_name: str,
    capability: str | None = None,
    status: str = "ok",
    endpoint: str | None = None,
    http_status: int | None = None,
    latency_ms: float | None = None,
    rate_limit_remaining_header: str | None = None,
    error_message: str | None = None,
    key_index: int = 0,
    conn: sqlite3.Connection | None = None,
) -> None:
    own_conn = conn is None
    conn = conn or get_connection()
    try:
        def write(c):
            c.execute(
                "INSERT INTO api_usage_log "
                "(provider_name, capability, endpoint, status, http_status, latency_ms, "
                " rate_limit_remaining_header, error_message, key_index) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    provider_name,
                    capability,
                    endpoint,
                    status,
                    http_status,
                    latency_ms,
                    rate_limit_remaining_header,
                    error_message,
                    key_index,
                ),
            )

        try:
            write_with_retry(conn, write)
        except sqlite3.OperationalError:
            # A failure to RECORD a call must never destroy the call's RESULT.
            #
            # This is written from inside the orchestrator, so it runs after
            # every provider request in the platform - and an exception here
            # propagated all the way out and aborted the whole ingestion.
            # Measured: ingest_odds died 126 seconds in with "database is
            # locked" raised from this line, discarding prices already fetched,
            # at a moment when 6 of 388 upcoming fixtures had any price at all.
            # The response was paid for in quota and was sitting in memory.
            #
            # Losing a usage row means the rolling window under-counts slightly
            # and a provider could be allowed marginally over its budget. That
            # is a far smaller harm than throwing away fetched data, and it is
            # logged loudly rather than swallowed, so a systematic problem is
            # still visible.
            logger.error("could not record the %s call against quota - the call itself succeeded, "
                         "so usage is now slightly under-counted", provider_name, exc_info=True)
    finally:
        if own_conn:
            conn.close()


def usage_fraction(provider: Provider, conn: sqlite3.Connection | None = None) -> float:
    """How much of this provider's tightest window is already spent, 0.0-1.0.

    Lets a caller yield scarce budget to capabilities that only this provider
    can serve. Returns 0.0 for providers with no configured limit.
    """
    if not provider.limits:
        return 0.0
    own_conn = conn is None
    conn = conn or get_connection()
    try:
        n_keys = max(len(provider.all_api_keys), 1)
        worst = 0.0
        for limit in provider.limits:
            seconds = WINDOW_SECONDS[limit.window]
            row = conn.execute(
                "SELECT COUNT(*) AS c FROM api_usage_log "
                "WHERE provider_name = ? AND called_at >= datetime('now', ?)" + _NOT_BILLABLE,
                (provider.name, f"-{seconds} seconds", *NON_BILLABLE_STATUSES),
            ).fetchone()
            capacity = limit.max_requests * n_keys
            if capacity > 0:
                worst = max(worst, row["c"] / capacity)
        return min(worst, 1.0)
    finally:
        if own_conn:
            conn.close()


def remaining_quota_summary(provider: Provider, conn: sqlite3.Connection | None = None) -> dict:
    """Used-vs-max per configured window, for the /admin/providers page.

    Limits in providers.yaml are PER KEY, and has_remaining_quota() enforces
    them per key. This summary previously counted every key's calls together
    and compared that total against a single key's limit, so a provider with
    three keys legitimately showed "184/100" and "593/500" - alarming, and
    wrong. The capacity is max x number of keys, and the per-key breakdown is
    returned alongside so an individual key nearing its own ceiling is still
    visible.
    """
    own_conn = conn is None
    conn = conn or get_connection()
    try:
        n_keys = max(len(provider.all_api_keys), 1)
        out = {}
        for limit in provider.limits:
            seconds = WINDOW_SECONDS[limit.window]
            per_key = []
            for key_index in range(n_keys):
                row = conn.execute(
                    "SELECT COUNT(*) AS c FROM api_usage_log "
                    "WHERE provider_name = ? AND key_index = ? AND called_at >= datetime('now', ?)"
                    + _NOT_BILLABLE,
                    (provider.name, key_index, f"-{seconds} seconds", *NON_BILLABLE_STATUSES),
                ).fetchone()
                per_key.append(row["c"])
            out[limit.window] = {
                "used": sum(per_key),
                "max": limit.max_requests * n_keys,
                "per_key": per_key,
                "per_key_max": limit.max_requests,
                "n_keys": n_keys,
            }
        return out
    finally:
        if own_conn:
            conn.close()


def prune_old_logs(days: int = 35, conn: sqlite3.Connection | None = None) -> int:
    own_conn = conn is None
    conn = conn or get_connection()
    try:
        cur = conn.execute(
            "DELETE FROM api_usage_log WHERE called_at < datetime('now', ?)", (f"-{days} days",)
        )
        conn.commit()
        return cur.rowcount
    finally:
        if own_conn:
            conn.close()


class Timer:
    """Small helper so callers get latency_ms without repeating time.monotonic() boilerplate."""

    def __enter__(self):
        self._start = time.monotonic()
        return self

    def __exit__(self, *exc):
        self.elapsed_ms = (time.monotonic() - self._start) * 1000
