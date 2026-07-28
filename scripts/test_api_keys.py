"""Diagnostic: hits every provider's cheapest real endpoint and records what actually works.

This is what turns "never tested" / "unknown" providers into verified facts instead
of guesses, per the explicit ask to test every key's real limits before anything
depends on it. Every log/report line masks key values - never a full key anywhere.
"""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests

from core.provider_registry import registry
from core.quota_tracker import record_call

REPORTS_DIR = Path(__file__).resolve().parent.parent / "data" / "reports"
TIMEOUT_SECONDS = 10


def mask(value: str) -> str:
    if not value:
        return "<empty>"
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}...{value[-4:]}"


import urllib.parse


def build_request(provider):
    """Returns (method, url, headers, params, json_body) for a provider's test_endpoint."""
    headers = {}
    params = dict(provider.test_params or {})
    json_body = dict(provider.test_body) if provider.test_body else None
    method = provider.test_method or "GET"

    endpoint = provider.test_endpoint or "/"
    key = provider.api_key
    auth = provider.auth or {}
    auth_type = auth.get("type", "none")

    if auth_type == "path_segment":
        endpoint = endpoint.replace("{key}", key or "123")
    elif auth_type == "header" and key:
        headers[auth["name"]] = f"{auth.get('prefix', '')}{key}"
    elif auth_type == "query" and key:
        params[auth["name"]] = key
    elif auth_type == "body" and key:
        method = "POST"
        json_body = json_body or {}
        json_body[auth["name"]] = key
    elif auth_type == "rapidapi" and key:
        host = urllib.parse.urlparse(provider.base_url or "").netloc
        headers["X-RapidAPI-Key"] = key
        headers["X-RapidAPI-Host"] = host

    if provider.requires_user_agent:
        headers["User-Agent"] = (
            "football-ai-platform/1.0 (https://github.com/local/football-ai-platform; "
            "local research project) python-requests"
        )
        headers["Accept"] = "application/json"

    url = f"{provider.base_url or ''}{endpoint}"
    return method, url, headers, params, json_body


def verdict_for(provider, response, exc) -> str:
    if exc is not None:
        if isinstance(exc, requests.exceptions.Timeout):
            return "network_error"
        if isinstance(exc, requests.exceptions.ConnectionError):
            return "network_error"
        return "unknown_needs_manual_check"
    if response.status_code in (401, 403):
        return "auth_failed"
    if response.status_code == 404:
        return "not_found_404"
    if response.status_code == 429:
        return "rate_limited_immediately"
    if 200 <= response.status_code < 300:
        try:
            body = response.json()
            if not body:
                return "empty_response"
            return "confirmed_working"
        except ValueError:
            return "confirmed_working" if response.text.strip() else "empty_response"
    return "unknown_needs_manual_check"


def test_provider(provider) -> dict:
    result = {
        "provider": provider.name,
        "display_name": provider.display_name,
        "status_configured": provider.status,
    }

    if not provider.is_configured:
        result["verdict"] = "not_configured"
        result["note"] = "No key in .env - sign up and add the key to enable this provider."
        return result

    if not provider.test_endpoint:
        result["verdict"] = "not_configured"
        result["note"] = "No test_endpoint defined for this provider yet."
        return result

    method, url, headers, params, json_body = build_request(provider)
    result["endpoint_tested"] = provider.test_endpoint
    result["key_masked"] = mask(provider.api_key)

    exc = None
    response = None
    start = time.monotonic()
    try:
        response = requests.request(
            method, url, headers=headers, params=params, json=json_body, timeout=TIMEOUT_SECONDS
        )
    except requests.exceptions.RequestException as e:
        exc = e
    latency_ms = (time.monotonic() - start) * 1000

    result["latency_ms"] = round(latency_ms, 1)
    result["verdict"] = verdict_for(provider, response, exc)

    if response is not None:
        result["http_status"] = response.status_code
        rate_headers = {
            k: v for k, v in response.headers.items() if "rate" in k.lower() or "limit" in k.lower() or "quota" in k.lower()
        }
        result["rate_limit_headers"] = rate_headers
        result["body_snippet"] = response.text[:200]
        record_call(
            provider.name, capability="diagnostic_test", status="ok" if result["verdict"] == "confirmed_working" else "error",
            endpoint=provider.test_endpoint, http_status=response.status_code, latency_ms=latency_ms,
            rate_limit_remaining_header=json.dumps(rate_headers) if rate_headers else None,
        )
    else:
        result["error_message"] = str(exc)
        record_call(
            provider.name, capability="diagnostic_test", status="timeout" if isinstance(exc, requests.exceptions.Timeout) else "error",
            endpoint=provider.test_endpoint, latency_ms=latency_ms, error_message=str(exc),
        )

    return result


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    print(f"{'PROVIDER':<20} {'VERDICT':<26} {'LATENCY':>10}  NOTES")
    print("-" * 80)
    for provider in sorted(registry.all(), key=lambda p: p.priority):
        r = test_provider(provider)
        results.append(r)
        latency = f"{r.get('latency_ms', 0):.0f}ms" if "latency_ms" in r else "-"
        note = r.get("note", "") or r.get("error_message", "") or ""
        print(f"{r['provider']:<20} {r['verdict']:<26} {latency:>10}  {note[:60]}")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = REPORTS_DIR / f"api_key_test_{timestamp}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"tested_at": timestamp, "results": results}, f, indent=2)
    print(f"\nFull report written to {out_path}")

    working = [r["provider"] for r in results if r["verdict"] == "confirmed_working"]
    not_working = [r["provider"] for r in results if r["verdict"] not in ("confirmed_working", "not_configured")]
    not_configured = [r["provider"] for r in results if r["verdict"] == "not_configured"]
    print(f"\n{len(working)} confirmed working, {len(not_working)} failing, {len(not_configured)} not configured.")
    if not_working:
        print("Needs attention:", ", ".join(not_working))


if __name__ == "__main__":
    main()
