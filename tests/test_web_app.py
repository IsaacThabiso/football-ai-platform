"""The web tier as a whole: does it boot, and does every page return a page.

No test created the Flask app at all before this, and the cost of that gap was
concrete. `/star-predictions` renders an LLM analyst over retrieved context, but
`create_app()` never imported `ingestion.providers`, so `core.orchestrator`'s
client table was empty in the web process and every call returned
`no_provider_available`. Four working LLM providers were configured. The page
said "AI analysis unavailable" and nothing failed loudly, because the scheduler
- which imports the adapters transitively through the ingestion pipelines - was
fine, and the scheduler is what the tests covered.

These tests are deliberately shallow. They assert the things whose absence is
silent: adapters registered, routes reachable, no 500s.
"""

import sys

import pytest

from app.main import create_app


@pytest.fixture(scope="module")
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_provider_adapters_are_registered_in_the_web_process():
    """The web tier can call providers, so it must have adapters loaded.

    Asserted through the orchestrator's own registry rather than by checking
    that a particular import statement exists, so any future wiring that
    achieves the same thing still passes.
    """
    create_app()
    from core.orchestrator import registered_providers

    assert registered_providers(), (
        "no provider adapters registered in the web process - orchestrator.call() "
        "will return no_provider_available for every capability"
    )


@pytest.mark.parametrize("capability", ["llm_narrative", "web_search", "news"])
def test_web_facing_capabilities_have_a_usable_adapter(capability):
    """Every capability a route can request resolves to a registered client.

    A provider advertising a capability in providers.yaml is not enough - the
    orchestrator skips any candidate with no adapter, and if that empties the
    candidate list the caller gets `no_provider_available` with no error logged
    anywhere.
    """
    create_app()
    from core.orchestrator import registered_providers
    from core.provider_registry import registry

    advertised = {p.name for p in registry.for_capability(capability)}
    assert advertised, f"no provider advertises {capability}"
    assert advertised & set(registered_providers()), (
        f"{capability} is advertised by {sorted(advertised)} but none of them has a "
        f"registered adapter, so every request for it fails as no_provider_available"
    )


def _get_routes(app):
    return sorted({
        str(r) for r in app.url_map.iter_rules()
        if "GET" in r.methods and "<" not in str(r) and "static" not in str(r)
    })


def test_every_get_route_responds_without_a_server_error():
    """A 500 on any page is a bug; a 200 with an empty result set is not.

    Runs against the real database, because the failure mode this guards against
    - a template referencing a field the route stopped passing, or a query
    against a column that moved - only appears with real data shapes.
    """
    app = create_app()
    app.config["TESTING"] = True
    failures = []
    with app.test_client() as c:
        for route in _get_routes(app):
            response = c.get(route)
            if response.status_code >= 500:
                failures.append(f"{route} -> {response.status_code}")
    assert not failures, "routes returned a server error: " + ", ".join(failures)


def test_the_app_boots_when_scikit_learn_cannot_be_imported():
    """A training library must not be able to take the whole site down.

    scikit-learn is needed to FIT a model. It is not needed to read a stored
    prediction out of SQLite, which is what almost every route here does - yet a
    module-level import in models/base_market_model.py put it on the import path
    of `create_app()`, so when it failed, every page failed with it, along with
    the scheduler and all of its ingestion jobs.

    That happened for real: Windows Smart App Control began enforcing and
    blocked scikit-learn's unsigned native extensions, and the platform stopped
    booting over a library the pages being served never needed.

    Simulated here by making the import fail, so this keeps holding on Linux
    where the real import succeeds and the regression would otherwise be
    invisible.
    """
    import builtins

    real_import = builtins.__import__

    def refuse_sklearn(name, *args, **kwargs):
        if name == "sklearn" or name.startswith("sklearn."):
            raise ImportError("blocked for this test")
        return real_import(name, *args, **kwargs)

    # Drop any cached copy, or the patched __import__ is never consulted.
    cached = {k: v for k, v in sys.modules.items() if k == "sklearn" or k.startswith("sklearn.")}
    for name in cached:
        del sys.modules[name]

    builtins.__import__ = refuse_sklearn
    try:
        app = create_app()
        app.config["TESTING"] = True
        with app.test_client() as c:
            failures = [f"{r} -> {c.get(r).status_code}"
                        for r in _get_routes(app) if c.get(r).status_code >= 500]
        assert not failures, f"routes died without scikit-learn: {failures}"
    finally:
        builtins.__import__ = real_import
        sys.modules.update(cached)


def test_pages_do_not_render_a_traceback_into_the_body():
    """Flask can return 200 with an error baked into the HTML.

    A route that catches its own exception and renders the message still counts
    as broken to whoever is reading the page.
    """
    app = create_app()
    app.config["TESTING"] = True
    markers = ("Traceback (most recent call last)", "jinja2.exceptions", "UndefinedError")
    offenders = []
    with app.test_client() as c:
        for route in _get_routes(app):
            body = c.get(route).get_data(as_text=True)
            if any(m in body for m in markers):
                offenders.append(route)
    assert not offenders, f"error text rendered into the page body on: {offenders}"
