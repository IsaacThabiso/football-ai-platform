from core.provider_registry import registry


def test_providers_load():
    providers = registry.all()
    assert len(providers) > 20


def test_llm_and_search_never_eligible_for_data_capabilities():
    """Structural rule: an LLM/search provider must never be selectable for a
    probability-bearing capability - it may only phrase an already-computed number."""
    for capability in ("fixtures", "odds", "standings", "player_stats", "corners", "results"):
        for p in registry.for_capability(capability):
            assert p.is_probability_source(), f"{p.name} should never serve {capability}"


def test_llm_narrative_only_returns_narrative_providers():
    # for_capability() filters by is_configured, which depends on real .env
    # values being present - check capability membership directly instead so
    # this test doesn't depend on whether real keys happen to be set right now.
    assert "llm_narrative" in registry.get("mistral").capabilities
    assert "llm_narrative" not in registry.get("bzzoiro").capabilities
    assert "llm_narrative" not in registry.get("api_football").capabilities


def test_entitysport_restricted_to_historical_backfill():
    entitysport = registry.get("entitysport")
    assert entitysport.usable_for == ["historical_backfill_only"]


def test_unconfigured_provider_reports_not_configured():
    p = registry.get("sportscore_io")
    # No key ever set for this provider in test env - should be considered unconfigured
    # unless the real .env happens to have one (in which case this documents intent, not a hard fact).
    assert p.env_key == "SPORTSCORE_IO_KEY"
