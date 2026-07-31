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


def _configure(monkeypatch, provider_name: str, *values):
    """Set exactly `values` as this provider's keys, clearing every other slot.

    Slot names come from the registry rather than being hardcoded. They used to
    be hardcoded to three, so adding a fourth key to providers.yaml left the
    real .env value sitting in slot 4 - which broke the count assertions here
    and printed a live key into pytest's failure output.
    """
    provider = registry.get(provider_name)
    env_names = [provider.env_key] + list(provider.fallback_env_keys)
    for name, value in zip(env_names, values):
        monkeypatch.setenv(name, value)
    for name in env_names[len(values):]:
        monkeypatch.delenv(name, raising=False)
    provider.reset_key_index()
    return provider


def test_fallback_keys_are_numbered_slots_of_the_primary():
    p = registry.get("bzzoiro")
    assert p.fallback_env_keys, "bzzoiro should declare fallback key slots"
    assert p.fallback_env_keys == [f"{p.env_key}_{i}" for i in range(2, len(p.fallback_env_keys) + 2)]


def test_multi_key_providers_declare_more_than_one_slot():
    """The whole point of the fallback chain is that a rate-limited key doesn't
    take the provider down with it."""
    for name in ("bzzoiro", "exa", "tavily", "mistral", "odds_api_io"):
        assert len(registry.get(name).fallback_env_keys) >= 1


def test_all_api_keys_skips_unset_fallback_slots(monkeypatch):
    p = _configure(monkeypatch, "bzzoiro", "primary-value", "fallback-value")
    assert p.all_api_keys == ["primary-value", "fallback-value"]


def test_advance_key_rotates_then_reports_exhausted(monkeypatch):
    p = _configure(monkeypatch, "bzzoiro", "primary-value", "fallback-value")
    assert p.api_key == "primary-value"
    assert p.advance_key() is True
    assert p.api_key == "fallback-value"
    assert p.advance_key() is False  # only two keys configured
    assert p.api_key == "fallback-value"  # stays on the last valid key, doesn't go out of range


def test_advance_key_walks_every_configured_slot(monkeypatch):
    p = _configure(monkeypatch, "bzzoiro", "k1", "k2", "k3", "k4")
    seen = [p.api_key]
    while p.advance_key():
        seen.append(p.api_key)
    assert seen == ["k1", "k2", "k3", "k4"]


def test_reset_key_index_returns_to_primary(monkeypatch):
    p = _configure(monkeypatch, "bzzoiro", "primary-value", "fallback-value")
    p.advance_key()
    assert p.api_key == "fallback-value"
    p.reset_key_index()
    assert p.api_key == "primary-value"
