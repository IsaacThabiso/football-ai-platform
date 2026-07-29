"""Loads config/providers.yaml into typed Provider objects.

Hard structural rule: providers whose capability set is entirely made up of
llm_narrative/web_search/news/reference_info can never be returned for a
probability-bearing capability request. This is enforced here, not just by
convention in the YAML - an LLM must never become the source of a prediction
number, only its explanation text.
"""

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from core.settings import settings

NON_DATA_CAPABILITIES = {"llm_narrative", "web_search", "news", "reference_info"}

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "providers.yaml"


@dataclass
class RateLimit:
    window: str
    max_requests: int


@dataclass
class Provider:
    name: str
    display_name: str
    env_key: str | None
    base_url: str | None
    auth: dict
    capabilities: list[str] = field(default_factory=list)
    limits: list[RateLimit] = field(default_factory=list)
    priority: int = 100
    status: str = "untested"
    test_endpoint: str | None = None
    test_method: str | None = None
    test_params: dict | None = None
    test_body: dict | None = None
    league_restriction: list[str] | None = None
    usable_for: list[str] | None = None
    requires_user_agent: bool = False
    notes: str = ""
    fallback_env_keys: list[str] = field(default_factory=list)
    _active_key_index: int = field(default=0, repr=False, compare=False)

    @property
    def all_api_keys(self) -> list[str]:
        """Non-empty keys in order: primary first, then configured fallbacks."""
        keys = []
        if self.env_key:
            primary = settings.env_key_for(self.env_key)
            if primary:
                keys.append(primary)
        for fallback_env in self.fallback_env_keys:
            value = settings.env_key_for(fallback_env)
            if value:
                keys.append(value)
        return keys

    @property
    def active_key_index(self) -> int:
        return self._active_key_index

    def reset_key_index(self) -> None:
        """Called at the start of each fresh call to this provider, so a prior
        call's key rotation never leaks into an unrelated later call."""
        self._active_key_index = 0

    def advance_key(self) -> bool:
        """Move to the next configured key. Returns False if none remain."""
        if self._active_key_index + 1 < len(self.all_api_keys):
            self._active_key_index += 1
            return True
        return False

    @property
    def api_key(self) -> str:
        keys = self.all_api_keys
        if not keys:
            return ""
        return keys[min(self._active_key_index, len(keys) - 1)]

    @property
    def is_configured(self) -> bool:
        return self.env_key is None or bool(self.api_key)

    def has_capability(self, capability: str) -> bool:
        return capability in self.capabilities

    def is_probability_source(self) -> bool:
        """False if every capability this provider offers is non-data (LLM/search/news)."""
        return any(c not in NON_DATA_CAPABILITIES for c in self.capabilities)

    def is_eligible_for(self, capability: str) -> bool:
        if not self.has_capability(capability):
            return False
        if capability not in NON_DATA_CAPABILITIES and not self.is_probability_source():
            return False
        if self.status not in ("active", "best_effort"):
            return False
        if not self.is_configured:
            return False
        return True


class ProviderRegistry:
    def __init__(self, config_path: Path | None = None):
        self._providers: dict[str, Provider] = {}
        self._load(config_path or DEFAULT_CONFIG_PATH)

    def _load(self, path: Path) -> None:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        for name, cfg in (data.get("providers") or {}).items():
            limits = [RateLimit(**lim) for lim in cfg.get("limits", [])]
            self._providers[name] = Provider(
                name=name,
                display_name=cfg.get("display_name", name),
                env_key=cfg.get("env_key"),
                base_url=cfg.get("base_url"),
                auth=cfg.get("auth", {}) or {},
                capabilities=cfg.get("capabilities", []) or [],
                limits=limits,
                priority=cfg.get("priority", 100),
                status=cfg.get("status", "untested"),
                test_endpoint=cfg.get("test_endpoint"),
                test_method=cfg.get("test_method"),
                test_params=cfg.get("test_params"),
                test_body=cfg.get("test_body"),
                league_restriction=cfg.get("league_restriction"),
                usable_for=cfg.get("usable_for"),
                requires_user_agent=cfg.get("requires_user_agent", False),
                notes=cfg.get("notes", ""),
                fallback_env_keys=cfg.get("fallback_env_keys", []) or [],
            )

    def get(self, name: str) -> Provider:
        return self._providers[name]

    def all(self) -> list[Provider]:
        return list(self._providers.values())

    def for_capability(self, capability: str) -> list[Provider]:
        """Priority-sorted providers eligible for a capability (no league/quota filtering - see orchestrator)."""
        candidates = [p for p in self._providers.values() if p.is_eligible_for(capability)]
        candidates.sort(key=lambda p: p.priority)
        return candidates


registry = ProviderRegistry()
