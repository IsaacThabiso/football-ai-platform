"""Shared contract for the specialist agents.

These sit ON TOP of infrastructure that already exists rather than replacing
it. In particular, "try another provider when one is blocked" is NOT an agent
concern - core/orchestrator.py already routes by capability in priority order,
rotates a provider's own keys on 401/403/429, and refuses providers that are
out of quota. Agents call through that, so they inherit the fallback for free.

What agents add is judgement about WHICH work is worth doing for a given
fixture, and specialist retrieval that no single provider offers.

Two rules every agent obeys:

1. **Provenance is mandatory.** Every finding carries the provider and URL it
   came from. Anything an agent produces is attributable or it isn't stored.

2. **An agent never produces a probability.** Numbers that feed the model come
   from measured data only. An agent may retrieve, structure, summarise and
   judge, and its qualitative verdict is labelled as such - but the moment an
   LLM's guess becomes a probability, it is indistinguishable from a real one
   on the page, which is precisely the failure this codebase already suffered
   (every market miscalibrated by up to 42pp, silently). See CLAUDE.md.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Finding:
    """One attributable piece of retrieved information.

    `confidence` is stored as its own column rather than being formatted into
    `content`, so consumers can rank and filter on it in SQL instead of parsing
    it back out of prose.
    """
    kind: str
    title: str
    content: str
    source_provider: str | None = None
    source_url: str | None = None
    confidence: float | None = None


@dataclass
class AgentResult:
    agent: str
    ok: bool
    summary: str = ""
    findings: list[Finding] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)
    # Why the agent did nothing, when it did nothing. Surfaced rather than
    # swallowed, so "no lineup found" is distinguishable from "never ran".
    reason: str | None = None

    @property
    def stored_count(self) -> int:
        return len(self.findings)


class Agent:
    """Base class. Subclasses implement `should_run` and `run`."""

    name: str = "agent"
    description: str = ""

    def should_run(self, context: dict) -> bool:
        """Cheap check - is there work here worth spending quota on?"""
        return True

    def run(self, context: dict) -> AgentResult:
        raise NotImplementedError

    def _skip(self, reason: str) -> AgentResult:
        return AgentResult(agent=self.name, ok=False, reason=reason)
