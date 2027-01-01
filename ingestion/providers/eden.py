"""Eden AI - an LLM router, joining Mistral and Gemini in the narrative pool.

Eden AI is not a sports provider. It is a unified API in front of 500+ models
from OpenAI, Anthropic, Mistral, Google and others, plus OCR, speech and
translation. Here it serves exactly one capability: `llm_narrative`.

That capability can never produce a number. core/provider_registry.py enforces
structurally - not by convention - that a provider whose only capabilities are
llm_narrative/web_search/news/reference_info is never selected for a
probability-bearing one. An LLM may phrase a probability this platform already
computed; it may never invent one. (CLAUDE.md, hard rule.)

Its practical value is redundancy: if Mistral and Gemini both fail, match
narratives keep rendering. Both currently sit unmetered at 0% usage, so this is
insurance rather than capacity.

Routing note: Eden takes the target model in the request body under
`providers`, so the model is chosen per call rather than baked into the base
URL. Defaults to a small fast model - narrative generation here is short-form
and does not need a frontier model.
"""

from ingestion.providers.base import BaseProviderAdapter

# Cheap and quick. Match narratives are a few sentences over numbers that are
# already decided elsewhere, so paying for a larger model buys nothing.
DEFAULT_PROVIDERS = "mistral"


class EdenAdapter(BaseProviderAdapter):
    provider_name = "eden"

    def fetch_llm_narrative(self, prompt: str, providers: str = DEFAULT_PROVIDERS,
                            max_tokens: int = 512, **_):
        """One completion. Returns the generated text, or None if Eden returned
        nothing usable for the requested sub-provider."""
        body = {
            "providers": providers,
            "text": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.2,
        }
        data = self._request("POST", "/v2/text/generation", json_body=body)
        if not isinstance(data, dict):
            return None
        # Eden keys its response by sub-provider name, so the answer is nested
        # one level deeper than every other LLM adapter here.
        for name in providers.split(","):
            entry = data.get(name.strip())
            if isinstance(entry, dict) and entry.get("generated_text"):
                return entry["generated_text"]
        return None
