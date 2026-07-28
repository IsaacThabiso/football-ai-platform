"""Shared implementation for the OpenAI-chat-completions-compatible LLM providers
(Mistral, OpenRouter, Groq, NVIDIA, Perplexity all speak this dialect).

HARD RULE: these adapters only ever return narrative TEXT. They must never be
asked to produce, and never used as the source of, a prediction probability -
that's enforced structurally in core/provider_registry.py (llm_narrative is a
non-data capability), this is just the corresponding implementation-side note.
"""

from ingestion.providers.base import BaseProviderAdapter


class OpenAICompatibleAdapter(BaseProviderAdapter):
    default_model: str = ""

    def fetch_llm_narrative(self, prompt: str, model: str | None = None, max_tokens: int = 300, **_) -> str:
        body = {
            "model": model or self.default_model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
        }
        data = self._request("POST", "/chat/completions", json_body=body)
        choices = (data or {}).get("choices") or []
        if not choices:
            return ""
        return choices[0].get("message", {}).get("content", "").strip()


class MistralAdapter(OpenAICompatibleAdapter):
    provider_name = "mistral"
    default_model = "mistral-small-latest"


class GroqAdapter(OpenAICompatibleAdapter):
    provider_name = "groq"
    default_model = "llama-3.1-8b-instant"


class NvidiaAdapter(OpenAICompatibleAdapter):
    provider_name = "nvidia"
    default_model = "meta/llama-3.1-8b-instruct"


class PerplexityAdapter(OpenAICompatibleAdapter):
    provider_name = "perplexity"
    default_model = "sonar"


class OpenRouterAdapter(OpenAICompatibleAdapter):
    provider_name = "openrouter"
    # Free-tier models to try in order, matching the legacy ai_service.py fallback.
    FREE_MODELS = [
        "deepseek/deepseek-chat-v3.1:free",
        "meta-llama/llama-3.3-70b-instruct:free",
        "qwen/qwen-2.5-72b-instruct:free",
    ]

    def fetch_llm_narrative(self, prompt: str, model: str | None = None, max_tokens: int = 300, **_) -> str:
        models_to_try = [model] if model else self.FREE_MODELS
        last_error = None
        for m in models_to_try:
            try:
                return super().fetch_llm_narrative(prompt, model=m, max_tokens=max_tokens)
            except Exception as e:
                last_error = e
                continue
        if last_error:
            raise last_error
        return ""
