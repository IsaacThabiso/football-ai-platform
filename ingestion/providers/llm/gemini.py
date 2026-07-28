"""Gemini - narrative/explanation only, same hard rule as ingestion/providers/llm/openai_compatible.py."""

from ingestion.providers.base import BaseProviderAdapter


class GeminiAdapter(BaseProviderAdapter):
    provider_name = "gemini"
    default_model = "gemini-2.0-flash"

    def fetch_llm_narrative(self, prompt: str, model: str | None = None, max_tokens: int = 300, **_) -> str:
        model = model or self.default_model
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"maxOutputTokens": max_tokens},
        }
        data = self._request("POST", f"/models/{model}:generateContent", json_body=body)
        candidates = (data or {}).get("candidates") or []
        if not candidates:
            return ""
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts).strip()
