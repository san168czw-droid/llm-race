"""Provider registry."""

from __future__ import annotations

from llm_race.models import ModelRef
from llm_race.providers.anthropic import AnthropicProvider
from llm_race.providers.base import GenerateRequest, Provider, ProviderError
from llm_race.providers.demo import DEMO_MODELS, DemoProvider
from llm_race.providers.gemini import GeminiProvider
from llm_race.providers.openai_compat import PROVIDER_DEFAULTS, OpenAICompatProvider

OPENAI_COMPAT_PROVIDERS = set(PROVIDER_DEFAULTS)


def get_provider(model: ModelRef, *, demo: bool = False) -> Provider:
    if demo or model.provider == "demo":
        return DemoProvider()
    if model.provider in OPENAI_COMPAT_PROVIDERS:
        return OpenAICompatProvider(model.provider)
    if model.provider == "anthropic":
        return AnthropicProvider()
    if model.provider in {"google", "gemini"}:
        return GeminiProvider()
    raise ProviderError(
        f"Unsupported provider '{model.provider}'. "
        "Use openai, xai, deepseek, minimax, cerebras, openrouter, ollama, vllm, "
        "anthropic, or google."
    )


__all__ = [
    "DEMO_MODELS",
    "GenerateRequest",
    "Provider",
    "ProviderError",
    "get_provider",
]
