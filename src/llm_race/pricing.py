"""Editable USD pricing table used for estimated race cost.

Prices are dollars per 1 million tokens. Update this file when vendors change
list prices. Unknown models return ``None`` so reports can show a dash instead
of a guessed number.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ModelPrice:
    input_per_million: float
    output_per_million: float


# Keys are matched case-insensitively against ``provider/model`` and bare model ids.
PRICING: dict[str, ModelPrice] = {
    # OpenAI
    "openai/gpt-4o": ModelPrice(2.50, 10.00),
    "openai/gpt-4o-mini": ModelPrice(0.15, 0.60),
    "openai/gpt-4.1": ModelPrice(2.00, 8.00),
    "openai/gpt-4.1-mini": ModelPrice(0.40, 1.60),
    "openai/gpt-4.1-nano": ModelPrice(0.10, 0.40),
    "openai/o4-mini": ModelPrice(1.10, 4.40),
    "gpt-4o": ModelPrice(2.50, 10.00),
    "gpt-4o-mini": ModelPrice(0.15, 0.60),
    # Anthropic
    "anthropic/claude-sonnet-4": ModelPrice(3.00, 15.00),
    "anthropic/claude-3-5-sonnet": ModelPrice(3.00, 15.00),
    "anthropic/claude-3-5-haiku": ModelPrice(0.80, 4.00),
    "anthropic/claude-3-haiku": ModelPrice(0.25, 1.25),
    "claude-sonnet-4": ModelPrice(3.00, 15.00),
    "claude-3-5-sonnet-latest": ModelPrice(3.00, 15.00),
    # xAI
    "xai/grok-3": ModelPrice(3.00, 15.00),
    "xai/grok-3-mini": ModelPrice(0.30, 0.50),
    "xai/grok-2": ModelPrice(2.00, 10.00),
    "grok-3": ModelPrice(3.00, 15.00),
    "grok-3-mini": ModelPrice(0.30, 0.50),
    # DeepSeek
    "deepseek/deepseek-chat": ModelPrice(0.27, 1.10),
    "deepseek/deepseek-reasoner": ModelPrice(0.55, 2.19),
    "deepseek-chat": ModelPrice(0.27, 1.10),
    # Google
    "google/gemini-2.5-flash": ModelPrice(0.15, 0.60),
    "google/gemini-2.5-pro": ModelPrice(1.25, 10.00),
    "google/gemini-2.0-flash": ModelPrice(0.10, 0.40),
    "google/gemini-1.5-flash": ModelPrice(0.075, 0.30),
    "gemini-2.5-flash": ModelPrice(0.15, 0.60),
    "gemini-2.0-flash": ModelPrice(0.10, 0.40),
    # MiniMax
    "minimax/minimax-text-01": ModelPrice(0.20, 1.10),
    "minimax/abab6.5s-chat": ModelPrice(0.20, 1.10),
    # Cerebras
    "cerebras/llama-3.3-70b": ModelPrice(0.85, 1.20),
    "cerebras/llama3.1-8b": ModelPrice(0.10, 0.10),
    # OpenRouter passthrough examples
    "openrouter/openai/gpt-4o-mini": ModelPrice(0.15, 0.60),
    "openrouter/anthropic/claude-3.5-sonnet": ModelPrice(3.00, 15.00),
    # Local servers are treated as zero marginal API cost.
    "ollama/*": ModelPrice(0.0, 0.0),
    "vllm/*": ModelPrice(0.0, 0.0),
}


def lookup_price(model_id: str) -> ModelPrice | None:
    """Return list pricing for a model id, if known."""
    key = model_id.strip().lower()
    if key in PRICING:
        return PRICING[key]
    if "/" in key:
        provider, _, rest = key.partition("/")
        wildcard = f"{provider}/*"
        if wildcard in PRICING:
            return PRICING[wildcard]
        if rest in PRICING:
            return PRICING[rest]
        # openrouter/openai/gpt-4o-mini -> openai/gpt-4o-mini
        if "/" in rest and rest in PRICING:
            return PRICING[rest]
        nested = rest.split("/", 1)[-1]
        if nested in PRICING:
            return PRICING[nested]
    return None


def estimate_cost_usd(
    model_id: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float | None:
    """Estimate request cost in USD from token usage and the pricing table."""
    price = lookup_price(model_id)
    if price is None:
        return None
    cost = (
        prompt_tokens * price.input_per_million + completion_tokens * price.output_per_million
    ) / 1_000_000
    return round(cost, 8)
