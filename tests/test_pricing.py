from llm_race.pricing import estimate_cost_usd, lookup_price
from llm_race.tokens import estimate_tokens


def test_known_model_cost() -> None:
    cost = estimate_cost_usd("openai/gpt-4o-mini", prompt_tokens=1_000_000, completion_tokens=1_000_000)
    assert cost == 0.75


def test_unknown_model_returns_none() -> None:
    assert lookup_price("acme/unknown-model") is None
    assert estimate_cost_usd("acme/unknown-model", 10, 10) is None


def test_local_wildcard_is_free() -> None:
    assert estimate_cost_usd("ollama/llama3.2", 1000, 1000) == 0.0


def test_nested_openrouter_id_falls_back() -> None:
    price = lookup_price("openrouter/openai/gpt-4o-mini")
    assert price is not None
    assert price.input_per_million == 0.15


def test_estimate_tokens_counts_cjk_and_words() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("hello world") >= 2
    assert estimate_tokens("共识算法") == 4
