from llm_race.assertions import evaluate_one, extract_json
from llm_race.models import AssertionSpec, RaceResult, Telemetry


def _result(output: str, latency: float = 120.0, cost: float | None = 0.001) -> RaceResult:
    return RaceResult(
        model="openai/gpt-4o-mini",
        provider="openai",
        output=output,
        telemetry=Telemetry(latency_ms=latency, cost_usd=cost, completion_tokens=8),
    )


def test_contains_and_not_contains() -> None:
    result = _result("def reverse_string(value): return value")
    assert evaluate_one(result, AssertionSpec("contains", "def reverse_string")).passed
    assert evaluate_one(result, AssertionSpec("not_contains", "TODO")).passed
    assert not evaluate_one(result, AssertionSpec("contains", "missing")).passed


def test_regex() -> None:
    result = _result("return value[::-1]")
    assert evaluate_one(result, AssertionSpec("regex", r"return\s+.+")).passed
    assert not evaluate_one(result, AssertionSpec("regex", r"^class ")).passed


def test_valid_json_from_fence() -> None:
    result = _result('Here you go:\n```json\n{"ok": true, "n": 1}\n```')
    assert extract_json(result.output) == {"ok": True, "n": 1}
    assert evaluate_one(result, AssertionSpec("valid_json")).passed


def test_json_keys() -> None:
    result = _result('{"invoice_id": "1842", "customer": "Ada", "total": 1, "paid": true}')
    spec = AssertionSpec("json_keys", ["invoice_id", "customer", "total", "paid"])
    assert evaluate_one(result, spec).passed
    missing = evaluate_one(result, AssertionSpec("json_keys", ["invoice_id", "tax"]))
    assert not missing.passed
    assert "tax" in missing.detail


def test_latency_and_cost_limits() -> None:
    result = _result("ok", latency=90, cost=0.002)
    assert evaluate_one(result, AssertionSpec("max_latency_ms", 100)).passed
    assert not evaluate_one(result, AssertionSpec("max_latency_ms", 50)).passed
    assert evaluate_one(result, AssertionSpec("max_cost_usd", 0.01)).passed
    assert not evaluate_one(result, AssertionSpec("max_cost_usd", 0.0001)).passed


def test_failed_model_fails_assertions() -> None:
    result = RaceResult(model="xai/grok-3-mini", provider="xai", error="timeout")
    outcome = evaluate_one(result, AssertionSpec("contains", "hello"))
    assert not outcome.passed
    assert "timeout" in outcome.detail


def test_json_schema_optional() -> None:
    result = _result('{"name": "raft", "year": 2026}')
    schema = {
        "type": "object",
        "required": ["name", "year"],
        "properties": {"name": {"type": "string"}, "year": {"type": "integer"}},
    }
    outcome = evaluate_one(result, AssertionSpec("json_schema", schema))
    assert outcome.passed
