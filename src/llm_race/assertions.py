"""Built-in evaluators for YAML suites and single-prompt checks."""

from __future__ import annotations

import json
import re
from typing import Any

from llm_race.models import AssertionResult, AssertionSpec, RaceResult

SUPPORTED_ASSERTIONS = {
    "contains",
    "not_contains",
    "regex",
    "valid_json",
    "json_keys",
    "json_schema",
    "max_latency_ms",
    "max_cost_usd",
}


class AssertionError_(ValueError):
    """Raised when an assertion spec is unknown or malformed."""


def evaluate_assertions(result: RaceResult, specs: list[AssertionSpec]) -> list[AssertionResult]:
    return [evaluate_one(result, spec) for spec in specs]


def evaluate_one(result: RaceResult, spec: AssertionSpec) -> AssertionResult:
    kind = spec.type.strip().lower()
    if kind not in SUPPORTED_ASSERTIONS:
        return AssertionResult(
            type=kind,
            passed=False,
            detail=f"Unknown assertion type '{spec.type}'",
            name=spec.name,
        )
    if result.error:
        return AssertionResult(
            type=kind,
            passed=False,
            detail=f"Skipped because the model failed: {result.error}",
            name=spec.name,
        )
    try:
        passed, detail = _DISPATCH[kind](result, spec.value)
    except Exception as exc:  # noqa: BLE001 - assertion failures should not crash a race
        passed, detail = False, str(exc)
    return AssertionResult(type=kind, passed=passed, detail=detail, name=spec.name)


def _contains(result: RaceResult, value: Any) -> tuple[bool, str]:
    needle = _require_str(value, "contains")
    ok = needle in result.output
    return ok, "found" if ok else f"missing substring {needle!r}"


def _not_contains(result: RaceResult, value: Any) -> tuple[bool, str]:
    needle = _require_str(value, "not_contains")
    ok = needle not in result.output
    return ok, "absent" if ok else f"unexpected substring {needle!r}"


def _regex(result: RaceResult, value: Any) -> tuple[bool, str]:
    pattern = _require_str(value, "regex")
    match = re.search(pattern, result.output, flags=re.MULTILINE)
    return (True, "matched") if match else (False, f"pattern did not match: {pattern}")


def _valid_json(result: RaceResult, value: Any) -> tuple[bool, str]:
    del value
    parsed = extract_json(result.output)
    if parsed is None:
        return False, "output is not valid JSON"
    return True, "valid JSON"


def _json_keys(result: RaceResult, value: Any) -> tuple[bool, str]:
    keys = _require_keys(value)
    parsed = extract_json(result.output)
    if not isinstance(parsed, dict):
        return False, "output is not a JSON object"
    missing = [key for key in keys if key not in parsed]
    if missing:
        return False, f"missing keys: {', '.join(missing)}"
    return True, "all keys present"


def _json_schema(result: RaceResult, value: Any) -> tuple[bool, str]:
    if not isinstance(value, dict):
        return False, "json_schema requires a mapping value"
    parsed = extract_json(result.output)
    if parsed is None:
        return False, "output is not valid JSON"
    try:
        import jsonschema
    except ImportError:
        return False, "jsonschema is not installed; pip install 'llm-race[schema]'"
    try:
        jsonschema.validate(parsed, value)
    except jsonschema.ValidationError as exc:
        return False, exc.message
    return True, "schema matched"


def _max_latency_ms(result: RaceResult, value: Any) -> tuple[bool, str]:
    limit = _require_number(value, "max_latency_ms")
    latency = result.telemetry.latency_ms
    if latency is None:
        return False, "latency was not recorded"
    ok = latency <= limit
    return ok, f"{latency:.1f} ms <= {limit:.1f} ms" if ok else f"{latency:.1f} ms > {limit:.1f} ms"


def _max_cost_usd(result: RaceResult, value: Any) -> tuple[bool, str]:
    limit = _require_number(value, "max_cost_usd")
    cost = result.telemetry.cost_usd
    if cost is None:
        return False, "cost is unknown for this model"
    ok = cost <= limit
    return ok, f"${cost:.6f} <= ${limit:.6f}" if ok else f"${cost:.6f} > ${limit:.6f}"


_DISPATCH = {
    "contains": _contains,
    "not_contains": _not_contains,
    "regex": _regex,
    "valid_json": _valid_json,
    "json_keys": _json_keys,
    "json_schema": _json_schema,
    "max_latency_ms": _max_latency_ms,
    "max_cost_usd": _max_cost_usd,
}


def extract_json(text: str) -> Any | None:
    """Parse JSON from a raw model response, including fenced code blocks."""
    stripped = text.strip()
    if not stripped:
        return None
    candidates = [stripped]
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", stripped, flags=re.IGNORECASE)
    if fenced:
        candidates.insert(0, fenced.group(1).strip())
    start_obj = stripped.find("{")
    start_arr = stripped.find("[")
    starts = [index for index in (start_obj, start_arr) if index >= 0]
    if starts:
        start = min(starts)
        end_obj = stripped.rfind("}")
        end_arr = stripped.rfind("]")
        end = max(end_obj, end_arr)
        if end > start:
            candidates.append(stripped[start : end + 1])
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def _require_str(value: Any, kind: str) -> str:
    if not isinstance(value, str) or value == "":
        raise AssertionError_(f"{kind} requires a non-empty string value")
    return value


def _require_number(value: Any, kind: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AssertionError_(f"{kind} requires a numeric value")
    return float(value)


def _require_keys(value: Any) -> list[str]:
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return list(value)
    raise AssertionError_("json_keys requires a list of key names")
