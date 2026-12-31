"""Parse provider/model identifiers and YAML suite files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from llm_race.models import AssertionSpec, CaseSpec, ModelRef, SuiteSpec

KNOWN_PROVIDERS = {
    "openai",
    "xai",
    "deepseek",
    "minimax",
    "cerebras",
    "openrouter",
    "ollama",
    "vllm",
    "anthropic",
    "google",
    "gemini",
    "demo",
}


class SuiteError(ValueError):
    """Raised when a YAML suite file is invalid."""


def parse_model_ref(value: str) -> ModelRef:
    raw = value.strip()
    if not raw:
        raise ValueError("Model id cannot be empty")
    if "/" not in raw:
        return ModelRef(provider="openai", model=raw, raw=f"openai/{raw}")
    provider, _, model = raw.partition("/")
    provider = provider.lower()
    if provider == "gemini":
        provider = "google"
    if not model:
        raise ValueError(f"Model id is missing a model name: {value}")
    return ModelRef(provider=provider, model=model, raw=f"{provider}/{model}")


def load_suite(path: str | Path) -> SuiteSpec:
    suite_path = Path(path)
    if not suite_path.is_file():
        raise SuiteError(f"Suite file not found: {suite_path}")
    try:
        data = yaml.safe_load(suite_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise SuiteError(f"Invalid YAML in {suite_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise SuiteError("Suite YAML must be a mapping")
    return parse_suite_dict(data, source=str(suite_path))


def parse_suite_dict(data: dict[str, Any], source: str = "<suite>") -> SuiteSpec:
    name = str(data.get("name") or Path(source).stem)
    models = data.get("models") or []
    if not isinstance(models, list) or not models:
        raise SuiteError(f"{source}: 'models' must be a non-empty list")
    cases_raw = data.get("cases") or data.get("tests") or []
    if not isinstance(cases_raw, list) or not cases_raw:
        raise SuiteError(f"{source}: 'cases' must be a non-empty list")

    cases: list[CaseSpec] = []
    for index, item in enumerate(cases_raw, start=1):
        if not isinstance(item, dict):
            raise SuiteError(f"{source}: case #{index} must be a mapping")
        prompt = item.get("prompt")
        if not prompt or not isinstance(prompt, str):
            raise SuiteError(f"{source}: case #{index} is missing a string 'prompt'")
        case_id = str(item.get("id") or f"case-{index}")
        assertions = [_parse_assertion(entry, source, case_id) for entry in item.get("assertions") or []]
        cases.append(
            CaseSpec(
                id=case_id,
                prompt=prompt,
                assertions=assertions,
                system=item.get("system"),
                max_tokens=item.get("max_tokens"),
                temperature=item.get("temperature"),
            )
        )

    return SuiteSpec(
        name=name,
        models=[str(model) for model in models],
        cases=cases,
        system=data.get("system"),
        max_tokens=data.get("max_tokens"),
        temperature=data.get("temperature"),
    )


def _parse_assertion(entry: Any, source: str, case_id: str) -> AssertionSpec:
    if isinstance(entry, str):
        return AssertionSpec(type=entry)
    if not isinstance(entry, dict) or "type" not in entry:
        raise SuiteError(f"{source}: case '{case_id}' has an invalid assertion: {entry!r}")
    return AssertionSpec(
        type=str(entry["type"]),
        value=entry.get("value", entry.get("keys", entry.get("pattern"))),
        name=entry.get("name"),
    )
