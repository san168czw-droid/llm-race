from pathlib import Path

import pytest

from llm_race.parse import SuiteError, load_suite, parse_model_ref, parse_suite_dict


def test_parse_model_ref_defaults_to_openai() -> None:
    ref = parse_model_ref("gpt-4o-mini")
    assert ref.provider == "openai"
    assert ref.raw == "openai/gpt-4o-mini"


def test_gemini_alias() -> None:
    ref = parse_model_ref("gemini/gemini-2.0-flash")
    assert ref.provider == "google"
    assert ref.model == "gemini-2.0-flash"


def test_load_example_suites() -> None:
    coding = load_suite(Path("examples/coding_suite.yaml"))
    extraction = load_suite(Path("examples/json_extraction.yaml"))
    assert coding.cases[0].id == "reverse-string"
    assert extraction.cases[0].assertions[0].type == "valid_json"


def test_invalid_suite_raises() -> None:
    with pytest.raises(SuiteError):
        parse_suite_dict({"name": "broken", "models": [], "cases": []})
