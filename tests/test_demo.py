import pytest

from llm_race.engine import race_prompt, run_suite
from llm_race.parse import load_suite
from llm_race.providers.demo import DEMO_MODELS, demo_output


@pytest.mark.asyncio
async def test_demo_race_records_telemetry() -> None:
    results = await race_prompt(
        "Explain the Raft consensus algorithm in three concise bullet points.",
        DEMO_MODELS,
        demo=True,
    )
    assert len(results) == 4
    for result in results:
        assert result.error is None
        assert result.output
        assert result.telemetry.ttft_ms is not None
        assert result.telemetry.latency_ms is not None
        assert result.telemetry.latency_ms >= result.telemetry.ttft_ms
        assert result.telemetry.tokens_per_sec is not None
        assert result.telemetry.cost_usd is not None


@pytest.mark.asyncio
async def test_demo_suite_assertions_pass() -> None:
    suite = load_suite("examples/coding_suite.yaml")
    report = await run_suite(suite, demo=True)
    assert report.cases
    for case in report.cases:
        for result in case.results:
            assert result.error is None
            assert result.assertions
            assert all(item.passed for item in result.assertions), [
                (item.type, item.detail) for item in result.assertions if not item.passed
            ]


def test_demo_output_is_prompt_aware() -> None:
    code = demo_output("openai/gpt-4o", "Write reverse_string please")
    assert "def reverse_string" in code
    payload = demo_output("xai/grok-3", "Extract invoice JSON")
    assert "invoice_id" in payload


def test_demo_raft_bullets_do_not_repeat_topic_at_sentence_end() -> None:
    prompt = "Explain the Raft consensus algorithm in three concise bullet points."
    for model in DEMO_MODELS:
        output = demo_output(model, prompt)
        assert output.count("Raft consensus algorithm") == 1, output
        for line in output.splitlines():
            assert not line.endswith("Raft consensus algorithm."), output
