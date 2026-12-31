from __future__ import annotations

import json

import httpx
import pytest

from llm_race.engine import race_prompt, run_one
from llm_race.models import ModelRef
from llm_race.parse import parse_model_ref
from llm_race.providers.anthropic import AnthropicProvider
from llm_race.providers.base import GenerateRequest
from llm_race.providers.gemini import GeminiProvider
from llm_race.providers.openai_compat import OpenAICompatProvider
from tests.conftest import sse_response


@pytest.mark.asyncio
async def test_openai_compat_streaming(monkeypatch: pytest.MonkeyPatch, openai_sse: list[str]) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        payload = json.loads(request.content.decode())
        assert payload["stream"] is True
        assert payload["model"] == "gpt-4o-mini"
        return sse_response(openai_sse)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAICompatProvider("openai")
        chunks = [
            chunk
            async for chunk in provider.stream(
                parse_model_ref("openai/gpt-4o-mini"),
                GenerateRequest(prompt="hi"),
                client,
            )
        ]
    text = "".join(chunk.text for chunk in chunks)
    assert text == "Hello world"
    assert chunks[-2].prompt_tokens == 9
    assert chunks[-2].completion_tokens == 2


@pytest.mark.asyncio
async def test_anthropic_streaming(monkeypatch: pytest.MonkeyPatch, anthropic_sse: list[str]) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-api-key"] == "test-key"
        assert request.url.path.endswith("/v1/messages")
        return sse_response(anthropic_sse)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        chunks = [
            chunk
            async for chunk in AnthropicProvider().stream(
                ModelRef("anthropic", "claude-3-5-haiku", "anthropic/claude-3-5-haiku"),
                GenerateRequest(prompt="hi"),
                client,
            )
        ]
    assert "".join(chunk.text for chunk in chunks) == "Hello Claude"
    assert any(chunk.prompt_tokens == 11 for chunk in chunks)
    assert any(chunk.completion_tokens == 2 for chunk in chunks)


@pytest.mark.asyncio
async def test_gemini_streaming(monkeypatch: pytest.MonkeyPatch, gemini_sse: list[str]) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-api-key"] == "test-key"
        assert "streamGenerateContent" in str(request.url)
        return sse_response(gemini_sse)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        chunks = [
            chunk
            async for chunk in GeminiProvider().stream(
                parse_model_ref("google/gemini-2.0-flash"),
                GenerateRequest(prompt="hi"),
                client,
            )
        ]
    assert "".join(chunk.text for chunk in chunks) == "Hello Gemini"
    assert chunks[-1].completion_tokens == 2


@pytest.mark.asyncio
async def test_http_error_is_isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "nope"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await run_one(
            "openai/gpt-4o-mini",
            GenerateRequest(prompt="hi", timeout_s=5),
            demo=False,
            assertions=[],
            on_progress=None,
            client=client,
        )
    assert result.error is not None
    assert "401" in result.error


@pytest.mark.asyncio
async def test_missing_key_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    results = await race_prompt("hi", ["openai/gpt-4o-mini"], demo=False)
    assert results[0].error is not None
    assert "OPENAI_API_KEY" in results[0].error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_id", "env", "events"),
    [
        (
            "openrouter/openai/gpt-4o-mini",
            "OPENROUTER_API_KEY",
            [
                json.dumps({"choices": [{"delta": {"content": "Hel"}}]}),
                json.dumps(
                    {
                        "error": {"code": 502, "message": "Provider disconnected"},
                        "choices": [{"delta": {"content": ""}, "finish_reason": "error"}],
                    }
                ),
                "[DONE]",
            ],
        ),
        (
            "google/gemini-2.0-flash",
            "GEMINI_API_KEY",
            [
                json.dumps({"candidates": [{"content": {"parts": [{"text": "Hel"}]}}]}),
                json.dumps({"error": {"code": 500, "message": "Provider disconnected", "status": "INTERNAL"}}),
            ],
        ),
    ],
)
async def test_mid_stream_error_marks_result_failed(
    monkeypatch: pytest.MonkeyPatch, model_id: str, env: str, events: list[str]
) -> None:
    monkeypatch.setenv(env, "test-key")

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(events)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await run_one(
            model_id,
            GenerateRequest(prompt="hi", timeout_s=5),
            demo=False,
            assertions=[],
            on_progress=None,
            client=client,
        )
    assert result.error == "Provider disconnected"
    assert result.output == "Hel"
    assert result.telemetry.cost_usd is None
