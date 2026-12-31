import asyncio
import time

import pytest

import llm_race.engine as engine
from llm_race.models import StreamChunk
from llm_race.providers.base import GenerateRequest


class _ScriptedProvider:
    name = "scripted"

    def __init__(self, chunks: list[str], delay_s: float) -> None:
        self.chunks = chunks
        self.delay_s = delay_s

    async def stream(self, model, request, client):
        for text in self.chunks:
            await asyncio.sleep(self.delay_s)
            yield StreamChunk(text=text)
        yield StreamChunk(done=True)


async def _run(monkeypatch: pytest.MonkeyPatch, provider: _ScriptedProvider, timeout_s: float = 5.0):
    monkeypatch.setattr(engine, "get_provider", lambda ref, demo=False: provider)
    return await engine.run_one(
        "openai/gpt-4o",
        GenerateRequest(prompt="hi", timeout_s=timeout_s),
        demo=False,
        assertions=[],
        on_progress=None,
        client=None,
    )


@pytest.mark.asyncio
async def test_timeout_bounds_whole_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = _ScriptedProvider(["tick "] * 20, delay_s=0.1)
    started = time.perf_counter()
    result = await _run(monkeypatch, provider, timeout_s=0.35)
    elapsed = time.perf_counter() - started
    assert elapsed < 1.0
    assert result.error == "openai timed out after 0.35s"
    assert result.output.startswith("tick ")
    assert result.telemetry.cost_usd is None


@pytest.mark.asyncio
async def test_single_chunk_has_no_throughput(monkeypatch: pytest.MonkeyPatch) -> None:
    result = await _run(monkeypatch, _ScriptedProvider(["word " * 200], delay_s=0.05))
    assert result.error is None
    assert result.telemetry.ttft_ms is not None
    assert result.telemetry.tokens_per_sec is None


@pytest.mark.asyncio
async def test_multi_chunk_throughput_is_measured(monkeypatch: pytest.MonkeyPatch) -> None:
    result = await _run(monkeypatch, _ScriptedProvider(["word "] * 5, delay_s=0.02))
    assert result.telemetry.tokens_per_sec is not None
    assert 0 < result.telemetry.tokens_per_sec < 1000
