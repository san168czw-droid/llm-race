"""Async race engine: stream every model, record telemetry, apply assertions."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

import httpx

from llm_race.assertions import evaluate_assertions
from llm_race.models import (
    AssertionSpec,
    CaseResult,
    RaceResult,
    RunReport,
    SuiteSpec,
    Telemetry,
)
from llm_race.parse import parse_model_ref
from llm_race.pricing import estimate_cost_usd
from llm_race.providers import GenerateRequest, ProviderError, get_provider
from llm_race.tokens import estimate_tokens

ProgressCallback = Callable[[RaceResult, str], None]


async def race_prompt(
    prompt: str,
    models: list[str],
    *,
    system: str | None = None,
    max_tokens: int = 512,
    temperature: float = 0.2,
    timeout_s: float = 60.0,
    demo: bool = False,
    assertions: list[AssertionSpec] | None = None,
    on_progress: ProgressCallback | None = None,
    client: httpx.AsyncClient | None = None,
) -> list[RaceResult]:
    owns_client = client is None
    http = client or httpx.AsyncClient()
    try:
        tasks = [
            run_one(
                model_id,
                GenerateRequest(
                    prompt=prompt,
                    system=system,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    timeout_s=timeout_s,
                ),
                demo=demo,
                assertions=assertions or [],
                on_progress=on_progress,
                client=http,
            )
            for model_id in models
        ]
        return list(await asyncio.gather(*tasks))
    finally:
        if owns_client:
            await http.aclose()


async def run_one(
    model_id: str,
    request: GenerateRequest,
    *,
    demo: bool,
    assertions: list[AssertionSpec],
    on_progress: ProgressCallback | None,
    client: httpx.AsyncClient,
) -> RaceResult:
    ref = parse_model_ref(model_id)
    result = RaceResult(model=ref.raw, provider=ref.provider, demo=demo)
    started = time.perf_counter()
    first_token_at: float | None = None
    pieces: list[str] = []
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    text_chunks = 0

    async def consume() -> None:
        nonlocal first_token_at, prompt_tokens, completion_tokens, text_chunks
        provider = get_provider(ref, demo=demo)
        async for chunk in provider.stream(ref, request, client):
            if chunk.error:
                raise ProviderError(chunk.error)
            if chunk.prompt_tokens is not None:
                prompt_tokens = chunk.prompt_tokens
            if chunk.completion_tokens is not None:
                completion_tokens = chunk.completion_tokens
            if chunk.text:
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                text_chunks += 1
                pieces.append(chunk.text)
                result.output = "".join(pieces)
                if on_progress:
                    on_progress(result, chunk.text)

    try:
        # httpx timeouts only bound each network read, so a stream that keeps
        # trickling bytes (tokens or SSE keep-alive comments) would never stop.
        await asyncio.wait_for(consume(), timeout=request.timeout_s)
        finished = time.perf_counter()
    except asyncio.TimeoutError:
        finished = time.perf_counter()
        result.error = f"{ref.provider} timed out after {request.timeout_s:g}s"
        result.output = "".join(pieces)
    except Exception as exc:  # noqa: BLE001 - isolate failures to a single racer
        finished = time.perf_counter()
        result.error = str(exc)
        result.output = "".join(pieces)

    latency_ms = (finished - started) * 1000
    ttft_ms = ((first_token_at - started) * 1000) if first_token_at is not None else None
    output = result.output
    if prompt_tokens is None:
        prompt_tokens = estimate_tokens((request.system or "") + request.prompt)
    if completion_tokens is None:
        completion_tokens = estimate_tokens(output)

    gen_ms = None
    if ttft_ms is not None:
        gen_ms = max(latency_ms - ttft_ms, 1.0)
    tokens_per_sec = None
    # A single text chunk gives no measurable generation window; dividing by
    # the 1 ms floor would report absurd rates that win the throughput column.
    if completion_tokens and gen_ms and text_chunks >= 2:
        tokens_per_sec = completion_tokens / (gen_ms / 1000)

    cost = None if result.error else estimate_cost_usd(ref.raw, prompt_tokens, completion_tokens)
    result.telemetry = Telemetry(
        ttft_ms=_round(ttft_ms),
        latency_ms=_round(latency_ms),
        tokens_per_sec=_round(tokens_per_sec, 2),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_usd=cost,
    )
    if assertions:
        result.assertions = evaluate_assertions(result, assertions)
    if on_progress:
        on_progress(result, "")
    return result


async def run_suite(
    suite: SuiteSpec,
    *,
    models: list[str] | None = None,
    timeout_s: float = 60.0,
    demo: bool = False,
    on_progress: ProgressCallback | None = None,
    client: httpx.AsyncClient | None = None,
) -> RunReport:
    selected = models or suite.models
    cases: list[CaseResult] = []
    owns_client = client is None
    http = client or httpx.AsyncClient()
    try:
        for case in suite.cases:
            results = await race_prompt(
                case.prompt,
                selected,
                system=case.system or suite.system,
                max_tokens=case.max_tokens or suite.max_tokens or 512,
                temperature=(
                    case.temperature
                    if case.temperature is not None
                    else suite.temperature
                    if suite.temperature is not None
                    else 0.2
                ),
                timeout_s=timeout_s,
                demo=demo,
                assertions=case.assertions,
                on_progress=on_progress,
                client=http,
            )
            cases.append(CaseResult(case=case, results=results))
    finally:
        if owns_client:
            await http.aclose()

    flattened = [item for case in cases for item in case.results]
    return RunReport(
        title=suite.name,
        prompt=None,
        results=flattened,
        cases=cases,
        demo=demo,
        suite_name=suite.name,
    )


def summarize_winners(results: list[RaceResult]) -> dict[str, str | None]:
    ok = [item for item in results if item.ok]
    if not ok:
        return {
            "ttft": None,
            "throughput": None,
            "latency": None,
            "cost": None,
            "assertions": None,
        }

    def best(metric: str, reverse: bool = False) -> str | None:
        scored: list[tuple[float, str]] = []
        for item in ok:
            value = getattr(item.telemetry, metric)
            if value is None:
                continue
            scored.append((float(value), item.model))
        if not scored:
            return None
        scored.sort(key=lambda pair: pair[0], reverse=reverse)
        return scored[0][1]

    assertion_winner = None
    rated = [item for item in ok if item.pass_rate is not None]
    if rated:
        rated.sort(key=lambda item: (item.pass_rate or 0.0, -(item.telemetry.latency_ms or 0)), reverse=True)
        assertion_winner = rated[0].model

    return {
        "ttft": best("ttft_ms"),
        "throughput": best("tokens_per_sec", reverse=True),
        "latency": best("latency_ms"),
        "cost": best("cost_usd"),
        "assertions": assertion_winner,
    }


def _round(value: float | None, digits: int = 1) -> float | None:
    if value is None:
        return None
    return round(value, digits)
