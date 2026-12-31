"""Native Anthropic Messages API streaming adapter."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx

from llm_race.models import ModelRef, StreamChunk
from llm_race.providers.base import (
    GenerateRequest,
    ProviderError,
    iter_sse_lines,
    parse_json_payload,
    raise_for_status,
    require_api_key,
)

ANTHROPIC_VERSION = "2023-06-01"


class AnthropicProvider:
    name = "anthropic"

    async def stream(
        self,
        model: ModelRef,
        request: GenerateRequest,
        client: httpx.AsyncClient,
    ) -> AsyncIterator[StreamChunk]:
        import os

        api_key = require_api_key(self.name, "ANTHROPIC_API_KEY")
        base = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
        url = f"{base}/v1/messages"
        payload: dict[str, Any] = {
            "model": model.model,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "stream": True,
            "messages": [{"role": "user", "content": request.prompt}],
        }
        if request.system:
            payload["system"] = request.system

        headers = {
            "content-type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_VERSION,
        }
        timeout = httpx.Timeout(request.timeout_s)
        try:
            async with client.stream(
                "POST", url, headers=headers, json=payload, timeout=timeout
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                    raise_for_status(response, self.name)
                async for data in iter_sse_lines(response):
                    parsed = parse_json_payload(data)
                    if parsed is None:
                        continue
                    chunk = _chunk_from_anthropic(parsed)
                    if chunk is not None:
                        yield chunk
        except httpx.TimeoutException as exc:
            raise ProviderError(f"anthropic timed out after {request.timeout_s:.0f}s") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"anthropic request failed: {exc}") from exc


def _chunk_from_anthropic(payload: dict[str, Any]) -> StreamChunk | None:
    event_type = payload.get("type")
    if event_type == "content_block_delta":
        delta = payload.get("delta") or {}
        text = delta.get("text") or ""
        if text:
            return StreamChunk(text=text)
        return None
    if event_type == "message_start":
        usage = ((payload.get("message") or {}).get("usage")) or {}
        prompt_tokens = usage.get("input_tokens")
        if prompt_tokens is not None:
            return StreamChunk(prompt_tokens=prompt_tokens)
        return None
    if event_type == "message_delta":
        usage = payload.get("usage") or {}
        completion_tokens = usage.get("output_tokens")
        if completion_tokens is not None:
            return StreamChunk(completion_tokens=completion_tokens)
        return None
    if event_type == "message_stop":
        return StreamChunk(done=True)
    if event_type == "error":
        error = payload.get("error") or {}
        message = error.get("message") or "anthropic stream error"
        return StreamChunk(error=str(message), done=True)
    return None
