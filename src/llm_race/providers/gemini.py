"""Native Google Gemini streamGenerateContent adapter."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import quote

import httpx

from llm_race.models import ModelRef, StreamChunk
from llm_race.providers.base import (
    GenerateRequest,
    ProviderError,
    iter_sse_lines,
    parse_json_payload,
    raise_for_status,
    require_api_key,
    stream_error_message,
)


class GeminiProvider:
    name = "google"

    async def stream(
        self,
        model: ModelRef,
        request: GenerateRequest,
        client: httpx.AsyncClient,
    ) -> AsyncIterator[StreamChunk]:
        import os

        api_key = require_api_key(self.name, "GOOGLE_API_KEY", "GEMINI_API_KEY")
        base = os.environ.get(
            "GOOGLE_BASE_URL", "https://generativelanguage.googleapis.com"
        ).rstrip("/")
        model_id = model.model.removeprefix("models/")
        url = (
            f"{base}/v1beta/models/{quote(model_id, safe='')}:streamGenerateContent"
            "?alt=sse"
        )
        contents: list[dict[str, Any]] = [
            {"role": "user", "parts": [{"text": request.prompt}]}
        ]
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": request.temperature,
                "maxOutputTokens": request.max_tokens,
            },
        }
        if request.system:
            payload["systemInstruction"] = {"parts": [{"text": request.system}]}

        headers = {
            "content-type": "application/json",
            "x-goog-api-key": api_key,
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
                    chunk = _chunk_from_gemini(parsed)
                    if chunk is not None:
                        yield chunk
        except httpx.TimeoutException as exc:
            raise ProviderError(f"google timed out after {request.timeout_s:.0f}s") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"google request failed: {exc}") from exc


def _chunk_from_gemini(payload: dict[str, Any]) -> StreamChunk | None:
    error = stream_error_message(payload)
    if error is not None:
        return StreamChunk(error=error, done=True)
    text_parts: list[str] = []
    for candidate in payload.get("candidates") or []:
        content = candidate.get("content") or {}
        for part in content.get("parts") or []:
            piece = part.get("text")
            if piece:
                text_parts.append(str(piece))
    usage = payload.get("usageMetadata") or {}
    prompt_tokens = usage.get("promptTokenCount")
    completion_tokens = usage.get("candidatesTokenCount")
    text = "".join(text_parts)
    if not text and prompt_tokens is None and completion_tokens is None:
        return None
    return StreamChunk(
        text=text,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )
