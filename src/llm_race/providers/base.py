"""Provider adapter protocol and shared HTTP helpers."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from llm_race.models import ModelRef, StreamChunk


class ProviderError(RuntimeError):
    """Raised when a provider request fails."""


@dataclass(slots=True)
class GenerateRequest:
    prompt: str
    system: str | None = None
    max_tokens: int = 512
    temperature: float = 0.2
    timeout_s: float = 60.0


class Provider(Protocol):
    name: str

    def stream(
        self,
        model: ModelRef,
        request: GenerateRequest,
        client: httpx.AsyncClient,
    ) -> AsyncIterator[StreamChunk]:
        ...


def env_api_key(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return None


def require_api_key(provider: str, *names: str) -> str:
    key = env_api_key(*names)
    if not key:
        joined = " or ".join(names)
        raise ProviderError(f"Missing API key for {provider}. Set {joined}.")
    return key


async def iter_sse_lines(response: httpx.Response) -> AsyncIterator[str]:
    """Yield decoded SSE ``data:`` payloads from a streaming HTTP response."""
    buffer = ""
    async for raw in response.aiter_text():
        buffer += raw
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            line = line.rstrip("\r")
            if not line or line.startswith(":"):
                continue
            if line.startswith("data:"):
                yield line[5:].lstrip()
            elif line.startswith("event:"):
                continue
    leftover = buffer.strip()
    if leftover.startswith("data:"):
        yield leftover[5:].lstrip()


def parse_json_payload(payload: str) -> dict[str, Any] | None:
    if payload == "[DONE]":
        return None
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def stream_error_message(payload: dict[str, Any]) -> str | None:
    """Return the message of an in-stream error event, if the payload is one."""
    error = payload.get("error")
    if not error:
        return None
    if isinstance(error, dict):
        return str(error.get("message") or error.get("status") or error.get("code") or error)
    return str(error)


def raise_for_status(response: httpx.Response, provider: str) -> None:
    if response.is_success:
        return
    body = ""
    try:
        body = response.text[:400]
    except Exception:
        body = ""
    raise ProviderError(f"{provider} HTTP {response.status_code}: {body or response.reason_phrase}")
