"""OpenAI-compatible chat completions streaming adapter."""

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
    stream_error_message,
)

PROVIDER_DEFAULTS: dict[str, dict[str, Any]] = {
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "keys": ("OPENAI_API_KEY",),
        "include_usage": True,
    },
    "xai": {
        "base_url": "https://api.x.ai/v1",
        "keys": ("XAI_API_KEY",),
        "include_usage": True,
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "keys": ("DEEPSEEK_API_KEY",),
        "include_usage": True,
    },
    "minimax": {
        "base_url": "https://api.minimax.io/v1",
        "keys": ("MINIMAX_API_KEY",),
        "include_usage": False,
    },
    "cerebras": {
        "base_url": "https://api.cerebras.ai/v1",
        "keys": ("CEREBRAS_API_KEY",),
        "include_usage": True,
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "keys": ("OPENROUTER_API_KEY",),
        "include_usage": True,
        "extra_headers": {
            "HTTP-Referer": "https://github.com/san168czw-droid/llm-race",
            "X-Title": "llm-race",
        },
    },
    "ollama": {
        "base_url": "http://127.0.0.1:11434/v1",
        "keys": (),
        "include_usage": False,
        "optional_key": "OLLAMA_API_KEY",
    },
    "vllm": {
        "base_url": "http://127.0.0.1:8000/v1",
        "keys": (),
        "include_usage": False,
        "optional_key": "VLLM_API_KEY",
    },
}


class OpenAICompatProvider:
    def __init__(self, name: str) -> None:
        if name not in PROVIDER_DEFAULTS:
            raise ProviderError(f"Unknown OpenAI-compatible provider: {name}")
        self.name = name
        self._cfg = PROVIDER_DEFAULTS[name]

    def _base_url(self) -> str:
        env_name = f"{self.name.upper()}_BASE_URL"
        import os

        return os.environ.get(env_name, self._cfg["base_url"]).rstrip("/")

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        keys: tuple[str, ...] = self._cfg.get("keys") or ()
        if keys:
            token = require_api_key(self.name, *keys)
            headers["Authorization"] = f"Bearer {token}"
        else:
            optional = self._cfg.get("optional_key")
            if optional:
                import os

                token = os.environ.get(optional)
                if token:
                    headers["Authorization"] = f"Bearer {token}"
        extra = self._cfg.get("extra_headers") or {}
        headers.update(extra)
        return headers

    async def stream(
        self,
        model: ModelRef,
        request: GenerateRequest,
        client: httpx.AsyncClient,
    ) -> AsyncIterator[StreamChunk]:
        messages: list[dict[str, str]] = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        messages.append({"role": "user", "content": request.prompt})

        payload: dict[str, Any] = {
            "model": model.model,
            "messages": messages,
            "stream": True,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if self._cfg.get("include_usage"):
            payload["stream_options"] = {"include_usage": True}

        url = f"{self._base_url()}/chat/completions"
        timeout = httpx.Timeout(request.timeout_s)
        try:
            async with client.stream(
                "POST",
                url,
                headers=self._headers(),
                json=payload,
                timeout=timeout,
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                    raise_for_status(response, self.name)
                async for data in iter_sse_lines(response):
                    parsed = parse_json_payload(data)
                    if parsed is None:
                        if data == "[DONE]":
                            yield StreamChunk(done=True)
                        continue
                    chunk = _chunk_from_openai(parsed)
                    if chunk is not None:
                        yield chunk
        except httpx.TimeoutException as exc:
            raise ProviderError(f"{self.name} timed out after {request.timeout_s:.0f}s") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"{self.name} request failed: {exc}") from exc


def _chunk_from_openai(payload: dict[str, Any]) -> StreamChunk | None:
    error = stream_error_message(payload)
    if error is not None:
        return StreamChunk(error=error, done=True)
    usage = payload.get("usage") or {}
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    text = ""
    choices = payload.get("choices") or []
    if choices:
        delta = choices[0].get("delta") or {}
        content = delta.get("content")
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text") or ""))
            text = "".join(parts)
    if not text and prompt_tokens is None and completion_tokens is None:
        return None
    return StreamChunk(
        text=text,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )
