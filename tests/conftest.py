from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import pytest


def sse_response(chunks: list[str], status_code: int = 200) -> httpx.Response:
    body = "".join(f"data: {chunk}\n\n" for chunk in chunks)
    return httpx.Response(
        status_code,
        headers={"content-type": "text/event-stream"},
        content=body.encode("utf-8"),
    )


@pytest.fixture
def openai_sse() -> list[str]:
    return [
        json.dumps({"choices": [{"delta": {"content": "Hello"}}]}),
        json.dumps({"choices": [{"delta": {"content": " world"}}]}),
        json.dumps(
            {
                "choices": [{"delta": {}}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 2},
            }
        ),
        "[DONE]",
    ]


@pytest.fixture
def anthropic_sse() -> list[str]:
    return [
        json.dumps(
            {
                "type": "message_start",
                "message": {"usage": {"input_tokens": 11, "output_tokens": 0}},
            }
        ),
        json.dumps(
            {
                "type": "content_block_delta",
                "delta": {"type": "text_delta", "text": "Hello"},
            }
        ),
        json.dumps(
            {
                "type": "content_block_delta",
                "delta": {"type": "text_delta", "text": " Claude"},
            }
        ),
        json.dumps({"type": "message_delta", "usage": {"output_tokens": 2}}),
        json.dumps({"type": "message_stop"}),
    ]


@pytest.fixture
def gemini_sse() -> list[str]:
    return [
        json.dumps(
            {
                "candidates": [{"content": {"parts": [{"text": "Hello"}]}}],
            }
        ),
        json.dumps(
            {
                "candidates": [{"content": {"parts": [{"text": " Gemini"}]}}],
                "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 2},
            }
        ),
    ]


@pytest.fixture
def mock_client() -> Callable[[Callable[[httpx.Request], httpx.Response]], httpx.AsyncClient]:
    def factory(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    return factory
