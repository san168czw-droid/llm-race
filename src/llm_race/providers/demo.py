"""Deterministic simulated streaming used by ``--demo``."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import AsyncIterator
from dataclasses import dataclass

from llm_race.models import ModelRef, StreamChunk
from llm_race.providers.base import GenerateRequest
from llm_race.tokens import estimate_tokens

DEMO_MODELS = [
    "openai/gpt-4o",
    "anthropic/claude-sonnet-4",
    "xai/grok-3",
    "google/gemini-2.5-flash",
]


@dataclass(frozen=True, slots=True)
class DemoProfile:
    ttft_s: float
    chars_per_tick: int
    tick_s: float
    style: str


PROFILES: dict[str, DemoProfile] = {
    "openai/gpt-4o": DemoProfile(0.28, 18, 0.035, "precise"),
    "anthropic/claude-sonnet-4": DemoProfile(0.34, 16, 0.038, "careful"),
    "xai/grok-3": DemoProfile(0.22, 22, 0.030, "direct"),
    "google/gemini-2.5-flash": DemoProfile(0.16, 26, 0.024, "fast"),
}


def demo_output(model: str, prompt: str) -> str:
    profile = PROFILES.get(model, DemoProfile(0.25, 18, 0.03, "direct"))
    lowered = prompt.lower()
    topic = _topic_from_prompt(prompt)

    if "reverse_string" in lowered:
        return (
            "def reverse_string(value: str) -> str:\n"
            "    return value[::-1]\n"
        )
    if "fizzbuzz" in lowered:
        return (
            "def fizzbuzz(n: int) -> list[str]:\n"
            "    out: list[str] = []\n"
            "    for i in range(1, n + 1):\n"
            "        if i % 15 == 0:\n"
            '            out.append("FizzBuzz")\n'
            "        elif i % 3 == 0:\n"
            '            out.append("Fizz")\n'
            "        elif i % 5 == 0:\n"
            '            out.append("Buzz")\n'
            "        else:\n"
            "            out.append(str(i))\n"
            "    return out\n"
        )
    if "invoice" in lowered:
        return (
            "{\n"
            '  "invoice_id": "1842",\n'
            '  "customer": "Ada Lovelace",\n'
            '  "total": 128.40,\n'
            '  "paid": true\n'
            "}"
        )
    if "pycon" in lowered or ("title" in lowered and "city" in lowered and "year" in lowered):
        return (
            "{\n"
            '  "title": "PyCon US 2026",\n'
            '  "city": "Long Beach",\n'
            '  "year": 2026\n'
            "}"
        )
    if "json" in lowered or "extract" in lowered:
        return (
            "{\n"
            f'  "model": "{model}",\n'
            '  "task": "extraction",\n'
            '  "ok": true,\n'
            f'  "summary": "Simulated structured answer for: {topic}"\n'
            "}"
        )
    if "python" in lowered or "function" in lowered or "code" in lowered:
        return (
            "def solve(value: str) -> str:\n"
            '    """Return a deterministic demo implementation."""\n'
            "    return value[::-1]\n"
        )

    bullets = {
        "precise": [
            f"- Leader election: one replica is chosen to coordinate writes for {topic}.",
            "- Log replication: the leader appends entries and followers acknowledge them.",
            "- Safety: a committed entry survives leader changes through majority quorums.",
        ],
        "careful": [
            f"- Raft keeps a replicated log so every node can rebuild the same state for {topic}.",
            "- Terms and randomized timeouts prevent split votes during elections.",
            "- Clients talk to the leader; followers redirect when they are not in charge.",
        ],
        "direct": [
            f"- Pick a leader, copy the log, commit with a majority. That is the core of {topic}.",
            "- If the leader dies, remaining nodes elect a replacement and continue.",
            "- The algorithm favors understandability over the last drop of complexity.",
        ],
        "fast": [
            f"- {topic}: Raft is a consensus protocol with a leader, followers, and a shared log.",
            "- Heartbeats keep authority stable; timeouts trigger a new election.",
            "- An entry is committed after a majority stores it.",
        ],
    }
    return "\n".join(bullets[profile.style])


class DemoProvider:
    name = "demo"

    async def stream(
        self,
        model: ModelRef,
        request: GenerateRequest,
        client: object | None = None,
    ) -> AsyncIterator[StreamChunk]:
        del client
        profile = PROFILES.get(model.raw) or _profile_for(model.raw)
        text = demo_output(model.raw, request.prompt)
        prompt_tokens = estimate_tokens((request.system or "") + request.prompt)
        await asyncio.sleep(profile.ttft_s)
        emitted = 0
        while emitted < len(text):
            piece = text[emitted : emitted + profile.chars_per_tick]
            emitted += len(piece)
            yield StreamChunk(text=piece)
            await asyncio.sleep(profile.tick_s)
        yield StreamChunk(
            prompt_tokens=prompt_tokens,
            completion_tokens=estimate_tokens(text),
            done=True,
        )


def _topic_from_prompt(prompt: str) -> str:
    line = prompt.strip().splitlines()[0].strip() if prompt.strip() else "the prompt"
    lowered = line.lower()
    for prefix in ("explain ", "describe ", "summarize "):
        if lowered.startswith(prefix):
            line = line[len(prefix) :]
            break
    line = line.rstrip(" .")
    if " in three" in line.lower():
        line = line[: line.lower().index(" in three")]
    if line.lower().startswith("the "):
        line = line[4:]
    return line[:72] or "the prompt"


def _profile_for(model: str) -> DemoProfile:
    digest = hashlib.sha256(model.encode("utf-8")).digest()
    ttft = 0.15 + (digest[0] / 255) * 0.25
    tick = 0.022 + (digest[1] / 255) * 0.02
    chars = 14 + digest[2] % 12
    styles = ("precise", "careful", "direct", "fast")
    return DemoProfile(ttft, chars, tick, styles[digest[3] % 4])
