"""Shared data models for races, assertions, and exported reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class ModelRef:
    """A provider/model pair such as ``openai/gpt-4o-mini``."""

    provider: str
    model: str
    raw: str

    @property
    def label(self) -> str:
        return self.raw


@dataclass(slots=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(slots=True)
class Telemetry:
    ttft_ms: float | None = None
    latency_ms: float | None = None
    tokens_per_sec: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float | None = None


@dataclass(slots=True)
class AssertionSpec:
    type: str
    value: Any = None
    name: str | None = None


@dataclass(slots=True)
class AssertionResult:
    type: str
    passed: bool
    detail: str
    name: str | None = None


@dataclass(slots=True)
class RaceResult:
    model: str
    provider: str
    output: str = ""
    error: str | None = None
    telemetry: Telemetry = field(default_factory=Telemetry)
    assertions: list[AssertionResult] = field(default_factory=list)
    demo: bool = False

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def assertions_passed(self) -> int:
        return sum(1 for item in self.assertions if item.passed)

    @property
    def assertions_total(self) -> int:
        return len(self.assertions)

    @property
    def pass_rate(self) -> float | None:
        if not self.assertions:
            return None
        return self.assertions_passed / self.assertions_total


@dataclass(slots=True)
class CaseSpec:
    id: str
    prompt: str
    assertions: list[AssertionSpec] = field(default_factory=list)
    system: str | None = None
    max_tokens: int | None = None
    temperature: float | None = None


@dataclass(slots=True)
class CaseResult:
    case: CaseSpec
    results: list[RaceResult]


@dataclass(slots=True)
class SuiteSpec:
    name: str
    models: list[str]
    cases: list[CaseSpec]
    system: str | None = None
    max_tokens: int | None = None
    temperature: float | None = None


@dataclass(slots=True)
class RunReport:
    title: str
    prompt: str | None
    results: list[RaceResult]
    cases: list[CaseResult] = field(default_factory=list)
    demo: bool = False
    suite_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class StreamChunk:
    text: str = ""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    done: bool = False
    error: str | None = None
