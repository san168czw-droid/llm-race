"""Markdown scorecard exporter."""

from __future__ import annotations

import re

from llm_race.engine import summarize_winners
from llm_race.models import RaceResult, RunReport
from llm_race.render import format_cost, format_ms, format_pass, format_tps


def render_markdown(report: RunReport) -> str:
    lines: list[str] = [f"# {report.title}", ""]
    if report.demo:
        lines.extend(["> Demo mode: simulated streaming, no API keys used.", ""])
    if report.prompt:
        lines.extend(["## Prompt", "", *_code_block(report.prompt.strip()), ""])

    if report.cases:
        for case in report.cases:
            lines.extend([f"## Case `{case.case.id}`", "", *_code_block(case.case.prompt.strip()), ""])
            lines.extend(_table(case.results))
            lines.extend(_outputs(case.results))
        lines.extend(["## Suite totals", ""])
        lines.extend(_table(_suite_rows(report)))
    else:
        lines.extend(_table(report.results))
        lines.extend(_outputs(report.results))
    return "\n".join(lines).rstrip() + "\n"


def _table(results: list[RaceResult]) -> list[str]:
    winners = summarize_winners(results)
    rows = [
        "| Model | TTFT | tok/s | Latency | Tokens | Cost | Checks | Status |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for result in results:
        def cell(metric: str, text: str, current: RaceResult = result) -> str:
            return f"**{text}**" if winners.get(metric) == current.model and current.ok else text

        tokens = f"{result.telemetry.prompt_tokens}+{result.telemetry.completion_tokens}"
        status = "error" if result.error else "ok"
        rows.append(
            "| "
            + " | ".join(
                [
                    result.model,
                    cell("ttft", format_ms(result.telemetry.ttft_ms)),
                    cell("throughput", format_tps(result.telemetry.tokens_per_sec)),
                    cell("latency", format_ms(result.telemetry.latency_ms)),
                    tokens,
                    cell("cost", format_cost(result.telemetry.cost_usd)),
                    format_pass(result),
                    status,
                ]
            )
            + " |"
        )
    rows.append("")
    notes = []
    if winners.get("ttft"):
        notes.append(f"- Fastest TTFT: `{winners['ttft']}`")
    if winners.get("throughput"):
        notes.append(f"- Highest throughput: `{winners['throughput']}`")
    if winners.get("latency"):
        notes.append(f"- Lowest latency: `{winners['latency']}`")
    if winners.get("cost"):
        notes.append(f"- Lowest estimated cost: `{winners['cost']}`")
    if winners.get("assertions"):
        notes.append(f"- Best assertion pass rate: `{winners['assertions']}`")
    if notes:
        rows.extend(["Winners", "", *notes, ""])
    return rows


def _outputs(results: list[RaceResult]) -> list[str]:
    lines = ["### Outputs", ""]
    for result in results:
        lines.append(f"#### {result.model}")
        lines.append("")
        if result.error:
            lines.extend([f"Error: `{result.error}`", ""])
        else:
            lines.extend([*_code_block(result.output.strip() or "(empty)"), ""])
        if result.assertions:
            for item in result.assertions:
                mark = "PASS" if item.passed else "FAIL"
                lines.append(f"- {mark} `{item.type}` — {item.detail}")
            lines.append("")
    return lines


def _code_block(text: str) -> list[str]:
    """Fence text so backtick fences inside model output cannot close the block early."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return [fence, text, fence]


def _suite_rows(report: RunReport) -> list[RaceResult]:
    from llm_race.render import _aggregate_suite

    return _aggregate_suite(report)
