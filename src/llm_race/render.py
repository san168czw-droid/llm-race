"""Rich terminal rendering for live races and final scoreboards."""

from __future__ import annotations

from rich.console import Console, Group
from rich.live import Live
from rich.markup import escape
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn
from rich.table import Table
from rich.text import Text

from llm_race.engine import summarize_winners
from llm_race.models import RaceResult, RunReport


def format_ms(value: float | None) -> str:
    return "—" if value is None else f"{value:.0f} ms"


def format_tps(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}"


def format_cost(value: float | None) -> str:
    if value is None:
        return "—"
    if value == 0:
        return "$0"
    if value < 0.0001:
        return f"${value:.6f}"
    return f"${value:.4f}"


def format_pass(result: RaceResult) -> str:
    if not result.assertions:
        return "—"
    return f"{result.assertions_passed}/{result.assertions_total}"


class LiveRaceDisplay:
    """Live table that updates as tokens stream in."""

    def __init__(self, models: list[str], console: Console, title: str) -> None:
        self.models = models
        self.console = console
        self.title = title
        self.outputs: dict[str, str] = {model: "" for model in models}
        self.status: dict[str, str] = {model: "waiting" for model in models}
        self.results: dict[str, RaceResult] = {}
        self.progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold]{task.description}"),
            BarColumn(bar_width=18),
            TextColumn("{task.fields[state]}"),
            console=console,
            transient=False,
        )
        self.tasks = {
            model: self.progress.add_task(escape(model), total=None, state="connecting")
            for model in models
        }
        self.live = Live(self._render(), console=console, refresh_per_second=12)

    def __enter__(self) -> LiveRaceDisplay:
        self.live.__enter__()
        return self

    def __exit__(self, *args: object) -> None:
        self.live.__exit__(*args)

    def update(self, result: RaceResult, chunk: str) -> None:
        model = result.model
        if model not in self.outputs:
            self.outputs[model] = ""
            self.status[model] = "waiting"
            self.tasks[model] = self.progress.add_task(escape(model), total=None, state="connecting")
        if chunk:
            self.outputs[model] += chunk
            self.status[model] = "streaming"
            self.progress.update(self.tasks[model], state="streaming")
        if result.telemetry.latency_ms is not None:
            self.results[model] = result
            if result.error:
                self.status[model] = "error"
                self.progress.update(self.tasks[model], state="error", completed=1, total=1)
            else:
                self.status[model] = "done"
                self.progress.update(self.tasks[model], state="done", completed=1, total=1)
        self.live.update(self._render())

    def _render(self) -> Group:
        wide = self.console.size.width >= 100
        table = Table(title=self.title, expand=True, show_lines=False, pad_edge=False)
        table.add_column("Model", style="bold cyan", no_wrap=True, min_width=22)
        table.add_column("Status", no_wrap=True)
        table.add_column("TTFT", justify="right", no_wrap=True)
        table.add_column("tok/s", justify="right", no_wrap=True)
        table.add_column("Latency", justify="right", no_wrap=True)
        table.add_column("Cost", justify="right", no_wrap=True)
        if wide:
            table.add_column("Preview", overflow="ellipsis", no_wrap=True, ratio=1)
        for model in self.models:
            result = self.results.get(model)
            preview = (self.outputs.get(model) or "").replace("\n", " ").strip()
            status = self.status.get(model, "waiting")
            style = {"streaming": "yellow", "done": "green", "error": "red"}.get(status, "dim")
            row = [
                Text(model),
                Text(status, style=style),
                format_ms(result.telemetry.ttft_ms) if result else "—",
                format_tps(result.telemetry.tokens_per_sec) if result else "—",
                format_ms(result.telemetry.latency_ms) if result else "—",
                format_cost(result.telemetry.cost_usd) if result else "—",
            ]
            if wide:
                row.append(Text(preview or "…"))
            table.add_row(*row)
        return Group(self.progress, table)


def print_report(report: RunReport, console: Console) -> None:
    if report.cases:
        for case in report.cases:
            console.print()
            console.rule(f"[bold]{escape(case.case.id)}")
            console.print(Panel(Text(case.case.prompt.strip()), title="Prompt", border_style="blue"))
            _print_table(case.results, console, title=escape(case.case.id))
            _print_outputs(case.results, console)
        console.print()
        console.rule("[bold]Suite totals")
        _print_table(_aggregate_suite(report), console, title=escape(report.suite_name or report.title))
        return

    if report.prompt:
        console.print(Panel(Text(report.prompt.strip()), title="Prompt", border_style="blue"))
    _print_table(report.results, console, title=escape(report.title))
    _print_outputs(report.results, console)


def _print_table(results: list[RaceResult], console: Console, title: str) -> None:
    winners = summarize_winners(results)
    wide = console.size.width >= 100
    show_checks = any(result.assertions for result in results)
    table = Table(title=title, expand=True, pad_edge=False)
    table.add_column("Model", style="bold", no_wrap=True, min_width=22)
    table.add_column("TTFT", justify="right", no_wrap=True)
    table.add_column("tok/s", justify="right", no_wrap=True)
    table.add_column("Latency", justify="right", no_wrap=True)
    if wide:
        table.add_column("Tokens", justify="right", no_wrap=True)
    table.add_column("Cost", justify="right", no_wrap=True)
    if show_checks:
        table.add_column("Checks", justify="right", no_wrap=True)
    table.add_column("OK", no_wrap=True)

    for result in results:
        def mark(metric: str, text: str, current: RaceResult = result) -> str:
            starred = winners.get(metric) == current.model and current.ok
            return f"[green]{text}*[/green]" if starred else text

        tokens = f"{result.telemetry.prompt_tokens}+{result.telemetry.completion_tokens}"
        status = "[red]err[/red]" if result.error else "[green]ok[/green]"
        row = [
            Text(result.model),
            mark("ttft", format_ms(result.telemetry.ttft_ms)),
            mark("throughput", format_tps(result.telemetry.tokens_per_sec)),
            mark("latency", format_ms(result.telemetry.latency_ms)),
        ]
        if wide:
            row.append(tokens)
        row.append(mark("cost", format_cost(result.telemetry.cost_usd)))
        if show_checks:
            row.append(format_pass(result))
        row.append(status if not result.error else f"{status}: {escape(result.error)}")
        table.add_row(*row)
    console.print(table)
    winner_bits = []
    labels = {
        "ttft": "fastest TTFT",
        "throughput": "highest tok/s",
        "latency": "lowest latency",
        "cost": "lowest cost",
        "assertions": "best checks",
    }
    for key, label in labels.items():
        if winners.get(key):
            winner_bits.append(f"{label}: [bold]{escape(winners[key])}[/bold]")
    if winner_bits:
        console.print(" · ".join(winner_bits))


def _print_outputs(results: list[RaceResult], console: Console) -> None:
    for result in results:
        body = result.error or result.output or "(empty)"
        border = "red" if result.error else "green"
        console.print(Panel(Text(body.strip()), title=Text(result.model), border_style=border))
        if result.assertions:
            for item in result.assertions:
                icon = "[green]PASS[/green]" if item.passed else "[red]FAIL[/red]"
                console.print(f"  {icon} {escape(item.type)}: {escape(item.detail)}")


def _aggregate_suite(report: RunReport) -> list[RaceResult]:
    by_model: dict[str, list[RaceResult]] = {}
    for case in report.cases:
        for result in case.results:
            by_model.setdefault(result.model, []).append(result)

    aggregated: list[RaceResult] = []
    for model, items in by_model.items():
        ok_items = [item for item in items if item.ok]
        merged = RaceResult(
            model=model,
            provider=items[0].provider,
            output=f"{len(ok_items)}/{len(items)} cases completed",
            error=None if ok_items else "all cases failed",
            demo=items[0].demo,
        )
        if ok_items:
            merged.telemetry.ttft_ms = _avg([item.telemetry.ttft_ms for item in ok_items])
            merged.telemetry.latency_ms = _avg([item.telemetry.latency_ms for item in ok_items])
            merged.telemetry.tokens_per_sec = _avg(
                [item.telemetry.tokens_per_sec for item in ok_items]
            )
            merged.telemetry.prompt_tokens = sum(item.telemetry.prompt_tokens for item in ok_items)
            merged.telemetry.completion_tokens = sum(
                item.telemetry.completion_tokens for item in ok_items
            )
            costs = [item.telemetry.cost_usd for item in ok_items]
            if all(cost is not None for cost in costs):
                merged.telemetry.cost_usd = round(sum(cost or 0.0 for cost in costs), 8)
        merged.assertions = [assertion for item in items for assertion in item.assertions]
        aggregated.append(merged)
    return aggregated


def _avg(values: list[float | None]) -> float | None:
    nums = [value for value in values if value is not None]
    if not nums:
        return None
    return round(sum(nums) / len(nums), 2)
