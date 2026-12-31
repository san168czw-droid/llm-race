"""Command-line interface for llm-race."""

from __future__ import annotations

import asyncio
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape

from llm_race import __version__
from llm_race.engine import race_prompt
from llm_race.export import render_html, render_markdown
from llm_race.models import RunReport
from llm_race.parse import SuiteError, load_suite, parse_model_ref
from llm_race.providers.demo import DEMO_MODELS
from llm_race.render import LiveRaceDisplay, print_report

DEFAULT_DEMO_PROMPT = "Explain the Raft consensus algorithm in three concise bullet points."

app = typer.Typer(
    name="llm-race",
    help="Race multiple LLMs side-by-side: TTFT, tok/s, cost, assertions, and scorecards.",
    add_completion=False,
    no_args_is_help=False,
    rich_markup_mode="rich",
)
console = Console(highlight=False)


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"llm-race {__version__}")
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    demo: bool = typer.Option(False, "--demo", help="Run a simulated race with no API keys."),
    markdown: Path | None = typer.Option(None, "--markdown", help="Write a Markdown scorecard."),
    html: Path | None = typer.Option(None, "--html", help="Write a self-contained HTML scorecard."),
    timeout: float = typer.Option(60.0, "--timeout", help="Per-model timeout in seconds."),
    version: bool = typer.Option(
        False, "--version", callback=_version_callback, is_eager=True, help="Show version and exit."
    ),
) -> None:
    """Race LLMs in the terminal. Use --demo to try it without API keys."""
    if ctx.invoked_subcommand is not None:
        return
    if demo:
        report = _run_prompt(
            DEFAULT_DEMO_PROMPT,
            list(DEMO_MODELS),
            demo=True,
            timeout=timeout,
        )
        _finalize(report, markdown, html)
        return
    console.print(ctx.get_help())
    raise typer.Exit()


@app.command("run")
def run_command(
    prompt: str | None = typer.Argument(None, help="Prompt to send to every model."),
    model: list[str] | None = typer.Option(
        None, "--model", "-m", help="Model id, repeatable. Example: openai/gpt-4o-mini"
    ),
    demo: bool = typer.Option(False, "--demo", help="Simulate streaming locally."),
    system: str | None = typer.Option(None, "--system", help="Optional system prompt."),
    max_tokens: int = typer.Option(512, "--max-tokens", help="Maximum completion tokens."),
    temperature: float = typer.Option(0.2, "--temperature", help="Sampling temperature."),
    timeout: float = typer.Option(60.0, "--timeout", help="Per-model timeout in seconds."),
    markdown: Path | None = typer.Option(None, "--markdown", help="Write a Markdown scorecard."),
    html: Path | None = typer.Option(None, "--html", help="Write a self-contained HTML scorecard."),
) -> None:
    """Race a single prompt across one or more models."""
    selected_prompt = prompt or (DEFAULT_DEMO_PROMPT if demo else None)
    if not selected_prompt:
        console.print("[red]A prompt is required unless --demo is set.[/red]")
        raise typer.Exit(code=2)
    models = _resolve_models(model, demo=demo)
    report = _run_prompt(
        selected_prompt,
        models,
        demo=demo,
        system=system,
        max_tokens=max_tokens,
        temperature=temperature,
        timeout=timeout,
    )
    _finalize(report, markdown, html)


@app.command("suite")
def suite_command(
    path: Path = typer.Argument(..., exists=False, help="YAML suite file."),
    model: list[str] | None = typer.Option(
        None, "--model", "-m", help="Override models listed in the suite."
    ),
    demo: bool = typer.Option(False, "--demo", help="Simulate streaming locally."),
    timeout: float = typer.Option(60.0, "--timeout", help="Per-model timeout in seconds."),
    markdown: Path | None = typer.Option(None, "--markdown", help="Write a Markdown scorecard."),
    html: Path | None = typer.Option(None, "--html", help="Write a self-contained HTML scorecard."),
) -> None:
    """Run a YAML benchmark suite with assertions."""
    try:
        suite = load_suite(path)
    except SuiteError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=2) from exc
    models = _resolve_models(model, demo=demo, fallback=suite.models)
    report = asyncio.run(_run_suite_live(suite, models, demo=demo, timeout=timeout))
    _finalize(report, markdown, html, exit_on_error=False)


def _resolve_models(
    model: list[str] | None,
    *,
    demo: bool,
    fallback: list[str] | None = None,
) -> list[str]:
    selected = list(model or fallback or [])
    if demo and not selected:
        selected = list(DEMO_MODELS)
    if not selected:
        console.print("[red]Provide at least one --model, or pass --demo.[/red]")
        raise typer.Exit(code=2)
    try:
        return [parse_model_ref(item).raw for item in selected]
    except ValueError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=2) from exc


def _run_prompt(
    prompt: str,
    models: list[str],
    *,
    demo: bool,
    timeout: float,
    system: str | None = None,
    max_tokens: int = 512,
    temperature: float = 0.2,
) -> RunReport:
    results = asyncio.run(
        _race_live(
            prompt,
            models,
            demo=demo,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
        )
    )
    title = "llm-race demo" if demo else "llm-race"
    return RunReport(title=title, prompt=prompt, results=results, demo=demo)


async def _race_live(
    prompt: str,
    models: list[str],
    *,
    demo: bool,
    system: str | None,
    max_tokens: int,
    temperature: float,
    timeout: float,
):
    display = LiveRaceDisplay(models, console, title="Racing models")
    with display:
        return await race_prompt(
            prompt,
            models,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout_s=timeout,
            demo=demo,
            on_progress=display.update,
        )


async def _run_suite_live(suite, models: list[str], *, demo: bool, timeout: float) -> RunReport:
    from llm_race.models import CaseResult

    cases: list[CaseResult] = []
    for case in suite.cases:
        display = LiveRaceDisplay(models, console, title=f"{suite.name} · {case.id}")
        with display:
            results = await race_prompt(
                case.prompt,
                models,
                system=case.system or suite.system,
                max_tokens=case.max_tokens or suite.max_tokens or 512,
                temperature=(
                    case.temperature
                    if case.temperature is not None
                    else suite.temperature
                    if suite.temperature is not None
                    else 0.2
                ),
                timeout_s=timeout,
                demo=demo,
                assertions=case.assertions,
                on_progress=display.update,
            )
        cases.append(CaseResult(case=case, results=results))
    flattened = [item for case in cases for item in case.results]
    return RunReport(
        title=suite.name,
        prompt=None,
        results=flattened,
        cases=cases,
        demo=demo,
        suite_name=suite.name,
    )


def _finalize(
    report: RunReport,
    markdown: Path | None,
    html: Path | None,
    *,
    exit_on_error: bool = True,
) -> None:
    print_report(report, console)
    if markdown:
        markdown.write_text(render_markdown(report), encoding="utf-8")
        console.print(f"Wrote Markdown scorecard to {escape(str(markdown))}")
    if html:
        html.write_text(render_html(report), encoding="utf-8")
        console.print(f"Wrote HTML scorecard to {escape(str(html))}")
    failed_checks = any(
        assertion.passed is False for result in report.results for assertion in result.assertions
    )
    if exit_on_error and any(result.error for result in report.results):
        raise typer.Exit(code=1)
    if report.cases and failed_checks:
        raise typer.Exit(code=1)
