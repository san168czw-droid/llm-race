import io

from rich.console import Console

from llm_race.models import AssertionResult, RaceResult, RunReport, Telemetry
from llm_race.render import LiveRaceDisplay, print_report

MARKUP_LIKE = "Use the [/INST] token, then [bold]shout[/bold] and index arr[/2]"


def _console() -> tuple[Console, io.StringIO]:
    buf = io.StringIO()
    return Console(file=buf, width=200, height=50, highlight=False), buf


def test_report_prints_model_output_literally() -> None:
    console, buf = _console()
    result = RaceResult(
        model="openai/gpt-4o",
        provider="openai",
        output=MARKUP_LIKE,
        telemetry=Telemetry(latency_ms=10),
        assertions=[AssertionResult(type="regex", passed=False, detail="pattern did not match: [/x]")],
    )
    failed = RaceResult(
        model="openai/gpt-4o-mini",
        provider="openai",
        error='openai HTTP 400: {"error": [/bad]}',
        telemetry=Telemetry(latency_ms=10),
    )
    print_report(RunReport(title="t", prompt="Echo [/INST]", results=[result, failed]), console)
    text = buf.getvalue()
    assert MARKUP_LIKE in text
    assert "Echo [/INST]" in text
    assert "pattern did not match: [/x]" in text
    assert '{"error": [/bad]}' in text


def test_live_display_preview_is_literal() -> None:
    console, buf = _console()
    display = LiveRaceDisplay(["openai/gpt-4o"], console, title="race")
    result = RaceResult(model="openai/gpt-4o", provider="openai", output="arr[/2]")
    display.update(result, "arr[/2]")
    console.print(display._render())
    assert "arr[/2]" in buf.getvalue()
