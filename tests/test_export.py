from llm_race.engine import summarize_winners
from llm_race.export import render_html, render_markdown
from llm_race.models import RaceResult, RunReport, Telemetry


def _report() -> RunReport:
    fast = RaceResult(
        model="google/gemini-2.5-flash",
        provider="google",
        output="fast answer",
        telemetry=Telemetry(
            ttft_ms=120,
            latency_ms=400,
            tokens_per_sec=80,
            prompt_tokens=10,
            completion_tokens=20,
            cost_usd=0.0001,
        ),
    )
    slow = RaceResult(
        model="openai/gpt-4o",
        provider="openai",
        output="careful answer",
        telemetry=Telemetry(
            ttft_ms=300,
            latency_ms=900,
            tokens_per_sec=40,
            prompt_tokens=10,
            completion_tokens=22,
            cost_usd=0.0004,
        ),
    )
    return RunReport(title="demo race", prompt="Say hello", results=[fast, slow], demo=True)


def test_markdown_highlights_winners() -> None:
    text = render_markdown(_report())
    assert "# demo race" in text
    assert "google/gemini-2.5-flash" in text
    assert "**120 ms**" in text
    assert "Fastest TTFT" in text
    assert "careful answer" in text


def test_html_is_self_contained() -> None:
    page = render_html(_report())
    assert "<!DOCTYPE html>" in page
    assert "cdn" not in page.lower()
    assert "https://" not in page
    assert "TTFT (ms, lower is better)" in page
    assert "fast answer" in page
    assert "prefers-color-scheme: dark" in page


def test_summarize_winners() -> None:
    winners = summarize_winners(_report().results)
    assert winners["ttft"] == "google/gemini-2.5-flash"
    assert winners["cost"] == "google/gemini-2.5-flash"
    assert winners["throughput"] == "google/gemini-2.5-flash"
