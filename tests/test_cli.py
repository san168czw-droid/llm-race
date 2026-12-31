from pathlib import Path

from typer.testing import CliRunner

from llm_race.cli import app

runner = CliRunner()


def test_help_without_args() -> None:
    result = runner.invoke(app, [])
    assert result.exit_code == 0
    assert "Race multiple LLMs" in result.stdout or "Usage" in result.stdout


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "llm-race" in result.stdout


def test_demo_writes_reports(tmp_path: Path) -> None:
    markdown = tmp_path / "demo.md"
    html = tmp_path / "demo.html"
    result = runner.invoke(
        app,
        ["--demo", "--markdown", str(markdown), "--html", str(html)],
    )
    assert result.exit_code == 0, result.stdout
    assert markdown.is_file()
    assert html.is_file()
    md = markdown.read_text(encoding="utf-8")
    page = html.read_text(encoding="utf-8")
    assert "openai/gpt-4o" in md
    assert "Demo mode" in md
    assert "<!DOCTYPE html>" in page
    assert "google/gemini-2.5-flash" in page


def test_run_demo_command(tmp_path: Path) -> None:
    markdown = tmp_path / "run.md"
    result = runner.invoke(
        app,
        ["run", "--demo", "Explain Raft in 3 bullets", "--markdown", str(markdown)],
    )
    assert result.exit_code == 0, result.stdout
    assert "Raft" in markdown.read_text(encoding="utf-8")


def test_suite_demo(tmp_path: Path) -> None:
    html = tmp_path / "suite.html"
    result = runner.invoke(
        app,
        ["suite", "examples/json_extraction.yaml", "--demo", "--html", str(html)],
    )
    assert result.exit_code == 0, result.stdout
    page = html.read_text(encoding="utf-8")
    assert "extract-invoice" in page
    assert "invoice_id" in page


def test_run_requires_prompt_without_demo() -> None:
    result = runner.invoke(app, ["run", "-m", "openai/gpt-4o-mini"])
    assert result.exit_code == 2


def test_run_survives_markup_like_output(tmp_path: Path, monkeypatch) -> None:
    import llm_race.engine as engine
    from llm_race.models import StreamChunk

    class Provider:
        name = "fake"

        async def stream(self, model, request, client):
            yield StreamChunk(text="Close with [/INST] ")
            yield StreamChunk(text="and arr[/2]")

    monkeypatch.setattr(engine, "get_provider", lambda ref, demo=False: Provider())
    markdown = tmp_path / "run.md"
    result = runner.invoke(app, ["run", "hi", "-m", "openai/gpt-4o-mini", "--markdown", str(markdown)])
    assert result.exit_code == 0, result.output
    assert "Close with [/INST] and arr[/2]" in markdown.read_text(encoding="utf-8")


def test_suite_without_assertions_fails_on_model_error(tmp_path: Path, monkeypatch) -> None:
    import llm_race.engine as engine
    from llm_race.models import StreamChunk

    class Provider:
        name = "fake"

        async def stream(self, model, request, client):
            yield StreamChunk(error="provider exploded")

    monkeypatch.setattr(engine, "get_provider", lambda ref, demo=False: Provider())
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        "name: error-suite\n"
        "models:\n"
        "  - openai/gpt-4o-mini\n"
        "cases:\n"
        "  - id: no-assertions\n"
        "    prompt: Say hello.\n",
        encoding="utf-8",
    )
    result = runner.invoke(app, ["suite", str(suite)])
    assert result.exit_code == 1, result.output
