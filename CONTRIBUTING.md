# Contributing

Thanks for helping improve llm-race.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Checks

```bash
ruff check .
pytest
```

Both commands should pass before you open a pull request.

## Project layout

- `src/llm_race/` — CLI, race engine, providers, assertions, exporters
- `src/llm_race/pricing.py` — editable USD list prices
- `examples/` — YAML suites you can copy
- `tests/` — mocked provider streams and CLI coverage

## Adding a provider

1. Implement an async `stream()` adapter that yields `StreamChunk`.
2. Register it in `src/llm_race/providers/__init__.py`.
3. Add pricing entries when list prices are public.
4. Cover the adapter with a mocked streaming test.

## Pull requests

Keep changes focused. Include tests for new behavior. Do not commit API keys, personal data, or generated local reports.
