# llm-race

Race multiple LLMs side-by-side in your terminal. Measure time to first token (TTFT), throughput, total latency, and estimated cost, then export a shareable Markdown or HTML scorecard.

[![CI](https://github.com/san168czw-droid/llm-race/actions/workflows/ci.yml/badge.svg)](https://github.com/san168czw-droid/llm-race/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

![llm-race demo](docs/demo.svg)

[中文文档](README_zh.md)

## 30-second quickstart

No API keys required:

```bash
pip install -e .
llm-race --demo
```

The demo streams four flagship models locally and prints a live scoreboard.

Export reports from the same run:

```bash
llm-race --demo --markdown report.md --html report.html
```

## Install

```bash
pip install -e .
# or
uvx --from . llm-race --demo
```

Optional JSON Schema checks:

```bash
pip install -e ".[schema]"
```

## Race your own prompt

Set the provider keys you need, then pass one or more models:

```bash
export OPENAI_API_KEY=...
export XAI_API_KEY=...
export DEEPSEEK_API_KEY=...

llm-race run "Explain Raft consensus in 3 bullets" \
  -m openai/gpt-4o-mini \
  -m xai/grok-3-mini \
  -m deepseek/deepseek-chat
```

Useful flags: `--system`, `--max-tokens`, `--temperature`, `--timeout`, `--markdown`, `--html`.

## Supported providers

| Provider | Model id example | API key | Protocol |
| --- | --- | --- | --- |
| OpenAI | `openai/gpt-4o-mini` | `OPENAI_API_KEY` | OpenAI-compatible stream |
| xAI | `xai/grok-3-mini` | `XAI_API_KEY` | OpenAI-compatible stream |
| DeepSeek | `deepseek/deepseek-chat` | `DEEPSEEK_API_KEY` | OpenAI-compatible stream |
| MiniMax | `minimax/minimax-text-01` | `MINIMAX_API_KEY` | OpenAI-compatible stream |
| Cerebras | `cerebras/llama-3.3-70b` | `CEREBRAS_API_KEY` | OpenAI-compatible stream |
| OpenRouter | `openrouter/openai/gpt-4o-mini` | `OPENROUTER_API_KEY` | OpenAI-compatible stream |
| Ollama | `ollama/llama3.2` | optional `OLLAMA_API_KEY` | local OpenAI-compatible stream |
| vLLM | `vllm/my-model` | optional `VLLM_API_KEY` | local OpenAI-compatible stream |
| Anthropic | `anthropic/claude-3-5-haiku` | `ANTHROPIC_API_KEY` | Messages API stream |
| Google Gemini | `google/gemini-2.0-flash` | `GOOGLE_API_KEY` or `GEMINI_API_KEY` | `streamGenerateContent` |

Override a base URL with `OPENAI_BASE_URL`, `OLLAMA_BASE_URL`, `ANTHROPIC_BASE_URL`, and the matching `*_BASE_URL` variables.

Estimated cost comes from the editable table in [`src/llm_race/pricing.py`](src/llm_race/pricing.py). Unknown models show a dash instead of a guessed price. Local Ollama and vLLM ids are treated as zero marginal API cost.

## YAML suites and assertions

```bash
llm-race suite examples/coding_suite.yaml
llm-race suite examples/json_extraction.yaml --demo
```

```yaml
name: coding-suite
models:
  - openai/gpt-4o-mini
  - deepseek/deepseek-chat
cases:
  - id: reverse-string
    prompt: Write a Python function named reverse_string. Return only the code.
    assertions:
      - type: contains
        value: "def reverse_string"
      - type: regex
        value: "return\\s+.+"
      - type: max_latency_ms
        value: 20000
      - type: max_cost_usd
        value: 0.05
```

Built-in evaluators: `contains`, `not_contains`, `regex`, `valid_json`, `json_keys`, `max_latency_ms`, `max_cost_usd`. With the `schema` extra, `json_schema` is also available.

`valid_json` and `json_keys` accept raw JSON or a fenced code block.

## Reports

Markdown is meant for GitHub, blogs, or posts. Winners are bolded.

HTML is a single self-contained file: no CDN, light and dark palettes, bar charts for TTFT, tok/s, latency, cost, and assertion pass rate, plus expandable model outputs.

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT
