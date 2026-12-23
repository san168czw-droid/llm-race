# llm-race

在终端里并排竞速多个大模型。工具会测量首 token 时间（TTFT）、吞吐、总延迟和估算费用，并导出可分享的 Markdown / HTML 成绩单。

[![CI](https://github.com/san168czw-droid/llm-race/actions/workflows/ci.yml/badge.svg)](https://github.com/san168czw-droid/llm-race/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

![llm-race demo](docs/demo.svg)

[English README](README.md)

## 30 秒上手

不需要任何 API Key：

```bash
pip install -e .
llm-race --demo
```

演示模式会在本地模拟四个旗舰模型的流式输出，并实时刷新成绩表。

同一次运行也可以导出报告：

```bash
llm-race --demo --markdown report.md --html report.html
```

## 安装

```bash
pip install -e .
# 或
uvx --from . llm-race --demo
```

如需 JSON Schema 校验：

```bash
pip install -e ".[schema]"
```

## 用自己的提示词竞速

先配置需要的密钥，再指定一个或多个模型：

```bash
export OPENAI_API_KEY=...
export XAI_API_KEY=...
export DEEPSEEK_API_KEY=...

llm-race run "Explain Raft consensus in 3 bullets" \
  -m openai/gpt-4o-mini \
  -m xai/grok-3-mini \
  -m deepseek/deepseek-chat
```

常用参数：`--system`、`--max-tokens`、`--temperature`、`--timeout`、`--markdown`、`--html`。

## 支持的服务商

| 服务商 | 模型 id 示例 | API Key | 协议 |
| --- | --- | --- | --- |
| OpenAI | `openai/gpt-4o-mini` | `OPENAI_API_KEY` | OpenAI 兼容流式接口 |
| xAI | `xai/grok-3-mini` | `XAI_API_KEY` | OpenAI 兼容流式接口 |
| DeepSeek | `deepseek/deepseek-chat` | `DEEPSEEK_API_KEY` | OpenAI 兼容流式接口 |
| MiniMax | `minimax/minimax-text-01` | `MINIMAX_API_KEY` | OpenAI 兼容流式接口 |
| Cerebras | `cerebras/llama-3.3-70b` | `CEREBRAS_API_KEY` | OpenAI 兼容流式接口 |
| OpenRouter | `openrouter/openai/gpt-4o-mini` | `OPENROUTER_API_KEY` | OpenAI 兼容流式接口 |
| Ollama | `ollama/llama3.2` | 可选 `OLLAMA_API_KEY` | 本地 OpenAI 兼容流式接口 |
| vLLM | `vllm/my-model` | 可选 `VLLM_API_KEY` | 本地 OpenAI 兼容流式接口 |
| Anthropic | `anthropic/claude-3-5-haiku` | `ANTHROPIC_API_KEY` | Messages API 流式接口 |
| Google Gemini | `google/gemini-2.0-flash` | `GOOGLE_API_KEY` 或 `GEMINI_API_KEY` | `streamGenerateContent` |

可用 `OPENAI_BASE_URL`、`OLLAMA_BASE_URL`、`ANTHROPIC_BASE_URL` 以及对应的 `*_BASE_URL` 覆盖默认地址。

费用估算来自可编辑的 [`src/llm_race/pricing.py`](src/llm_race/pricing.py)。未知模型显示为破折号，不会猜测价格。本地 Ollama 与 vLLM 按零边际 API 成本计算。

## YAML 套件与断言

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

内置断言：`contains`、`not_contains`、`regex`、`valid_json`、`json_keys`、`max_latency_ms`、`max_cost_usd`。安装 `schema` extra 后还可使用 `json_schema`。

`valid_json` 与 `json_keys` 既能解析纯 JSON，也能解析 Markdown 代码块中的 JSON。

## 报告

Markdown 适合贴到 GitHub、博客或社交平台，优胜指标会加粗。

HTML 是单文件成绩单：不依赖 CDN，支持浅色/深色，并用条形图比较 TTFT、tok/s、延迟、费用和断言通过率，模型输出可展开查看。

## 开发

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

详见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 许可证

MIT
