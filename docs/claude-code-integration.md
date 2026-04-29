# Using Qwen3.6-27B as a Claude Code Backend

Claude Code (Anthropic's CLI coding agent) can be pointed at a local Ollama server instead of the Claude API. This gives you a free, private coding assistant running entirely on your hardware.

## Requirements

- Ollama v0.14.0+ (added Anthropic Messages API compatibility)
- Qwen3.6-27B loaded in Ollama (see main README for setup)

## Setup

### Option 1: Environment variables

```bash
export ANTHROPIC_AUTH_TOKEN=ollama
export ANTHROPIC_API_KEY=""
export ANTHROPIC_BASE_URL=http://localhost:11434
claude --model qwen3.6:27b
```

### Option 2: Ollama shortcut

```bash
ollama launch claude --model qwen3.6:27b
```

### Using a text-only model (recommended)

If you imported a text-only GGUF as `qwen3.6-27b-text`:

```bash
export ANTHROPIC_AUTH_TOKEN=ollama
export ANTHROPIC_API_KEY=""
export ANTHROPIC_BASE_URL=http://localhost:11434
claude --model qwen3.6-27b-text
```

## What works

- Single-file edits and code generation
- Q&A about your codebase
- Autocomplete-style suggestions
- Tool calling (read/write files, run commands)
- Thinking/reasoning mode (Qwen3.6 has native chain-of-thought)

## What doesn't work (or works poorly)

- **Edit accuracy**: ~82% vs Claude's ~98%. Expect more failed edits and retry loops, especially on complex changes.
- **Multi-file refactors**: Long agentic tool chains (read file -> think -> edit -> run tests -> fix -> repeat) degrade significantly. Qwen's tool calling is less reliable across many sequential steps.
- **Claude-specific features**: Extended thinking, adaptive reasoning, effort levels, and 1M context are detected by model ID and disabled for non-Claude models.
- **Complex multi-step reasoning**: INT4 quantization loses quality on intricate logic compared to full-precision Claude models.

## Ollama Cloud

Ollama has a hosted cloud service ([ollama.com/pricing](https://ollama.com/pricing)) with free, Pro ($20/mo), and Max ($100/mo) tiers. However, **Qwen3.6 27B is not available as a cloud model** as of April 2026. Only `qwen3.5:cloud` variants exist. Cloud models use a `:cloud` suffix (e.g., `qwen3.5:cloud`).

| Plan | Cost | Concurrent Models | Usage |
|------|------|--------------------|-------|
| Free | $0 | 1 | Light — chatting, evaluating, coding with smaller models |
| Pro | $20/mo | 3 | 50x Free |
| Max | $100/mo | 10 | 5x Pro |

Usage is billed by GPU time, not per token. Session limits reset every 5 hours, weekly limits every 7 days.

## Performance expectations

On an RTX 3090 with Qwen3.6-27B Q4_K_M:

| Metric | Local Qwen3.6 | Claude Sonnet (API) |
|--------|---------------|---------------------|
| Generation speed | ~20-32 tok/s | ~80-100 tok/s |
| Edit accuracy | ~82% | ~98% |
| Context window | 32K (VRAM-limited) | 200K |
| Cost | Free (electricity) | ~$3/MTok input, $15/MTok output |
| Privacy | 100% local | Data sent to Anthropic |
| Multi-step agents | Unreliable | Reliable |

## Cloud API Providers (as of April 2026)

Qwen3.6-27B is available from these cloud providers, all with OpenAI-compatible APIs:

| Provider | Model ID | Input $/M | Output $/M | Context | Tool Calling |
|---|---|---|---|---|---|
| [OpenRouter](https://openrouter.ai/qwen/qwen3.6-27b) | `qwen/qwen3.6-27b` | $0.325 | $3.25 | 256K | Yes |
| [Alibaba DashScope](https://www.alibabacloud.com/help/en/model-studio/compatibility-of-openai-with-dashscope) | `qwen3.6-27b` | $0.60 | $3.60 | 262K | Yes |
| [AI/ML API](https://docs.aimlapi.com/api-references/text-models-llm/alibaba-cloud/qwen3.6-27b) | `alibaba/qwen3.6-27b` | N/A | N/A | 262K | Yes |

Not yet available on: Together.ai, Groq, Hyperbolic, DeepInfra (MoE variant only).

Fireworks offers `qwen3p6-plus` ($0.50/$3.00/M) but that's Alibaba's closed commercial model, not the open-weight 27B.

### Using cloud Qwen3.6 with Claude Code

Claude Code's native OpenRouter integration only supports Anthropic models. To use Qwen3.6-27B, you need an API translation proxy:

**Option A: y-router** (hosted Cloudflare Worker)
```bash
set ANTHROPIC_BASE_URL=https://cc.yovy.app
set ANTHROPIC_API_KEY=sk-or-your-openrouter-key
set ANTHROPIC_MODEL=qwen/qwen3.6-27b
claude
```

**Option B: claude-code-router** (local npm proxy)
```bash
npm install -g @musistudio/claude-code-router
```

Configure `~/.claude-code-router/config.json`:
```json
{
  "Providers": [
    {
      "name": "openrouter",
      "api_base_url": "https://openrouter.ai/api/v1/chat/completions",
      "api_key": "${OPENROUTER_API_KEY}",
      "models": ["qwen/qwen3.6-27b"]
    }
  ]
}
```

Then:
```bash
set ANTHROPIC_BASE_URL=http://localhost:3456
ccr start
claude
```

Cloud speed (~80+ tok/s) eliminates the latency issue but the edit accuracy (~82%) and tool calling reliability limitations remain.

## When to use which

- **Use local Qwen3.6** for: quick questions about code, simple edits, private/airgapped work, learning/experimentation
- **Use Claude** for: complex refactors, multi-file changes, production-critical edits, anything requiring high edit accuracy
