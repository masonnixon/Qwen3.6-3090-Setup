# Running Qwen3.6-27B on Mac (Apple Silicon)

Qwen3.6-27B runs well on Apple Silicon Macs thanks to unified memory — no VRAM ceiling to fight. This document covers hardware options, software frameworks, model formats, and what to expect.

## Architecture Note

Qwen3.6-27B uses a **Gated DeltaNet** hybrid architecture (not pure transformer or Mamba). The layout is 64 layers: `16 × (3 × DeltaNet → FFN → 1 × Standard Attention → FFN)`. This 3:1 linear-to-full-attention ratio matters because not all inference frameworks handle it correctly — see the MLX cache bug below.

## Hardware Options

Memory bandwidth is the bottleneck for token generation on Apple Silicon — the model reads all 27B weights each forward pass. More bandwidth = more tok/s.

| Machine | Starting Price | RAM Options | Bandwidth | Expected tok/s (Q4) |
|---|---|---|---|---|
| [Mac Mini M4 Pro](https://www.apple.com/shop/buy-mac/mac-mini) | $1,399 (24 GB) | 24 / 48 / 64 GB | 273 GB/s | ~25 tok/s |
| [Mac Studio M4 Max](https://www.apple.com/shop/buy-mac/mac-studio) | $1,999 (36 GB) | 36 / 48 / 64 / 128 GB | 410 GB/s | ~40 tok/s |
| [MacBook Pro 16" M5 Pro](https://www.apple.com/shop/buy-mac/macbook-pro/16-inch) | $3,099 (48 GB) | 24 / 48 / 64 GB | 307 GB/s | ~25 tok/s |
| [MacBook Pro 16" M5 Max](https://www.apple.com/shop/buy-mac/macbook-pro/16-inch) | $3,899 (36 GB) | 36 / 48 / 64 / 96 / 128 GB | 460–614 GB/s | ~40-60 tok/s |
| [Mac Studio M3 Ultra](https://www.apple.com/shop/buy-mac/mac-studio) | $3,999 (96 GB) | 96 / 256 GB | 819 GB/s | ~70+ tok/s |

Notes:
- Mac Pro was [discontinued by Apple in March 2026](https://www.macrumors.com/2026/03/26/apple-discontinues-mac-pro/). No M4 Ultra chip was ever produced.
- M5 Pro/Max MacBook Pros replaced M4 Pro/Max in March 2026.
- Mac Mini and Mac Studio have not been refreshed to M5 yet.
- The 24 GB Mac Mini *can* run Q4_K_M (17 GB) but leaves only ~5 GB for OS + context. 48 GB recommended.

### RAM is not upgradeable

Apple Silicon uses unified memory soldered directly to the chip package. **You cannot add or upgrade RAM after purchase.** Whatever configuration you buy is permanent. If there's any chance you'll want to run larger models in the future, buy more RAM now — it's a one-time decision.

### M5 Ultra Mac Studio is likely coming

As of April 2026, the M3 Ultra Mac Studio is the fastest Mac for LLM inference, but it's likely one generation away from being replaced. Apple's release pattern is consistent:

1. Base chip (M5, shipped late 2024)
2. Pro / Max (M5 Pro/Max MacBook Pro, shipped March 2026)
3. **Ultra (expected late 2026)**

The M5 Ultra would double the M5 Max die, likely delivering:
- ~1200+ GB/s memory bandwidth (vs M3 Ultra's 819 GB/s)
- Potentially 100+ tok/s for this model
- Same or larger RAM options (96 / 192+ GB)

**If you can wait ~6 months**, the M5 Ultra Mac Studio will be a significant generational jump. Buying the M3 Ultra now puts you one generation behind on a $4,000 machine.

### Recommendations by Use Case

**Budget / desktop only:** Mac Mini M4 Pro 48 GB ($1,599) — best value. ~25 tok/s, plenty of room for Q4 with decent context.

**Best balance:** Mac Studio M4 Max 128 GB (~$3,399) — 40 tok/s, room for Q6/Q8 quantizations and massive context windows. Won't sting as much when the M5 Ultra drops.

**Maximum performance (today):** Mac Studio M3 Ultra 96 GB ($3,999) — 70+ tok/s with 819 GB/s bandwidth. Can run Q8 (28.6 GB) with 128K+ context. Consider the 256 GB config if you want headroom for larger models.

**Maximum performance (wait):** M5 Ultra Mac Studio (expected late 2026) — likely 100+ tok/s with ~1200+ GB/s bandwidth. Best option if you're not in a rush.

**Portable:** MacBook Pro 16" M5 Max 48 GB (~$4,099) — 40-60 tok/s on the go. Best laptop option.

## Model Formats

### GGUF (for llama.cpp, Ollama, LM Studio)

| Quantization | Size | Quality | Source |
|---|---|---|---|
| Q4_K_M | 16.8 GB | Good | [unsloth/Qwen3.6-27B-GGUF](https://huggingface.co/unsloth/Qwen3.6-27B-GGUF) |
| Q5_K_M | 19.5 GB | Better | [unsloth/Qwen3.6-27B-GGUF](https://huggingface.co/unsloth/Qwen3.6-27B-GGUF) |
| Q6_K | 22.5 GB | Very good | [unsloth/Qwen3.6-27B-GGUF](https://huggingface.co/unsloth/Qwen3.6-27B-GGUF) |
| Q8_0 | 28.6 GB | Near-lossless | [unsloth/Qwen3.6-27B-GGUF](https://huggingface.co/unsloth/Qwen3.6-27B-GGUF) |

### MLX (Apple-native)

| Variant | Size | Source |
|---|---|---|
| 4-bit | 16.1 GB | [mlx-community/Qwen3.6-27B-4bit](https://huggingface.co/mlx-community/Qwen3.6-27B-4bit) |
| 4-bit Dynamic 2.0 | 26.2 GB | [unsloth/Qwen3.6-27B-UD-MLX-4bit](https://huggingface.co/unsloth/Qwen3.6-27B-UD-MLX-4bit) |

### Ollama (easiest setup)

```bash
ollama run qwen3.6:27b
```

Uses Q4_K_M (17 GB). Available at [ollama.com/library/qwen3.6:27b](https://ollama.com/library/qwen3.6:27b).

## Software Frameworks

| Framework | URL | Status with Qwen3.6-27B |
|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | github.com/ggml-org/llama.cpp | **Best option.** Handles DeltaNet hybrid correctly. Prefix cache works. |
| [Ollama](https://ollama.com) | ollama.com | Works for text. Vision support uncertain. Uses llama.cpp under the hood. |
| [LM Studio](https://lmstudio.ai) | lmstudio.ai | Works with GGUF backend. Avoid the MLX backend (cache bug). |
| [MLX](https://github.com/ml-explore/mlx) / [mlx-lm](https://github.com/ml-explore/mlx-lm) | github.com/ml-explore/mlx | **Broken prefix cache** for hybrid models ([mlx-lm#980](https://github.com/ml-explore/mlx-lm/issues/980)). See below. |

### The MLX Cache Bug

MLX has a critical issue with Qwen3.6's hybrid DeltaNet architecture: prefix caching silently fails. In multi-turn conversations, every message reprocesses the full context from scratch. A reported 60 tok/s drops to ~3-5 tok/s in practice for multi-turn or agentic use.

**Workarounds:**
- Use llama.cpp / llama-server instead (most reliable)
- Use LM Studio with the GGUF backend, not MLX backend
- Use [oMLX](https://github.com/nicholasgasior/omlx) (alternative MLX server with tiered KV cache)

### What Doesn't Work on Mac

- **MTP speculative decoding** — the DeltaNet recurrent state can't be rolled back on draft token rejection. No 3x speed boost like on NVIDIA GPUs. Raw generation speed is what you get.
- **Vision via Ollama** — requires separate mmproj GGUF file; Ollama integration is uncertain. Use llama-server with `--mmproj` flag for vision.

## Comparison: Mac vs RTX 3090

| | RTX 3090 (native Linux) | RTX 3090 (WSL2) | Mac Mini M4 Pro 48GB | Mac Studio M4 Max 64GB |
|---|---|---|---|---|
| Quantization | INT4 AutoRound | INT4 AutoRound | Q4_K_M / Q6_K | Q6_K / Q8_0 |
| Generation speed | ~85 tok/s (MTP) | ~12.5 tok/s | ~25 tok/s | ~40 tok/s |
| Max context | 20K–75K | 8K | 32K+ | 64K+ |
| VRAM / memory | 24 GB (dedicated) | 22.75 GB (WDDM) | 48 GB (unified) | 64 GB (unified) |
| MTP spec decode | Yes (3x boost) | No | No | No |
| Price | ~$800 used | ~$800 used | $1,599 | ~$2,599 |

The RTX 3090 with MTP on native Linux wins on raw speed (85 tok/s), but Macs with 48+ GB unified memory offer larger context windows and higher quantization quality (Q6/Q8 vs INT4) — which matters more for coding assistant and agentic use cases.

## Quick Start (Mac)

The fastest path to running Qwen3.6-27B on Mac:

```bash
# Install Ollama
brew install ollama

# Pull and run
ollama run qwen3.6:27b
```

For an OpenAI-compatible API server (like the vLLM setup in this repo):

```bash
# Install llama.cpp
brew install llama.cpp

# Download Q4_K_M GGUF from HuggingFace
# (use huggingface-hub CLI or download manually)
pip install huggingface-hub
hf download unsloth/Qwen3.6-27B-GGUF Qwen3.6-27B-Q4_K_M.gguf --local-dir ./models

# Start OpenAI-compatible server
llama-server -m ./models/Qwen3.6-27B-Q4_K_M.gguf \
  --port 8020 \
  --ctx-size 32768 \
  --n-gpu-layers 99
```
