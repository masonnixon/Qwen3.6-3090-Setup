# Qwen3.6-27B on a Single RTX 3090

Run [Qwen3.6-27B (INT4 AutoRound)](https://huggingface.co/Lorbus/Qwen3.6-27B-int4-AutoRound) on a single RTX 3090 (24GB) via vLLM with [Genesis patches](https://github.com/Sandermage/genesis-vllm-patches) and MTP speculative decoding.

Based on the article: **[An Overnight Stack for Qwen3.6-27B: 85 TPS, 125K Context, Vision — on One RTX 3090](https://medium.com/@fzbcwvv/an-overnight-stack-for-qwen3-6-27b-85-tps-125k-context-vision-on-one-rtx-3090-0d95c6291914)** by [@fzbcwvv](https://medium.com/@fzbcwvv), and the companion repo [noonghunna/qwen36-27b-single-3090](https://github.com/noonghunna/qwen36-27b-single-3090).

## Compose Variants

| Compose file | Context | Tools | Vision | Notes |
|---|---|---|---|---|
| `docker-compose.yml` (default) | 20K | Yes | Yes | Native Linux, MTP spec decode n=3 |
| `docker-compose.tools-text.yml` | 8K | Yes | No | WSL2-tested, enforce-eager |
| `docker-compose.longctx-experimental.yml` | 125K | No | Yes | Experimental, TurboQuant 3-bit KV |

The default config uses fp8_e5m2 KV cache with MTP speculative decoding (n=3) and is tuned for native Linux. The tools-text variant drops vision and CUDA graphs to fit within WSL2's reduced VRAM budget. The 125K variant uses TurboQuant 3-bit KV with cudagraph disabled to work around [vllm#40831](https://github.com/vllm-project/vllm/issues/40831).

### Windows / WSL2

Docker on WSL2 imposes a fixed ~1.25 GiB VRAM overhead (containers see ~22.75 GiB of 24 GiB). This means:
- `gpu-memory-utilization` above ~0.947 will fail the initial VRAM check
- CUDA graph compilation adds ~0.4 GiB overhead — use `--enforce-eager` to reclaim it
- Set `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0` to avoid an extra ~1 GiB reservation
- MTP speculative decoding may not work reliably under the tighter memory budget

Use `docker-compose.tools-text.yml` on WSL2 — it has been tested and validated on an RTX 3090 with driver 596.21.

### Dual-GPU Setup (WSL2 with second display GPU)

If you have a second GPU (even a low-end card like a GT 710), you can offload all display rendering to it and free ~400-700 MB of VRAM on the RTX 3090. This can recover enough headroom to re-enable MTP speculative decoding and CUDA graphs, getting close to native Linux performance (~65-85 TPS).

**Steps:**

1. Install the second GPU and connect all monitors to it
2. In NVIDIA Control Panel → Set PhysX Configuration, make the second GPU the primary display adapter
3. In Windows Display Settings, verify all displays are driven by the second GPU
4. In `docker-compose.yml`, uncomment the `CUDA_VISIBLE_DEVICES=0` line to pin vLLM to the RTX 3090:
   ```yaml
   - CUDA_VISIBLE_DEVICES=0
   ```
5. Restart WSL2 so the VM picks up the new GPU state:
   ```bash
   wsl --shutdown
   ```
6. Verify the 3090 reports more free VRAM inside the container:
   ```bash
   docker exec vllm-qwen36-27b nvidia-smi --query-gpu=memory.free --format=csv,noheader
   ```
   You should see ~23.0-23.5 GiB free (vs ~22.75 without display offloading).
7. Start with the default compose (not tools-text):
   ```bash
   cd compose && docker compose up -d
   ```

Both NVIDIA GPUs share the same WDDM driver, so not all overhead is eliminated. An AMD or Intel GPU as the display adapter would recover slightly more. The second GPU doesn't need to be powerful — it only needs to drive a desktop.

## Requirements

- NVIDIA RTX 3090 (24GB VRAM)
- NVIDIA driver 580+ (tested on 596.21)
- Docker with NVIDIA Container Toolkit
- ~20GB disk for model weights, ~36GB for the vLLM Docker image

## Setup

```bash
# 1. Clone Genesis patches
git clone --depth 1 https://github.com/Sandermage/genesis-vllm-patches.git patches/genesis

# 2. Download model (~20GB)
docker run --rm -v ./models:/models python:3.12-slim bash -c \
  "pip install -q huggingface-hub && hf download Lorbus/Qwen3.6-27B-int4-AutoRound --local-dir /models/qwen3.6-27b-autoround-int4"

# 3. Start the server
cd compose && docker compose up -d

# 4. Watch logs (wait for "Application startup complete")
docker logs -f vllm-qwen36-27b
```

## Usage

The server exposes an OpenAI-compatible API on port 8020:

```bash
curl http://localhost:8020/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3.6-27b-autoround","messages":[{"role":"user","content":"Capital of France?"}],"max_tokens":30}'
```

For the WSL2 variant:
```bash
cd compose && docker compose -f docker-compose.tools-text.yml up -d
```

## Performance

| | Native Linux (default) | WSL2 + dual GPU (default) | WSL2 single GPU (tools-text) |
|---|---|---|---|
| Generation speed | ~85 tok/s | ~65-85 tok/s | ~12.5 tok/s |
| Context window | 20K tokens | ~15-20K tokens | 8K tokens |
| MTP speculative decode | Yes (n=3, ~95% accept) | Yes | No |
| CUDA graphs | Yes | Yes | No (enforce-eager) |
| Vision | Yes | Yes | No |
| Tool calling | Yes | Yes | Yes |
| Concurrent requests | 1 | 1 | 1 |

The native Linux config gets ~85 TPS thanks to MTP speculative decoding (3 draft tokens with 97%/95%/91% acceptance rates) and CUDA graph compilation. On WSL2 with a single GPU, both are disabled to fit within the tighter VRAM budget, dropping throughput to ~12.5 tok/s. Adding a second GPU for display duties recovers enough VRAM to re-enable both features.

### Suitability as a coding agent

Tool calling works (the `qwen3_coder` parser is enabled), but there are practical limits:
- **8K context on WSL2** is tight — a single moderately-sized source file can fill it. Coding agents typically need 32K+ for file contents, tool results, and conversation history.
- **12.5 tok/s on WSL2** means a 1000-token response takes ~80 seconds. Usable for one-shot questions, painful for iterative agent loops.
- **INT4 quantization** loses some quality vs full precision, particularly on complex multi-step reasoning.
- On **native Linux with 20K context and ~85 TPS**, the model is more viable for light coding assistance, though still constrained compared to cloud APIs.

## Stack

- **Model**: [Lorbus/Qwen3.6-27B-int4-AutoRound](https://huggingface.co/Lorbus/Qwen3.6-27B-int4-AutoRound) (AutoRound INT4, group_size 128, MTP head in BF16)
- **Engine**: vLLM nightly (0.19.2rc1.dev21), pinned by image SHA
- **Patches**: [Genesis v7.11](https://github.com/Sandermage/genesis-vllm-patches) (Ampere FP8 + TurboQuant + MoE + hybrid support) + [tolist cudagraph fix](https://github.com/noonghunna/qwen36-27b-single-3090)
- **Speculative decoding**: MTP n=3 (97%/95%/91% acceptance rates)

## Credits

- [@fzbcwvv](https://medium.com/@fzbcwvv) for the original article and [companion repo](https://github.com/noonghunna/qwen36-27b-single-3090)
- [Sandermage](https://github.com/Sandermage) for [Genesis vLLM patches](https://github.com/Sandermage/genesis-vllm-patches)
- [Lorbus](https://huggingface.co/Lorbus) for the AutoRound INT4 quantization
