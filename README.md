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

## Ollama (Native Windows)

Ollama bypasses WSL2 entirely and runs natively on Windows, avoiding the ~1.25 GiB WDDM overhead that Docker/WSL2 containers impose. This is the recommended approach for Windows users with a dual-GPU setup.

### Why Ollama over vLLM on Windows

- **No WSL2 VRAM tax**: Ollama sees the full ~24 GiB of VRAM
- **No MTP limitation**: vLLM's MTP speculative decoding requires ~5 GiB of fixed runtime buffers that don't fit in WSL2's reduced VRAM
- **Simpler setup**: No Docker, no Genesis patches, no container orchestration

### Setup

1. Install [Ollama for Windows](https://ollama.com/download/windows)
2. Pull the model:
   ```
   ollama pull qwen3.6:27b
   ```
3. Test:
   ```
   ollama run qwen3.6:27b "Hello"
   ```

### Dual-GPU Configuration (3090 compute + display GPU)

When both GPUs are installed, Ollama must be configured to use the 3090 exclusively. Without this, Ollama may auto-select the wrong GPU or partially offload to CPU.

**Environment variables** (set as User environment variables in Windows):
```
CUDA_VISIBLE_DEVICES=<3090_gpu_index>
CUDA_DEVICE_ORDER=PCI_BUS_ID
```

The GPU index depends on physical slot position:
- 3090 in top PCIe slot → `CUDA_VISIBLE_DEVICES=0`
- 3090 in bottom PCIe slot → `CUDA_VISIBLE_DEVICES=1`

**After setting env vars**, Ollama must be fully restarted (not just the model):
1. Kill all Ollama processes (Task Manager or `Stop-Process -Name ollama*`)
2. Relaunch Ollama

**After any physical GPU change** (swapping slots, adding/removing a card):
1. Update `CUDA_VISIBLE_DEVICES` to match the new GPU index
2. Run `wsl --shutdown` to reset WSL2's GPU state (even for native Ollama — WSL2's GPU manager affects system-wide WDDM allocations)
3. Restart Ollama
4. Reinstall NVIDIA driver if Windows rolled it back (adding a GPU can trigger a driver downgrade)

### Forced GPU Model (Recommended for Top Slot)

When the 3090 is in the top PCIe slot (GPU 0), create a model variant with `num_gpu=999` baked in to force 100% GPU loading:

```bash
# Create a forced-GPU variant from the official model
ollama create qwen3.6-27b-forced -f - <<EOF
FROM qwen3.6:27b
PARAMETER num_gpu 999
EOF
```

Then use `qwen3.6-27b-forced` instead of `qwen3.6:27b` in all commands. This ensures the model always loads fully on GPU regardless of WDDM overhead.

### Using with Claude Code

Ollama v0.14.0+ exposes an Anthropic Messages API-compatible endpoint. To use Qwen3.6-27B as a Claude Code backend:

```bash
ANTHROPIC_AUTH_TOKEN=ollama ANTHROPIC_API_KEY="" ANTHROPIC_BASE_URL=http://localhost:11434 claude --model qwen3.6-27b-forced
```

See [docs/claude-code-integration.md](docs/claude-code-integration.md) for details on what works and what doesn't.

### Vision Encoder VRAM Overhead

The default `qwen3.6:27b` Ollama tag includes a 27-block vision encoder that is **loaded into VRAM at startup even when no images are sent** ([ollama#10889](https://github.com/ollama/ollama/issues/10889)). This consumes ~1.9 GiB of VRAM. Third-party text-only GGUFs (bartowski, unsloth) exist but run at ~0.5 tok/s on Ollama due to backend incompatibilities with their GGUF conversions — the official Ollama model blob is significantly faster. Use the vision model with `num_gpu=999` until this is resolved upstream.

### GPU Slot Position and WDDM Overhead

Windows allocates significantly more WDDM (display driver) resources to GPU 0 (the primary adapter position, typically the top PCIe slot):

| 3090 position | System VRAM overhead | Usable VRAM | 100% GPU load? |
|---|---|---|---|
| Bottom slot (GPU 1) | ~419 MiB | ~23.6 GiB | Yes |
| Top slot (GPU 0) | ~2,400 MiB | ~21.6 GiB | Requires `num_gpu=999` |

The MSI X570 Gaming Plus (and other MSI X570 boards) have **no BIOS setting** to change which PCIe slot initializes as the primary display adapter. This is a Gigabyte-only feature. On MSI boards, the top slot always becomes GPU 0.

When the 3090 is in the top slot, use `num_gpu=999` in the Ollama API or Modelfile to force all model layers onto GPU. Without it, Ollama's auto-estimation will partially offload to CPU due to the reduced VRAM headroom.

### Using the 3060 Ti as a Second Compute GPU

Ollama can split a model across both GPUs using layer-based pipeline parallelism. Set `CUDA_VISIBLE_DEVICES=0,1` to expose both GPUs. This pools VRAM (24 + 8 = 32 GB) but does **not** improve generation speed.

**How it works**: Layers are assigned sequentially — GPU 0 processes its layers, passes activations to GPU 1, GPU 1 processes its layers. Only one GPU is active at a time per token. There is no true tensor parallelism in Ollama/llama.cpp.

**When to use it**:

| Context needed | Config | Expected speed | Notes |
|---|---|---|---|
| Up to 32K | 3090 only (`CUDA_VISIBLE_DEVICES=0`) | 16-31 tok/s | Best speed, model fits in 24 GB |
| 64K+ | Both GPUs (`CUDA_VISIBLE_DEVICES=0,1`) | ~15-20 tok/s | Only way to fit the larger KV cache |

**Why it doesn't help speed**: The 3060 Ti has half the memory bandwidth of the 3090 (448 vs 936 GB/s). In pipeline mode, the slower GPU becomes the bottleneck. Your bottom PCIe slot also runs at PCIe 3.0 x4 (~3.9 GB/s), though inter-layer activation transfers are small enough that this isn't the primary issue.

**Limitations**:
- No way to use GPU 1 for KV cache overflow only — Ollama splits everything (weights + KV cache) together
- The 3060 Ti is also driving displays, so its 8 GB is shared with desktop rendering
- Row-split mode (`-sm row`) exists in llama.cpp but is 2-3x slower than single GPU on consumer hardware
- True tensor parallelism (both GPUs computing simultaneously) requires vLLM or ExLlamaV2, neither of which runs natively on Windows

**Recommendation**: Keep `CUDA_VISIBLE_DEVICES=0` for daily use. Only expose both GPUs when you specifically need extended context (64K+) and can tolerate the speed hit.

### Performance (Ollama Native Windows)

Benchmarked with `qwen3.6:27b` (Q4_K_M, vision model) on RTX 3090, dual-GPU config:

| Config | GPU % | Context | tok/s | Notes |
|---|---|---|---|---|
| 3090 in bottom slot (GPU 1), auto | 100% | 32K | ~31.9 | Pre-swap, optimal VRAM |
| 3090 in top slot (GPU 0), auto | 81% | 32K | ~7.9 | WDDM overhead causes CPU spill |
| 3090 in top slot, `num_gpu=999` | 100% | 32K | ~16.3 | Forced GPU, VRAM-constrained |
| 3090 in top slot, `num_gpu=999` | 100% | 20K | ~18.3 | Reduced context helps |
| 3090 in top slot, `num_gpu=999` | 100% | 8K | ~21.2 | Best speed, smallest context |

The speed gap between bottom slot (~31.9 tok/s) and top slot (~16-21 tok/s) is due to VRAM pressure — with 2.4 GiB less headroom, the KV cache is smaller and memory operations are less efficient. To recover the full speed, swap the 3090 back to the bottom slot (GPU 1) at the cost of higher thermals (85C vs ~75C).

### Thermal Comparison by Slot Position

| | Bottom slot (pre-swap) | Top slot (post-swap) |
|---|---|---|
| Peak temp | 85C (throttled) | 66C (partial offload) |
| Peak power | 329W (94% TDP) | 157W (partial offload) |
| Peak fan | 100% | 48% |
| GPU utilization | ~93% | ~51% (CPU-bound) |

The top slot has better airflow, but the post-swap thermal data is invalid due to partial CPU offloading. A proper thermal comparison requires 100% GPU loading in both positions (pending text-only model test).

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
