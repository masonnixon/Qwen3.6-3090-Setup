# Running Qwen3.6-27B on a Single RTX 3090: A Practical Guide Through Every Dead End

Running a 27-billion parameter language model on consumer hardware sounds straightforward until you actually try it. This is the story of getting Qwen3.6-27B running on a single RTX 3090 — the wrong turns, the VRAM math that doesn't add up, the GPU that throttles at 85C, and what actually works at the end.

## The Goal

Run Qwen3.6-27B locally as a coding assistant. Ideally fast enough to use interactively, with enough context window for real source files, and with tool calling support for an agentic workflow. The hardware: an AMD Ryzen 9 5900X, 128 GB DDR4, an NVIDIA RTX 3090 (24 GB), and an EVGA 1300W PSU.

## Attempt 1: vLLM on Docker/WSL2

The starting point was an article by [@fzbcwvv](https://medium.com/@fzbcwvv) claiming 85 TPS with 125K context on a single 3090 using vLLM with Genesis patches and MTP speculative decoding. The setup was Docker Compose with a vLLM nightly image, Genesis v7.11 patches for Ampere FP8 support, and MTP (Multi-Token Prediction) speculative decoding.

It worked — partially. On WSL2, Docker containers see only ~22.75 GiB of the 3090's 24 GiB VRAM. The ~1.25 GiB gap is the Windows Display Driver Model (WDDM) overhead. It's not a driver bug or a misconfiguration. It's an architectural tax that every GPU pays on Windows, and there is no registry hack, TCC mode switch, or driver setting that eliminates it. Consumer GeForce cards are locked to WDDM — TCC mode is only available on Tesla/Quadro/A-series GPUs.

With 22.75 GiB visible, the INT4 model weights loaded fine (~17 GiB), but MTP speculative decoding requires an additional ~5 GiB of fixed-size runtime buffers regardless of how many draft tokens you configure. Even with n=1 (minimum), the buffers pushed total VRAM past what WSL2 could see:

```
ValueError: No available memory for the cache blocks.
Available KV cache memory: -0.82 GiB
```

Disabling MTP and CUDA graphs (`--enforce-eager`), and capping `gpu-memory-utilization` at 0.947, yielded a working server — but at 12.5 tok/s with only 8K context. The 85 TPS dream requires native Linux where WDDM overhead doesn't exist.

### What We Learned About WSL2 VRAM

- Containers always see ~22.75 GiB regardless of what's running on the host
- `gpu-memory-utilization` above 0.947 fails the initial VRAM check
- CUDA graph compilation adds ~0.4 GiB overhead — `--enforce-eager` reclaims it
- `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0` avoids an extra ~1 GiB reservation
- MTP speculative decoding is impossible on WSL2 at any setting

## Attempt 2: Add a Second GPU

The theory: add an RTX 3060 Ti, connect all monitors to it, and free the 3090 from display duties. This should recover 400-700 MB of VRAM — potentially enough for MTP.

Reality was more complicated. Adding the 3060 Ti caused Windows to silently roll back the NVIDIA driver from 596.21 to 560.94. vLLM requires CUDA 12.9+, which requires driver 580+. The fix was straightforward (reinstall 596.21), but it wasn't obvious until we saw `CUDA >= 12.9 required` errors.

Then vLLM landed on the wrong GPU. Setting `CUDA_VISIBLE_DEVICES=1` in the Docker Compose environment wasn't enough — the `deploy.resources.reservations.devices` section had `count: all`, which overrode the environment variable. The fix required both `CUDA_DEVICE_ORDER=PCI_BUS_ID` and changing to `device_ids: ["1"]`.

Even after all this, MTP still failed. The ~5 GiB fixed buffer overhead is inherent to the MTP implementation, not related to display VRAM. Adding a second GPU bought ~400 MB of headroom but the deficit was ~5 GiB. The math was never going to work on WSL2.

## Attempt 3: Ollama on Native Windows

Pivoting away from Docker/WSL2 entirely, we tried Ollama running natively on Windows. This bypasses WDDM overhead because Ollama talks directly to the GPU driver without the WSL2 virtualization layer.

The first run achieved 31.9 tok/s with Q4_K_M at 32K context — a 2.5x improvement over vLLM on WSL2. The GPU hit 93% utilization and 329W power draw (94% of TDP). The model loaded 100% on GPU with no CPU offload.

But the 3090, now running at 329W in the bottom PCIe slot with limited airflow, hit 85C and thermally throttled. The fans maxed at 100% and temperatures stabilized at the throttle threshold.

## The GPU Swap and WDDM Trap

To improve thermals, we physically swapped the GPUs: 3090 to the top slot (better airflow), 3060 Ti to the bottom. The MSI X570 Gaming Plus top slot is PCIe 4.0 x16 (CPU-direct), the bottom is PCIe 3.0 x4 (through the chipset). Better bandwidth and better cooling — seemed like a clear win.

After the swap, Ollama reported "22%/78% CPU/GPU" — the model was partially offloading to system RAM. Generation speed dropped from 31.9 to 7.9 tok/s. Investigation revealed the cause:

**Windows allocates WDDM resources proportional to the GPU's position in the adapter enumeration.** GPU 0 (the top PCIe slot on MSI X570) gets ~2,400 MiB of system overhead. GPU 1 gets ~419 MiB. Before the swap, the 3090 was GPU 1 (419 MiB overhead, ~23.6 GiB usable). After, it was GPU 0 (2,400 MiB overhead, ~21.6 GiB usable).

The MSI X570 Gaming Plus has no BIOS setting to control which slot initializes as the primary adapter. This is a Gigabyte-only feature on X570. We confirmed this by researching the BIOS manual, Win-Raid forums, and MSI community posts. The "Init Display First" option only appears when the CPU has integrated graphics (the 5900X has none).

### Workarounds We Found

1. **`num_gpu=999`**: Forces Ollama to put all model layers on GPU regardless of its VRAM estimation. This got the model back to 100% GPU with 32K context, but speed was 16-21 tok/s (down from 31.9) due to VRAM pressure leaving less room for KV cache.

2. **Swapping GPUs back**: Returns the 3090 to GPU 1 with 419 MiB overhead, restoring 31.9 tok/s — but at 85C with thermal throttling.

We created a permanent fix by baking `num_gpu=999` into a Modelfile derivative:

```
ollama create qwen3.6-27b-forced -f - <<EOF
FROM qwen3.6:27b
PARAMETER num_gpu 999
EOF
```

## The Vision Encoder Surprise

Further investigation revealed another VRAM consumer: the default `qwen3.6:27b` Ollama model includes a 27-block vision encoder that loads into VRAM at startup even when you never send images. This is confirmed behavior (Ollama GitHub issue #10889) — there is no flag to keep the vision projector on CPU.

The vision encoder consumes ~1.9 GiB. Combined with the 2.4 GiB WDDM overhead on GPU 0, that's 4.3 GiB lost before the model even loads its text weights.

We attempted to use a text-only GGUF from bartowski (no vision weights, ~17.5 GB). The model created and loaded successfully, but ran at 0.5 tok/s despite 100% GPU utilization. The bartowski GGUF has subtle architectural differences (GQA KV heads, imatrix quantization) that Ollama's llama.cpp backend handles poorly. The official Ollama blob is optimized in ways that third-party GGUF conversions are not.

## Ollama Environment Variable Gotchas

A recurring theme: Ollama's environment variable handling on Windows is fragile.

- `CUDA_VISIBLE_DEVICES` must be set as a **User environment variable** in Windows, not just in the current shell session
- The Ollama service (started via "ollama app.exe") spawns a child server process. Environment variables from PowerShell's `$env:` are inherited, but only if the Ollama app is started from that PowerShell session
- After any GPU change, you must: (1) update `CUDA_VISIBLE_DEVICES`, (2) run `wsl --shutdown` to reset WSL2's GPU state, (3) fully restart Ollama (kill all processes, not just the model)
- Other GPU-using Docker containers (Stable Diffusion, ComfyUI, etc.) may grab the 3090's VRAM if they default to GPU 0. We had to `docker compose down` three SD containers that were consuming ~500 MiB on the 3090

## Claude Code Integration

Ollama v0.14.0+ exposes an Anthropic Messages API-compatible endpoint, allowing Claude Code to use local models:

```bash
ANTHROPIC_AUTH_TOKEN=ollama ANTHROPIC_API_KEY="" ANTHROPIC_BASE_URL=http://localhost:11434 claude --model qwen3.6-27b-forced
```

In practice, Claude Code sends a massive system prompt (thousands of tokens of instructions about tools, coding patterns, and safety). Even a simple "hello" took 3+ minutes to get a response at 16 tok/s. The model works, but the latency makes iterative coding workflows painful.

Edit accuracy is the deeper problem: ~82% vs Claude's ~98%. At coding-agent scale, that means roughly 1 in 5 edits fails and needs to be retried or manually corrected. Multi-step tool chains (read → edit → test → fix) degrade significantly because errors compound across steps.

## Gemma 4 as an Alternative

We also evaluated Gemma 4 26B, a Mixture of Experts model with 26B total parameters but only ~3.8B active per token. At 8K context on the 3090, it achieves 80-110 tok/s — 2-3x faster than Qwen3.6. However, on coding benchmarks (BenchLM aggregate: 41.6 vs Qwen's 70.6), the quality gap is significant. Gemma 4 is a good complement for fast iteration on simple tasks but not a replacement for coding-heavy work.

## Final Configuration

**Hardware**: Ryzen 9 5900X, 128 GB DDR4, RTX 3090 (top slot), RTX 3060 Ti (bottom slot, display only), EVGA 1300W PSU

**Software**: Ollama native Windows, `qwen3.6-27b-forced` (official model + `num_gpu=999`)

**Performance**: 16-21 tok/s, 100% GPU, 32K context, ~75-78C sustained

**Environment variables**:
```
CUDA_VISIBLE_DEVICES=0
CUDA_DEVICE_ORDER=PCI_BUS_ID
```

## Limitations

### VRAM Is the Constraint, Not Compute

The RTX 3090 has more than enough compute for 27B INT4 inference. The bottleneck is fitting the model weights (~17 GB), vision encoder (~1.9 GB), KV cache (~6 GB at 32K), and WDDM overhead (~2.4 GB) into 24 GB. Every optimization in this project was about VRAM management, not compute efficiency.

### Windows WDDM Overhead Is Unavoidable

On Windows, every GPU loses VRAM to WDDM. GPU 0 loses ~2.4 GiB, secondary GPUs lose ~400 MiB. There is no setting, registry hack, or driver change that eliminates this on consumer GeForce cards. The only fix is bare-metal Linux, which eliminates the overhead entirely and enables MTP speculative decoding for ~85 tok/s.

### Speed vs Thermals Tradeoff

The 3090 in the bottom slot (GPU 1) gives better VRAM headroom (31.9 tok/s) but thermally throttles at 85C. In the top slot (GPU 0), it runs cooler (~75C) but loses VRAM to WDDM overhead (16-21 tok/s). There is no configuration that gives both optimal speed and optimal thermals on this motherboard.

### Not Viable as a Full Coding Agent

At 16-21 tok/s with 32K context and ~82% edit accuracy, the model is usable for quick questions and simple edits but not for sustained agentic coding workflows. Claude Code's system prompt alone consumes significant context and generation time. Complex multi-file refactors require the reliability and speed of cloud models.

### The 3060 Ti Has Limited Utility for Inference

The second GPU helps with context window expansion (32 GB combined VRAM enables 64K context) but hurts generation speed due to pipeline serialization and the 3060 Ti's lower memory bandwidth. For contexts up to 32K, the 3090 alone is faster.

### Third-Party GGUFs Are Unreliable on Ollama

Text-only GGUFs from bartowski and unsloth run at ~0.5 tok/s despite correct architecture. Ollama's official model blobs include optimizations that third-party GGUF conversions lack. Until Ollama adds a `--no-mmproj-offload` flag (issue #10889), the vision encoder will consume ~1.9 GiB even for text-only use.

## What Would Actually Fix This

1. **Bare-metal Linux**: Eliminates WDDM overhead, enables MTP speculative decoding, enables CUDA graphs. Expected: ~85 tok/s with 20K+ context. This is the single highest-impact change.

2. **Better cooling**: An AIO or aftermarket GPU cooler would allow the 3090 to run at full power in either slot without throttling. A $50-80 investment for ~2x speed improvement (bottom slot speed without thermal limits).

3. **More VRAM**: The RTX 5090 (32 GB) or a used A6000 (48 GB) would eliminate every VRAM constraint — full model, full context, MTP, CUDA graphs, no compromise. But that's a $1,000-2,000 investment.

4. **Wait for better software**: Ollama's `--no-mmproj-offload` flag, better third-party GGUF support, and improved multi-GPU scheduling would each recover meaningful VRAM or performance. These are all open GitHub issues.
