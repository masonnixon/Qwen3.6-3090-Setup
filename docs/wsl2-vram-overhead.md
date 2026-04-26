# WSL2 VRAM Overhead on GeForce GPUs

Docker containers on WSL2 see ~22.75 GiB of the RTX 3090's 24 GiB VRAM, losing ~1.25 GiB to Windows WDDM (Windows Display Driver Model) kernel-mode overhead. This document covers what causes it and what (if anything) can be done.

## Root Cause

The overhead comes from WDDM kernel-mode management structures, page tables, and compositor allocations. It is reserved by the Windows GPU driver *before* WSL2 sees the device. The Linux-side `dxgkrnl` driver in WSL2 receives whatever VRAM the host has left over — there is no mechanism to reclaim the host reservation.

## Approaches That Don't Work

| Approach | Why |
|---|---|
| TCC mode | NVIDIA blocks TCC on all GeForce cards at the driver level. Only Quadro/Tesla can switch. |
| MCDM mode | Requires Windows 11 or Server 2025. Unproven for VRAM reduction on GeForce. Can brick GPU display requiring full driver reinstall. |
| Registry hacks | Cosmetic only — CUDA and NVML query hardware directly and ignore registry overrides. |
| Disabling DWM | Impossible — DWM is mandatory in Windows 10/11. |
| WSL2 `.wslconfig` tuning | The `memory=` setting controls system RAM, not GPU VRAM. No GPU-PV VRAM tunables exist. |
| Native Docker (bypass WSL2) | Not possible — GPU-enabled Linux containers on Windows require the WSL2 backend. |
| Newer NVIDIA drivers | No driver in the 500–596 range has reduced WDDM VRAM reservation. |
| Upgrading to Windows 11 | No documented difference in WDDM overhead magnitude. |

## Partial Mitigation: Offload Display to iGPU

If your CPU has integrated graphics (Intel UHD/Iris, AMD Radeon), connect your monitor to the motherboard video output and set the RTX 3090 as compute-only in Device Manager or NVIDIA Control Panel. This frees the compositor's framebuffer allocation from the discrete GPU.

**Expected recovery: 200–800 MB** (container may see ~23.0–23.5 GiB instead of ~22.75 GiB). The WDDM kernel overhead (~600–800 MB) persists regardless because WDDM still owns the device.

## Full Solution: Bare-Metal Linux

On native Linux, the full 24 GiB is available minus ~100–200 MB for the CUDA driver context. This eliminates all WDDM overhead and enables:
- `gpu-memory-utilization` up to 0.95
- CUDA graph compilation (no need for `--enforce-eager`)
- MTP speculative decoding (n=3, ~85 TPS vs ~12.5 on WSL2)
- 20K+ context window (vs 8K on WSL2)

## Impact on This Project

The `docker-compose.tools-text.yml` variant works around the WSL2 VRAM budget by disabling CUDA graphs, disabling MTP, and reducing context to 8K. On bare-metal Linux, the default `docker-compose.yml` should work as-is with 20K context and full MTP speculative decoding at ~85 TPS.

## References

- [NVIDIA Developer Forums: Windows 10 using ~1 GB for all GPUs (WDDM)](https://forums.developer.nvidia.com/t/windows-10-using-1-gb-of-memory-for-all-gpus-wddm/54408)
- [microsoft/graphics-driver-samples#103: WDDM vs TCC overhead](https://github.com/microsoft/graphics-driver-samples/issues/103)
- [Microsoft Learn: GPU Paravirtualization](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/gpu-paravirtualization)
- [NVIDIA Blog: Leveling up CUDA Performance on WSL2](https://developer.nvidia.com/blog/leveling-up-cuda-performance-on-wsl2-with-new-enhancements/)
