# Qwen4-35B-A3B (RDNA 3 / 3.5 Index)

Dedicated slot in `RDNA-Engine-Lab` for Qwen4-35B-A3B kernel notes and future consolidations.

## Existing Published Companion Repos
- **Vulkan patches (AMDVLK):** [FeliksMaks/Qwen4-Vulkan-AMD](https://github.com/FeliksMaks/Qwen4-Vulkan-AMD) (on top of `Maggus407/AMD-XTX-Qwen4-Engine`)
- **HIP/EXL3 highlights (verified RDNA 3):**
  - Zero-LDS 32-lane dense decode (`97.5%–99.2%` of nominal peak VRAM bandwidth on `gfx1100`)
  - RDNA 3 WMMA BF16 prefill (`64.9–66.1 TFLOPS`)
  - `EXL3` 8-wave occupancy + hoisted LDS loads + dual accumulators + `t` unroll (`+49.7%` on `4.0 bpw` linear)

*Hardware-specific machine paths and private calibration files are intentionally excluded.*
