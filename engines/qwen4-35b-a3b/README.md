# Qwen4-35B-A3B (RDNA 3 / 3.5 Index)

## v1.4.0

- [Dual-GPU HIP DFlash2](hip-dflash2/) adds a single-slot greedy Maya CLI, GPU draft projections, a packed Wave32 Q8 path, a tiled top-16 selector and a hash-checking benchmark. Compare the results with MTP before switching.
- [Citri IQ4_XS](citri-iq4/) includes a Vulkan shader, workspace routing patch and verifier tests. The measured gain was 1.57–2.59% in controlled generation on SC117 with replayed widths.

## Existing Published Companion Repos
- **Vulkan patches (AMDVLK):** [FeliksMaks/Qwen4-Vulkan-AMD](https://github.com/FeliksMaks/Qwen4-Vulkan-AMD) (on top of `Maggus407/AMD-XTX-Qwen4-Engine`)
- **HIP/EXL3 highlights (verified RDNA 3):**
  - Zero-LDS 32-lane dense decode (`97.5%–99.2%` of nominal peak VRAM bandwidth on `gfx1100`)
  - RDNA 3 WMMA BF16 prefill (`64.9–66.1 TFLOPS`)
  - `EXL3` 8-wave occupancy + hoisted LDS loads + dual accumulators + `t` unroll (`+49.7%` on `4.0 bpw` linear)

## `v1.3.0` Patches (`patches/`)
1. **`citri_compact_dot_q4q5q6_coalesce.patch`** — Coalesces redundant packed-word reads in `compact_dot.glsl` (`G_Q4` `8→4`, `G_Q5` `16→5`, `G_Q6` `16→6` loads + hoisted scale word). Must be compiled into `build/workspace/*.spv` via `workspace-shader.rb`.
2. **`citri_tile_dot_lds_grid.patch`**, **`citri_reuse_gate_lds_grid.patch`**, **`citri_ffn_down_lds_grid.patch`** — Broadcasts IQ3/IQ2 codebook tables through `shared uint lds_grid[2048]` instead of repeated global reads.
   - Combined `build/workspace/` `width 8` verify (`SC117`): `9.605 →` **`9.389 ms`**, `verify_down` `1.492 →` **`1.297 ms` (`-13.1%`)**, `reuse_gate` `1.960 →` **`1.917 ms`**.
   - End-to-end `262K` ctx: **`SC117 edit 700.6`, `java 383.9 (+9.5%)`, `en 269.1 (+4.2%)`, `json 539.3 (+1.9%)`**; **`UD-IQ3_XXS edit 641.0`, `rust 414.9`, `json 502.0`**.
3. **`maya_qwen4moe_unlock_gfx1101.patch`** — Unlocks `gfx1101` (`RX 7800 XT`) in `dev_is_rdna3()` / `q4g_dec_mm.cu` / `q4k_gdn_wy_tc.h` / `q4k_fitq_mma_amd.h` (previously excluded, leaving the secondary card on generic fallbacks). **`PARITY_64=EXACT_MATCH`**, **`+23.7%` plain decode (`88.82 → 109.86 tok/s` @ `26,14`)**, **`+43.9%–65.0%` `PP4K`**.
   - Dual-GPU `UD-Q4_K_XL` (`23.37 GiB`, `100%` VRAM, `28,12`, `--kv q8`, `MTP+lookup`): **`114.12` plain (`34,6`) / `154.1` code / `145.7` prose / `185.3` post-4K / `3,165.2` `PP4K` (`3,323.9` plain)** (`2.18–2.33×` `llama-server` HIP baseline!).
4. **`maya_qwen4moe_ple_split_skip.patch`** — Skips standalone single-shard `engram-Q8_0.gguf_file` (`split.no=0`) cleanly when supplied via `--ple`.

*Hardware-specific machine paths and private calibration files are intentionally excluded.*
