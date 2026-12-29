# TensorFold v1.5.0 FITQ 2.0 (`hy_v4_flash`) AMD HIP Integration Plan

This plan maps the minimal changes needed to bring `cglab-org/Hy4.1-flash-FITQ2-3.05bpw` (`83.58 GiB`, 53 shards, INT4 Engram, DFly2.1, Vision) onto TensorFold v1.5.0's AMD HIP backend (`gfx1100` / `gfx1101` / `gfx1151`).

## Current Baseline (Verified in Source)
- **TensorFold v1.5.0 already has:**
  - Exact 15-code FITQ 2.0 math in `zig/src/core/fitq2_codes.zig` (bit-for-bit identical to WarpGrid `src/fitq2_format.hpp` and our `fitq2_format.zig`).
  - `hy4_flash` config, FP8/NVFP4/EXL3 weights, CUDA & Metal backends, `vision_config.zig` (357 lines), `fp8/vision.zig` (398 lines), `engram_trellis.zig` (553 lines).
  - Working HIP runtime/module loader (`zig/src/hip/{module,code_object,launch,stream,memory}.zig`) and generic HIP ops (`zig/kernels/hip/ops/`).
- **TensorFold v1.5.0 is missing:**
  - `zig/src/families/hy4_flash/hip/` (does not exist at all).
  - Published-checkpoint compatibility in `zig/src/core/fitq2.zig` (rejects `quant_method: "fitq2"`, missing `manifest`, flat `U8` `streams`, `F16` `s_row`, missing `L/V/centre/kS`, `engram_quant`/`engram_group_size: 96`, and 8-byte-aligned shards).
  - FITQ 2.0 HIP kernels (trellis decode, FWHT-128 activation rotation, WMMA prefill/batch GEMM, fused MoE gate/up + SwiGLU + down).
  - INT4 Engram lookup + projection path on HIP.
  - `vit.*` vision tower forward pass on HIP.
  - DFly2.1 5-layer drafter + verify path on HIP.

## Minimal File List to Wire Into TensorFold v1.5.0

### Phase 1: Reader & Layout Compatibility (~1–2 days)
1. `zig/src/core/fitq2.zig` — Add a relaxed/published profile (or v2.1 adapter) accepting:
   - `config.json`: `quant_method == "fitq2"` without required `manifest` key.
   - `meta`: allow published keys (`shards`, `required_features`, `target_backends`, `recipe_model`, `engram_quant`, `engram_group_size`, `eaq_eps`, `avg_bpw`).
   - Packed records: accept `code_id` lookup (derive `L/V/centre/kS` from `fitq2_codes.zig` instead of requiring redundant JSON fields), `streams` as flat `U8` rank-1 `[tiles * W * 4]`, and `s_row` as **`F16`** (2 B/row) alongside `F32`.
   - Exact records: allow `engram_quant` + `engram_group_size` (trust tensor shape `qweight[rows, head_dim/2]` = `96` rather than `meta.engram_group_size` = `128`).
   - Shard alignment: accept 8-byte-aligned `data_offset` (not strictly 256 B).
2. `zig/src/families/hy4_flash/fitq2_weights.zig` (new, reuse `fitq2_format.zig` helpers) — Maps the 43,882 manifest records into typed handles: 42 MoE/dense layers, uniform per-layer `(gate_up, down)` expert codes, 8 shared `sign_in` tables, 4 INT4 Engram tables, 5 DFly2.1 layers, 441 `vit.*` tensors.

### Phase 2: HIP Kernels (~3–5 days for correct decode; +1–2 weeks for WMMA speed)
3. `zig/kernels/hip/fitq2/fitq2_dequant_rdna3.hip` (promote from this prototype) — Build into `zig/kernels/hip/` `.hsaco` bundle for `gfx1100;gfx1101;gfx1151`.
4. `zig/kernels/hip/fitq2/fitq2_wmma_rdna3.hip` (new, modeled on WarpGrid's `models/hy4_flash/rocm/fitq2_tiles.hpp` + `fitq2.hip`):
   - Wave32 `TileReader<Decoder, kColumns>` using `__builtin_amdgcn_permlanex16` + `wmma16` (`v_wmma_f32_16x16x16_f16`) so each tile is decoded once across `M` rows.
   - Dynamic-exponent FP16 row gain (`row_gain_exponent`) for safe WMMA range.
   - Fused MoE `gate_up` (`fq2p5`) -> SwiGLU (limit `10.0`) -> FWHT-128 -> `down` (`fq3` / `fq3p5`) -> weighted sum.
5. `zig/kernels/hip/fitq2/engram_int4.hip` (promote `fitq2_engram_int4_lookup_f32` from this prototype + hash/multi-head gather matching `fp8/engram_hash.zig`).

### Phase 3: `hy_v4_flash` HIP Backend (~1–2 weeks)
6. `zig/src/families/hy4_flash/hip/model.zig` — Text backbone: embeddings, iHC (`hc_attn_layer`/`hc_mlp_layer`/`hc_head`), sandwich norms, MLA (12 layers) + SWA (30 layers) + compressed indexer (`topk=2048`, `group_topk=512`), `lm_head` (`fq6`).
7. `zig/src/families/hy4_flash/hip/engram.zig` — Host/UMA resident INT4 Engram lookup (30.73 GiB for L1/11/21/31; **note:** only fits resident on 128 GB UMA like Strix Halo, needs mmap/CPU gather or SSD streaming on 32 GB Strix Halo + 20 GB RX 7900 XT!).
8. `zig/src/families/hy4_flash/hip/moe.zig` — Router (`512` experts, `top_k=16`, `norm_topk_prob`, `routed_scaling_factor=3.998`), shared expert (`fq4`), routed experts (`fq2p5`/`fq3`/`fq3p5`).
9. `zig/src/families/hy4_flash/hip/vision.zig` — Port `vit.*` (27 layers, `hidden=1152`, `heads=16`, `intermediate=4304`, GELU, 2D RoPE, `perceive.proj.{0,2}` spatial merge 2×2, `image_newline`) reusing `zig/kernels/hip/ops/vision.hip` and `vision_config.zig`.
10. `zig/src/families/hy4_flash/hip/dfly.zig` — Optional Phase 4: 5-layer DFly2.1 drafter (`fq4`, `fuse012`, tap layers `[25,29,33,37,41]`, `logit_correction` rank 128).

### Phase 4: Verification Gate
- **CPU parity:** `zig test` against all 15 golden vectors + real shard slice decode (already passing in this prototype).
- **HIP parity:** Compare `fitq2_dequant_matrix_f32` and `fitq2_gemv_f32` output vs `fitq2_format.zig` (`max_abs < 1e-4` on random tiles).
- **End-to-end:** Teacher-forced top-1 logits vs WarpGrid v0.12.3 on `Hy4.1-flash-FITQ2-3.05bpw`.

## Honest Effort Estimate vs WarpGrid v0.12.3

| Area | WarpGrid v0.12.3 Status | TensorFold v1.5.0 Remaining Work |
|---|---|---|
| FITQ 2.0 format + 15-code math | Complete & shipped | ~1–2 days (`fitq2.zig` compat adapter; math already exists) |
| RDNA 3 FITQ2 WMMA + fused MoE | Complete (`fitq2.hip` 934L + `fitq2_tiles.hpp` 172L + `quant_skeleton.hpp`) | ~1–2 weeks (naive prototype -> WMMA `TileReader` + fused MoE + tuning) |
| `hy4_flash` text/MLA/SWA/iHC/compressed indexer on HIP | Complete & verified (54/54 E2E) | ~2–3 weeks (no `hy4_flash/hip/` exists yet; port from CUDA/Metal) |
| INT4 Engram (30.7 GiB) on HIP | Complete (100% resident on 128 GB) | ~2–4 days (resident) or ~1–2 weeks (paged/SSD offload for 32+20 GB rigs) |
| Vision tower (`vit.*`, 27L BF16) | Complete (`vision.hpp` 715L + HIP dispatch) | ~4–6 days |
| DFly2.1 5L speculative drafter | Complete (1.2–1.5× decode uplift) | ~1–2 weeks |
| **Total to match WarpGrid v0.12.3** | **Production (27–48 tok/s @ 128 GB Strix Halo)** | **~6–10 engineering weeks** |

> **Bottom line:** TensorFold v1.5.0 already has the right FITQ 2.0 trellis decoder math, so wiring a clean prototype is fast — but achieving WarpGrid v0.12.3 parity on `hy_v4_flash` (full MLA/SWA/iHC/compressed-indexer HIP backend + WMMA FITQ2 MoE + INT4 Engram + Vision + DFly2.1) is a multi-week effort. On a **52 GB total memory** workstation (`32 GB` UMA + `20 GB` eGPU), note that the `83.58 GiB` checkpoint (`46.7 GiB` routed experts + `30.7 GiB` Engram) cannot fit fully resident without SSD/host paging anyway — unlike 128 GB Strix Halo systems.
