# Hy4.1-flash & NemoChonk-Nano FITQ 2.0 Custom Engine (RDNA 3 / 3.5)

Custom C++20/HIP **multi-GPU + Host RAM tiered** engine prototype and RDNA 3 (`gfx1100` / `gfx1101`) `FITQ 2.0` GEMV kernels tested against REAL published checkpoints:
- **`Hy4.1-flash-FITQ2-3.05bpw`** (`83.58 GiB`, 53 shards, `U8`/`F16`, INT4 Engram, Vision, DFly2.1)
- **`NemoChonk-Nano-FITQ2-3.15bpw`** (`39.22 GiB`, 12 shards, `U32`/`F32`, 40 layers, 512 experts)

## Why a Custom Multi-GPU + RAM Tiered Engine?
Single-GPU unified-memory runtimes (`WarpGrid v0.12.3`) require `>=84 GiB` free on a single device (`memory plan: 83.86 GiB for 19.80 GiB free VRAM -> exit`).
With 3-tier placement across dual discrete RDNA 3 GPUs (20 GB + 16 GB) + Host DDR5 RAM:
- **`Hy4.1-flash-FITQ2-3.05bpw` (`83.58 GiB`):** `GPU0 18.70 GiB` + `GPU1 14.55 GiB` + `Host RAM 49.60 / 52.00 GiB` (`status=FITS`, zero NVMe stalls)
- **`NemoChonk-Nano-FITQ2-3.15bpw` (`39.22 GiB`):** `GPU0 18.70 GiB` + `GPU1 14.55 GiB` + `Host RAM 3.50 / 52.00 GiB` (`status=FITS`, **91.1% VRAM-resident!**)

## Verified Real-Tensor RDNA 3 Kernel Benchmarks (Cold VRAM Ring >=325 MB)
| GPU & Real Tensor | Generic `v1` | Fast `v1` | **`v7_row_owner` (FP32-exact)** | **`v8_row_sudot4` (int8 `sudot4`)** | Speedup vs Generic `v1` |
|---|---|---|---|---|---|
| **RX 7900 XT `Hy4.1 fq4`** `[3072,13824]` | `621.59 us` (`34.3 GB/s`) | `362.62 us` (`58.7 GB/s`) | **`34.49 us` (`617.5 GB/s`, `rel=7.7e-7`)** | **`32.39 us` (`657.4 GB/s`, `rel=3.6e-3`)** | **`19.2x`** |
| **RX 7800 XT `Hy4.1 fq4`** `[3072,13824]` | `810.62 us` (`26.3 GB/s`) | `271.57 us` (`78.4 GB/s`) | **`49.04 us` (`434.2 GB/s`, `rel=7.7e-7`)** | **`39.97 us` (`532.7 GB/s`, `rel=3.6e-3`)** | **`20.3x`** |
| **RX 7900 XT `NemoChonk fq6`** `[12288,3072]` | `227.92 us` (`124.5 GB/s`) | `63.59 us` (`446.2 GB/s`) | **`41.43 us` (`684.9 GB/s`, `rel=9.4e-7`)** | **`40.70 us` (`697.2 GB/s`, `rel=3.6e-3`)** | **`5.6x`** |
| **RX 7800 XT `NemoChonk fq6`** `[12288,3072]` | — | `81.13 us` (`349.7 GB/s`) | **`53.19 us` (`533.4 GB/s`, `rel=9.4e-7`)** | **`50.75 us` (`559.0 GB/s`, `rel=3.6e-3`)** | **`1.6x` vs `v1`** |
| **RX 7900 XT `Hy4.1 fq5`** `[3072,8192]` | `205.90 us` (`76.6 GB/s`) | — | **`29.20 us` (`540.0 GB/s`, `rel=9.7e-7`)** | **`31.46 us` (`501.2 GB/s`, `rel=3.6e-3`)** | **`7.05x`** |
| **RX 7900 XT `Hy4.1 fq2p5` `k=8` MoE** | — | `83.99 us` (`8x single`) | **`26.31 us` (`450.4 GB/s`, `grouped`)** | **`22.56 us` (`525.4 GB/s`, `grouped`)** | **`3.72x` vs `8x`** |
| **RX 7900 XT `Hy4.1 fq3` `k=8` MoE** | — | `55.60 us` (`8x single`) | **`14.30 us` (`497.2 GB/s`, `grouped`)** | **`13.17 us` (`539.8 GB/s`, `grouped`)** | **`4.22x` vs `8x`** |
| **RX 7900 XT `Hy4.1 fq3p5` `k=8` MoE** | — | `56.72 us` (`8x single`) | **`15.94 us` (`520.0 GB/s`, `grouped`)** | **`14.89 us` (`556.6 GB/s`, `grouped`)** | **`3.81x` vs `8x`** |

**Why `1x_grouped` MoE wins:** Launching `grid.z = k` (`k=8` active experts in one kernel launch) slashes launch overhead 8x and raises routed MoE bandwidth from `128–146 GB/s` → **`525–557 GB/s`** on RX 7900 XT (`335–441 GB/s` on RX 7800 XT), bringing 41 layers of VRAM-resident `Hy4.1` `k=8` routed MoE to **`~1.80 ms/tok` total across GPU0+GPU1**.

**Why `row_owner` wins:** Each thread owns all 4 groups (`cg=0..3`) of row `r` inside a 16x16 tile -> **4x fewer global loads, zero `__shfl_xor`, algebraic `- CENTRE * acc_x`, zero LDS inside the `tk` loop.** Adding `__builtin_amdgcn_sudot4` with exact `x_qsum` centering reaches **90.7%–95% of physical GDDR6 peak bandwidth**.

## What Works Today (Verified)
- **`fitq2_format.zig`** — Standalone Zig `0.17.0` FITQ 2.0 layout parser, all 15 codes (`fq0p5`..`fq6`), `F16`/`F32` `s_row`, FWHT-128 rotation, INT4 Engram decoder — **4/4 `zig test` passing**.
- **`fitq2_dequant_rdna3.hip`** — Self-contained RDNA 3 `.hsaco` module (`gfx1100` & `gfx1101`, `33K` each) containing:
  - `fitq2_rotate_act_b128_f32` (`rel_max = 1.19e-7` vs CPU double FWHT-128)
  - `fitq2_dequant_matrix_f32`, `fitq2_gemv_f32` (generic 15-code baseline, `rel_l2 = 1.09e-6` Hy4.1 / `5.04e-7` NemoChonk)
  - `fitq2_gemv_fq4_row_f32`, `fitq2_gemv_fq6_row_f32` (`617–685 GB/s`, FP32-exact)
  - `fitq2_gemv_fq4_row_sudot4`, `fitq2_gemv_fq6_row_sudot4` (`657–697 GB/s`, int8 `sudot4`)
  - `fitq2_engram_int4_lookup_f32`
- **`src/hy41-real-parity`** — Loads REAL packed tensors + sign tables directly from `.safetensors` shards, launches `.hsaco` kernels on GPU, and verifies against double-precision CPU reference.
- **`src/hy41-tiered-probe`** — Multi-GPU + Host RAM 3-tier placement planner (`--layers 42` for Hy4.1, `--layers 40` for NemoChonk).
- **`patches/FITQ2_HY41_SCHEMA_PATCH.md`** — 5 surgical hunks enabling TensorFold `v1.5.0` `zig/src/core/fitq2.zig` to read published `Hy4.1` `U8`/`F16` shards.

## Credits
Format & golden-vector references from [WarpGrid](https://github.com/cglab-public/warpgrid) (`v0.12.3`), [TensorFold](https://github.com/ashhart/TensorFold) (`v1.5.0`, Apache-2.0), and [FITQ](https://github.com/Morrowmake/fitq). See root [CREDITS.md](../../CREDITS.md).
