# Hy4.1-flash & NemoChonk-Nano FITQ 2.0 Custom Engine (RDNA 3 / 3.5)

Custom C++20/HIP **multi-GPU + Host RAM tiered** engine prototype and RDNA 3 (`gfx1100` / `gfx1101`) `FITQ 2.0` GEMV kernels tested against REAL published checkpoints:
- **`Hy4.1-flash-FITQ2-3.05bpw`** (`83.58 GiB`, 53 shards, `U8`/`F16`, INT4 Engram, Vision, DFly2.1)
- **`NemoChonk-Nano-FITQ2-3.15bpw`** (`39.22 GiB`, 12 shards, `U32`/`F32`, 40 layers, 512 experts)

## Full-Model 3-Tier `WarpGrid` + AVX-512 VNNI (`Hy4.1-flash-FITQ2-3.05bpw`, Verified!)
Dropping [`src/cpu_fitq2_moe_avx512.hpp`](src/cpu_fitq2_moe_avx512.hpp) into `WarpGrid` (`src/models/hy4_flash/rocm/`) with 3-tier placement (`GPU0 11` + `GPU1 13` + `CPU 6C 17` in cached `hipHostMalloc(NonCoh)` + `mmap` `30.73 GiB` Engram + `16T` parallel gather + `GPU0` shared-MLP overlap) runs the full **`83.57 GiB`** checkpoint on **dual RDNA 3 (`36 GB` VRAM) + `59 GiB` DDR5** with zero weight disk-offload:

| Version (`16K` ctx, `FP8` KV, `11/13/17`) | `real_pp4952` | Plain `code` (`k=0`) | `DFly2.1` `code` | `prose` | `post-5K` |
|---|---:|---:|---:|---:|---:|
| **v1** (1T Engram, GTT scratch, `d4`) | `72.2 tok/s` | — | `14.42` | `8.89` | `7.97` |
| **v2** (16T Engram, VRAM scratch, `d2`) | `327.0 tok/s` | `12.85` | `18.26` | `11.58` | `15.26` |
| **v3** (+ VNNI, `nt=12`, `d2`) | `326.9 tok/s` | `17.03` | `23.99` | `11.29` | `18.33` |
| **v4** (+ `VPSHRDV`+dedup, `nt=6`, `d2`) | `326.8 tok/s` | `18.42` | `31.74` | `20.36` | `26.68` |
| **v5 (`k=0` plain, shared overlap, `nt=6`)** | `326.8 tok/s` | **`22.52`** | — | **`22.49`** | `21.25` |
| **v5 (`k=3`, `c=512`, `nt=6`)** | `326.9 tok/s` | — | **`33.48`** (`2.32×` v1) | `19.74` | **`28.63`** (`3.59×` v1) |
| **v5 (`k=2`, `c=1024`, `nt=6`, balanced)** | **`521.8 tok/s`** | — | **`32.38`** | **`21.12`** | **`26.58`** |
| **v5b (`k=3`, `16K`, `c=2048`, `10/12/19`)** | **`683.9 tok/s`** (`9.47×` v1) | — | `31.82` | `13.72`¹ | `25.65` |

*(¹ Keep `GTT <= 19.22 GiB` (`11/13/17`) on `59 GiB` RAM so the full `30.73 GiB` `mmap` Engram stays resident in Linux page cache. Standalone `cpu_fitq2_moe_avx512.hpp`: **`3.180 → 0.770 ms / 16 exp` (`4.13×`)**, `41.32 GB/s` 1T CPU read vs `6.0 GB/s` GPU `GTT` trellis; scalar parity `rel_l2 = 9.39e-7` (`fq2p5`), `9.72e-7` (`fq3`), VNNI `1.24%` (`max_abs=1.7e-5`). Matches `99.2%` plain / `97.0%` code of published 128 GB Strix Halo numbers (`22.7 / 34.5`).)*

**Build note:** Compile `src/main.cpp` **without** `-march=znver5` (avoids `__builtin_cpu_init()` error in HIP device pass); compile `model.hip`/`loader.hip` **with** `-march=znver5`.

### Dual-GPU `Hy4.1-Flash-Maya-XS` Tuning (`maya-hy4 v1.2.45`, Reference)
Using upstream [project-maya](https://github.com/peasantsmith/project-maya) `maya-hy4 v1.2.45` (`65,536` ctx, `q8` KV, mixed-GPU layer-split + `DFly2` shadow KV, `14,596 / 20,992` experts in VRAM, `HY4_SG_GRAPH=1 HY4_LANE_WAVE=1 HY4_GEMV_HIP_AHEAD=1 HY4_DFLY_GPU_EMB=1 HY4_DFLY_GRAPH=1 HY4_CREW_SPIN_MS=20`):
- **1× 7900 XT plain baseline:** `196.7 pp4K` | `19.67` code | `25.08` prose
- **2-GPU LS plain:** `601.8 pp4K` | `40.15` code | `40.76` prose
- **2-GPU LS prose peak (`--chunk 512 --reserve-gb 0.30 --draft 5 --draft-floor 0.65`):** `613.8 pp4K` | `71.55` code | **`54.46` prose**
- **2-GPU LS prefill peak (`--chunk 1024 --reserve-gb 0.18,0.28 --draft 5 --draft-floor 0.78`):** **`698.2 pp4K`** (`715.3` @ `16K` ctx) | `79.86` code | `44.21` prose
- **2-GPU LS code peak (`--chunk 768 --reserve-gb 0.18,0.28 --draft 5 --draft-floor 0.84`):** `656.6 pp4K` | **`80.23` code** (**`4.08×`** 1-GPU plain, **`83.03 tok/s`** sustained in real 7,181-token Python generation!) | **`53.10` post-4K**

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
