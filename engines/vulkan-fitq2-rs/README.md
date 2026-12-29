# `vulkan-fitq2-rs` — Universal Cross-Vendor Rust + Vulkan 1.3 `FITQ 2.0` Engine

Zero ROCm. Zero CUDA. One MIT Rust (`ash 0.38`) + Vulkan 1.3 SPIR-V codebase that runs identically across **AMD RDNA 3/3.5 (Linux Mesa RADV & Windows AMDVLK), NVIDIA, and Intel** GPUs.

## Implemented Shaders (`shaders/`)
- **`fitq2_row_v2.comp`** — Full **15/15** `FITQ 2.0` packed codes (`fq0p5=0` through `fq6=14`, covering `Hy4.1-flash`, `NemoChonk-Nano`, and `Ling-3.3-flash`!), branchless SIMD `row_owner` decode, **exact signed `dotPacked4x8EXT`** (`GL_EXT_integer_dot_product`; XOR-`0x80808080` shift with adjusted `CENTRE_DOT4` for `fq5`/`fq5p5`/`fq6`). Includes `fq6_dot4_tpb2.spv` (`TILES_PER_BLK=2, KGROUPS=8`) fixing the 64-WG tail cliff on wide `o_proj [4096,8192]` (`331.7 → 726.6 GB/s`, **`+2.19×`**, `94.5%` ceiling on `RX 7900 XT`; `417.5 → 568.2 GB/s`, **`96.3%`** on `RX 7800 XT`!).
- **`fitq2_prefill_wmma_int8.comp`** — `VK_KHR_cooperative_matrix` **INT8** `16×16×16` prefill GEMM (`v_wmma_i32_16x16x16_iu8` on RDNA 3/3.5, IMMA/XMX on NVIDIA/Intel) for **all 15/15 codes** (`fq0p5..fq6`). Decodes 4 packed weights with a single **`p ^ 0x80808080u`** shift (zero floats, zero borrows!) and exact `(128.0 - CENTRE) * x_qsum[m]` bias correction in the epilogue (`rel_l2 = 2.8e-8..5.8e-8`!).
- **`vulkan_fitq2_ffn.rs`** (`fwht128_q8_row.comp` + `relu2.comp`) — Zero-CPU-roundtrip chained `NemoChonk L0` FFN prefill (`fwht128_q8_row → w1 [12288,3072] → relu2 → fwht128_q8_row → w2 [3072,12288]`, real `56.7 MB` `fq6`) with independent per-projection tile selection (`w1` vs `w2`).
- **`fitq2_moe_grouped.comp`** — Single-dispatch **`grid.z = k`** grouped `k=8` MoE kernel via **Vulkan 1.3 Buffer Device Addresses (`GL_EXT_buffer_reference`)** with zero descriptor rebinding between experts, hoisted loop-invariant shift math, and optional zero-LDS `subgroupShuffleXor` reduction.
- **`fitq2_prefill_gemm.comp`** — Batched `DOT4` prefill GEMM (`BM=4, 8, 16, 32`) for portable high-bandwidth prompt processing without requiring matrix cores (`5.15×` DRAM peak on `Radeon 8060S`, `3.20 TB/s` eff. weight BW on `RX 7900 XT`).
- **`fitq2_prefill_wmma_v2.comp`** — `VK_KHR_cooperative_matrix` **FP16** `16×16×16` zero-transpose prefill GEMM (row-major FITQ 2.0 tile loads directly as `ColumnMajor B`), streamed `matB` register blocking, **`31.02 TF/s` / `11.65 TB/s` eff. weight BW (`15.2×` DRAM peak)** on `RX 7900 XT`.
- **`fwht128_q8.comp`** — Fused `sign_in` flip + **in-register Wave32 `FWHT-128`** + `Q8` activation quantization + `x_qsum` (`0` bytes LDS, `0` barriers!).
- **`rmsnorm.comp`** & **`swiglu.comp`** — Universal subgroup-reduced RMSNorm and fused SwiGLU (interleaved or split).

## Verified Prefill Benchmarks (Real `Hy4.1-flash-FITQ2` & `NemoChonk-Nano-FITQ2` Safetensors, Linux Mesa RADV)

| Model / Layer | Shape (`M`) | GPU | `FP16 WMMA v1` | `FP16 WMMA v2` | **`INT8 WMMA` (`^0x80808080u`)** | Eff. Weight BW | `rel_l2` |
|---|---|---|---:|---:|---:|---:|---|
| **`fq4`** `Hy4.1 L0 down_proj` | `[3072,13824]` (`M=512`) | **RX 7900 XT** (`w4m2n8`) | — | — | **`853.65 us` (`50.94 TOP/s`)** | **`12,739.2 GB/s`** (`16.6×`) | `3.833e-8` |
| **`fq6`** `Nemo L0 ffn.w1` | `[12288,3072]` (`M=512`) | **RX 7900 XT** (`w4m2n8`) | — | `1,246.18 us` (`31.02`) | **`789.05 us` (`48.99 TOP/s`)** | **`18,402.8 GB/s`** (`23.9×`) | `3.999e-8` |
| **`fq4`** `Hy4.1 L0 down_proj` | `[3072,13824]` (`M=256`) | **RX 7900 XT** (`w4m1n8`) | `2,149.92 us` (`10.11`) | `768.75 us` (`28.28`) | **`471.90 us` (`46.08 TOP/s`)** | **`11,522.4 GB/s`** (`15.0×`) | `3.886e-8` |
| **`fq5`** `Hy4.1 L0 o_proj` | `[3072,8192]` (`M=256`) | **RX 7900 XT** (`w4m1n12`) | `1,472.81 us` (`8.75`) | `741.69 us` (`17.37`) | **`419.51 us` (`30.71 TOP/s`)** | **`9,601.8 GB/s`** (`12.5×`) | `5.363e-8` |
| **`fq2p5`** `Hy4.1 L1 exp0` | `[3072,1536]` (`M=64`) | **RX 7900 XT** (`w4m1n8`) | — | `48.54 us` (`12.44`) | **`23.95 us` (`25.21 TOP/s`)** | **`3,956.0 GB/s`** | `5.806e-8` |
| **`fq3`** `Hy4.1 L2 exp0` | `[1536,1536]` (`M=64`) | **RX 7900 XT** (`w4m1n8`) | — | `25.43 us` (`11.88`) | **`13.39 us` (`22.56 TOP/s`)** | **`4,244.5 GB/s`** | `5.357e-8` |
| **`fq3p5`** `Hy4.1 L1 exp0` | `[1536,1536]` (`M=64`) | **RX 7900 XT** (`w4m1n8`) | — | `25.82 us` (`11.69`) | **`13.98 us` (`21.60 TOP/s`)** | **`4,739.9 GB/s`** | `4.327e-8` |
| **`fq6`** `Nemo L0 ffn.w1` | `[12288,3072]` (`M=512`) | **RX 7800 XT** (`w4m2n4`) | — | `1,750.64 us` (`11.04`, M=256) | **`1,060.88 us` (`36.44 TOP/s`)** | **`13,687.4 GB/s`** (`23.2×`) | `3.999e-8` |
| **`fq4`** `Hy4.1 L0 down_proj` | `[3072,13824]` (`M=256`) | **RX 7800 XT** (`w4m1n8`) | `3,797.03 us` (`5.73`) | `2,051.36 us` (`10.60`) | **`668.77 us` (`32.51 TOP/s`)** | **`8,130.5 GB/s`** (`13.8×`) | `3.886e-8` |

> **Per-GPU tile finding:** `w4m2n8` (`128×128` output tile/WG, `16` accumulators/wave) wins on 84-CU **`RX 7900 XT`** (**`50.94 TOP/s`**); `w4m2n4` (`128×64`, `8` accumulators/wave) wins on 60-CU **`RX 7800 XT`** (**`36.44 TOP/s`**, **`+33%`** over `w4m2n8`!). `MT×NT=32` spills VGPRs (`~19 TOP/s`). Note: `VK_KHR_cooperative_matrix` pipelines require `required_subgroup_size = 32` via Vulkan 1.3 `subgroup_size_control` so `AMDVLK` / `RADV` never silently picks Wave64!

### Chained Zero-CPU-Roundtrip `NemoChonk L0` FFN Prefill (Real `56.7 MB` `fq6`, 5 dispatches in 1 command buffer)

| GPU | `M` | Tile (`w1` / `w2`) | `fw1` | `w1` | `relu2` | `fw2` | `w2` | **TOTAL** | Sustained TOP/s | `l2` Parity |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| **RX 7900 XT** | `512` | `128×128` / `128×128` | `32.2` | `856.7` | `48.9` | `66.9` | `1,405.8` | `2,410.4 us` | `32.07 TOP/s` | `1223.15` |
| **RX 7900 XT** | `512` | **`128×128` / `64×64`** | `32.2` | `881.0` | `48.9` | `67.0` | **`1,132.1`** | **`2,161.2 us`** | **`35.77 TOP/s`** (`+11.5%`, `236.9K` 1L-eq) | `1223.15` |
| **RX 7900 XT** | `64` | **`32×64` / `32×64`** | `6.9` | `228.2` | `10.8` | `20.2` | `524.0` | **`790.2 us`** | `12.23 TOP/s` (`81.0K` 1L-eq) | `433.14` |
| **RX 7800 XT** | `512` | `128×128` / `128×128` | `37.8` | `1,516.6` | `49.3` | `68.7` | `1,985.9` | `3,658.3 us` | `21.13 TOP/s` | `1223.15` |
| **RX 7800 XT** | `512` | **`128×64` / `64×64`** | `36.3` | `1,411.2` | `48.7` | `67.4` | **`1,876.6`** | **`3,440.1 us`** | **`22.47 TOP/s`** (`+6.3%`, `148.8K` 1L-eq) | `1223.15` |

### All `15/15` FITQ 2.0 Codes + Full 38-Shard `Ling-3.3-flash-FITQ2-2bpw` Verification (`28/28 PASS`)
- Synthetic `[4096,4096]` parity: **30/30 PASS** on `RX 7900 XT` (`fq0p5..fq6`, `DOT4` + `INT8 WMMA M=512`, `rel_l2 = 3.03e-8..4.50e-8`, `36.74–40.42 TOP/s`) and **20/20 PASS** on `RX 7800 XT` (`23.78–25.78 TOP/s`).
- Real `Ling-3.3-flash` `fq6` `L46 o_proj [4096,8192]` (`24.02 MB`): `fq6_dot4_tpb2` jumped `331.7 → 726.6 GB/s` (`34.67 us`, **`+2.19×`**, `94.5%` peak) on `RX 7900 XT` and `417.5 → 568.2 GB/s` (`44.34 us`, **`+1.36×`**, `96.3%` peak) on `RX 7800 XT`.
- Full **14/14 real `Ling-3.3-flash` code audit** (`fitq_manifest.json.sha256` verified `MATCH=True`, `fq0p75..fq6` across all 38 shards, `RX 7900 XT`): **`28/28 PASS`** (`rel_l2 = 3.36e-8..6.00e-8`), peaking at **`51.54 TOP/s` (`fq3p5 [4096,10240]`, `833.32 us`, `11.28 TB/s`)**, **`48.73 TOP/s` (`fq2 [8192,4096]`, `705.08 us`)**, and **`16.00 TB/s` (`fq5p5 [4096,8192]`, `20.8×` DRAM peak)**!
- **Branchless `get_k0/get_k1` + sliding-window `row4` decode (`fq0p5..fq2`, ~70% of `Ling-3.3-flash`, `RX 7900 XT` `[4096,4096]`):**
  - `fq0p5`: `38.25 → 4.76 us` (`27.9 → 224.4 GB/s`, **`8.04×`**) | `fq0p75`: `11.47 → 7.04 us` (`139.0 → 226.4 GB/s`, **`1.63×`**)
  - `fq1`: `8.63 → 7.40 us` (`245.3 → 286.3 GB/s`, **`+16.7%`**) | `fq1p25`: `11.92 → 11.21 us` (`221.6 → 235.7 GB/s`, **`+6.4%`**)
  - `fq1p5`: `11.89 → 11.20 us` (`266.2 → 282.7 GB/s`, **`+6.2%`**) | `fq1p75`: `14.67 → 12.97 us` (`251.5 → 284.5 GB/s`, **`+13.1%`**)
  - `fq2`: `12.21 → 11.04 us` (`345.2 → 381.7 GB/s`, **`+10.6%`**) | `fq3`: `13.17 → 12.72 us` (`496.3 GB/s`) | `fq4`: `14.79 → 14.47 us` (`581.2 GB/s`).

## Verified Cold-VRAM Benchmarks (`>=340 MB` Ring / `128`-Expert BDA Pool)

### Linux Mesa RADV — Real `Hy4.1-flash-FITQ2` & `NemoChonk-Nano-FITQ2` Safetensors (`36/36 PASS`)

| Code / Tensor | Shape | **RX 7900 XT** (`769 GB/s` peak) | vs **ROCm HIP** | **RX 7800 XT** (`~590 GB/s` peak) | `rel_l2` (`F32` / `DOT4`) |
|---|---|---:|---:|---:|---|
| **`fq6`** `Nemo L0 ffn.w1` | `[12288,3072]` (`27.05 MB`) | **`38.81 us` (`730.8 GB/s`, `95.0%`)** | **+4.8%** (`697.2`) | **`50.17 us` (`565.4 GB/s`, `95.8%`)** | `3.85e-7` / `3.63e-3` |
| **`fq4`** `Hy4.1 L0 down_proj` | `[3072,13824]` (`20.27 MB`) | **`35.00 us` (`607.2 GB/s`, `79.0%`)** | `91.2%` (`666.1`) | **`45.25 us` (`469.7 GB/s`)** | `3.15e-7` / `3.21e-3` |
| **`fq5`** `Hy4.1 L0 o_proj` | `[3072,8192]` (`15.01 MB`) | **`30.31 us` (`519.5 GB/s`, `67.6%`)** | `96.2%` (`540.0`) | **`39.21 us` (`401.5 GB/s`)** | `4.30e-7` / `3.15e-3` |
| **`fq3` MoE `k=8`** (BDA) | `[1536,1536]×8` (`6.78 MB`) | **`12.12 us` (`586.4 GB/s`, `76.3%`)** | **+8.6%** (`539.8`) | **`20.60 us` (`345.1 GB/s`)** | `2.34e-7` / `2.55e-3` |
| **`fq3p5` MoE `k=8`** (BDA) | `[1536,1536]×8` (`7.90 MB`) | **`15.20 us` (`545.2 GB/s`, `70.9%`)** | `98.0%` (`556.6`) | **`25.23 us` (`328.4 GB/s`)** | `2.66e-7` / `3.17e-3` |
| **`fq2p5` MoE `k=8`** (BDA) | `[3072,1536]×8` (`11.30 MB`) | **`26.37 us` (`449.5 GB/s`, `58.5%`)** | `85.6%` (`525.4`) | **`48.64 us` (`243.7 GB/s`)** | `2.73e-7` / `3.53e-3` |

> **Head-to-head on `RX 7900 XT` (`gfx1100`):** Universal Rust + Vulkan 1.3 **`DOT4`** **outperforms** ROCm HIP `sudot4` on **`fq6`** (`730.8` vs `697.2 GB/s`, **`+4.8%`**) and **`fq3` MoE `k=8`** (`586.4` vs `539.8 GB/s`, **`+8.6%`**), and hits `565.4 GB/s` (**`95.8%`** peak) on `RX 7800 XT`!

### Windows 11 — AMD Radeon 8060S (`gfx1151`, `241.1 GB/s` LPDDR5X peak, synthetic parity verified vs CPU `double`)

| Kernel / Code | Shape | Mode | Latency | Effective BW | % of Peak | `rel_l2` vs CPU `double` |
|---|---|---|---:|---:|---:|---|
| **`fq6`** (`NemoChonk / lm_head`) | `[12288,3072]` (`27.05 MB`) | `DOT4` `K=4 T=4` | **`120.63 us`** | **`235.1 GB/s`** | **`97.5%`** | `3.699e-3` PASS |
| **`fq6`** (`NemoChonk / lm_head`) | `[12288,3072]` (`27.06 MB`) | `F32` `K=4 T=4` | `120.95 us` | `234.6 GB/s` | `97.3%` | **`6.360e-7` PASS** |
| **`fq4`** (`Hy4.1 dense/shared`) | `[3072,13824]` (`20.27 MB`) | `DOT4` `K=16 T=1` | **`94.15 us`** | **`225.7 GB/s`** | **`93.6%`** | `3.922e-3` PASS |
| **`fq5`** (`Hy4.1 attn`) | `[3072,8192]` (`15.01 MB`) | `DOT4` `K=16 T=1` | **`75.01 us`** | **`209.9 GB/s`** | **`87.1%`** | `3.669e-3` PASS |
| **`fq3p5` MoE `k=8`** (BDA) | `[1536,1536]×8` (`7.90 MB`) | `DOT4` `K=4 T=1` | **`38.64 us`** | **`214.5 GB/s`** | **`89.0%`** | `4.540e-3` PASS |
| **`fq3` MoE `k=8`** (BDA) | `[1536,1536]×8` (`6.78 MB`) | `DOT4` `K=4 T=4` | **`33.59 us`** | **`211.6 GB/s`** | **`87.8%`** | `2.640e-3` PASS |
| **`fq2p5` MoE `k=8`** (BDA) | `[3072,1536]×8` (`11.30 MB`) | `DOT4` `K=4 T=1` | **`70.50 us`** | **`168.1 GB/s`** | **`69.7%`** | `3.896e-3` PASS |

> **Verified optimization progression on `fq2p5` MoE `k=8` (`8060S`):**
> `F32` generic `107.83 us (109.9 GB/s)` → `DOT4` `86.77 us (136.6 GB/s)` → 3-word tile load `72.20 us (164.1 GB/s)` → **branchless SIMD + hoisted shifts + `KG=4` `70.50 us (168.1 GB/s, +53.0%!)**.
> **`UNROLL=2` rejected** on AMDVLK (`fq4`: `225.7 → 180.5 GB/s`, `fq6`: `235.1 → 211.0 GB/s`) due to VGPR occupancy loss.

## Build & Run
```bash
bash build_shaders.sh
cargo build --release --bins
./target/release/vulkan-fitq2-rs 1 shaders/spv/moe_fq3_dot4.spv <shard.safetensors> <streams> <s_row> 1536 1536 8 0 0.149048 4 --dot4 --moe-k8 --pool 128
./target/release/vulkan_fitq2_wmma_i8 1 shaders/spv/i8_w4m2n8_c14.spv --synthetic x y 512 12288 3072 14 1 0.0355 128 128
```
