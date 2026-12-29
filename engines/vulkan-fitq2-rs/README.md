# `vulkan-fitq2-rs` — Universal Cross-Vendor Rust + Vulkan 1.3 `FITQ 2.0` Engine

Zero ROCm. Zero CUDA. One MIT Rust (`ash 0.38`) + Vulkan 1.3 SPIR-V codebase that runs identically across **AMD RDNA 3/3.5 (Linux Mesa RADV & Windows AMDVLK), NVIDIA, and Intel** GPUs.

## Implemented Shaders (`shaders/`)
- **`fitq2_row_v2.comp`** — Full **6/6** `Hy4.1-flash` & `NemoChonk` packed codes (`fq2p5=7`, `fq3=8`, `fq3p5=9`, `fq4=10`, `fq5=12`, `fq6=14`), branchless SIMD `row_owner` decode, **exact signed `dotPacked4x8EXT`** (`GL_EXT_integer_dot_product`; XOR-`0x80808080` shift with adjusted `CENTRE_DOT4` for `fq5`/`fq6`!).
- **`fitq2_moe_grouped.comp`** — Single-dispatch **`grid.z = k`** grouped `k=8` MoE kernel via **Vulkan 1.3 Buffer Device Addresses (`GL_EXT_buffer_reference`)** with zero descriptor rebinding between experts, hoisted loop-invariant shift math, and optional zero-LDS `subgroupShuffleXor` reduction.
- **`fwht128_q8.comp`** — Fused `sign_in` flip + **in-register Wave32 `FWHT-128`** + `Q8` activation quantization + `x_qsum` (`0` bytes LDS, `0` barriers!).
- **`rmsnorm.comp`** & **`swiglu.comp`** — Universal subgroup-reduced RMSNorm and fused SwiGLU (interleaved or split).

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
cargo build --release
./target/release/vulkan-fitq2-rs 1 shaders/spv/moe_fq3_dot4.spv <shard.safetensors> <streams> <s_row> 1536 1536 8 0 0.149048 4 --dot4 --moe-k8 --pool 128
```
