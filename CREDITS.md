# Credits & Provenance

The [NemoChonk dual HIP patch](engines/nemochonk-95b/pyroclast-dual/) modifies [AlienTekOrigin/Pyroclast](https://github.com/AlienTekOrigin/Pyroclast) at eea9a48. The [upstream noncommercial license](engines/nemochonk-95b/pyroclast-dual/LICENSE) applies to that patch, outside the repository's MIT grant.

This repository strictly separates **upstream/borrowed work** from **original patches and custom engines** authored in this lab.

## Upstream Projects & Assets

The Qwen4 v1.4.0 adapter builds against [Project Maya](https://github.com/peasantsmith/project-maya) (`a47693db`, model, taps, verification and server) and [WarpGrid](https://github.com/cglab-public/warpgrid) (`5a0ad0b`, ROCm DFlash2 engine, attention, selector and graph support). The custom bridge, packed projection and shortlist kernels are in this repository. Supply upstream sources and models separately under their own licenses.

The Vulkan work targets Kazuho Oku’s [Citri](https://github.com/kazuho/citri-qwen4-rx7900xtx) (`c0b2cf2`, MIT) with the [Enigma LABZ](https://github.com/jarojarojaro-jaro/enigma-labz) SC117 setup. The patch adapts Citri's shader selection. The IQ4_XS pair-table shader and replay harness are additions here.

| Component | Upstream Project | License | How Used Here |
|---|---|---|---|
| Base DeepSeek-V4.1-Flash & Hy4.1-Flash HIP engines | [project-maya](https://github.com/peasantsmith/project-maya) (`maya-ds4 1.2.43`, `maya-hy4 v1.2.45`) | See upstream repo | Host runtime, KV/Engram/RAM store, `DSpark-XS2` / `DFly2` drafters & vision loaders (upstream binaries; only tuning recipes & custom patches documented/included) |
| Rank-4 SVD expert stand-in table format & asset | [LocalMaxxer](https://github.com/LocalMaxxer/LocalMaxxer) (`v0.3.0`, `standin.rs`, `standins.bin`) | MIT | Format matched bit-for-bit in `ds4_standin.hpp`; pre-trained `standins.bin` asset downloaded separately from upstream |
| Zero-DRAM token-primitive branch predictor (`libnanobranch`) | [NanoBranch](https://github.com/wintercharm/nanobranch) (`wintercharm`) | Apache-2.0 | Linked externally via `ds4_nanobranch.patch` (BP-DAG pack downloaded/built separately); Apache-2.0 attribution preserved in `engines/deepseek-v41-flash/patches/NANOBRANCH_NOTICE` |
| FITQ 2.0 format spec & reference kernels | [WarpGrid](https://github.com/cglab-public/warpgrid) (`v0.12.3`) & `cglab-org/Hy4.1-flash-FITQ2-3.05bpw` | See upstream repo | Reference format layout (`fitq2_format.hpp`, `fitq2_layout.hpp`) and test checkpoint schema |
| Golden FITQ 2.0 tile vectors & reference core | [TensorFold](https://github.com/ashhart/TensorFold) (`v1.5.0`, `zig/src/core/fitq2_test.zig`) | Apache-2.0 | Pinned golden vectors validating our standalone `fitq2_format.zig` module |
| Model weights & drafters | DeepSeek-V4.1-Flash (`peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF`), Tencent `Hy4.1-flash` (`cglab-org/Hy4.1-flash-FITQ2-3.05bpw`) | Respective model licenses | Downloaded separately; **no model weights are stored in this repo** |

## Original Work in This Repository

| Folder | Authored Here | Lines / Scope |
|---|---|---|
| `engines/deepseek-v41-flash/src/ds4_standin.hpp` | C++ AVX2/scalar `standins.bin` evaluator wired into `maya-ds4` cold-expert path | ~155 lines |
| `engines/deepseek-v41-flash/src/ds4_iq1s_rdna3.inc` | Zero-LDS RDNA 3 `IQ1_S` HIP kernel (`address_space(1)`, `RPT=2/UNR=2/BT=128`, `sudot4`) | ~170 lines |
| `engines/deepseek-v41-flash/src/pool_v5.inc` | `STREAM_G` (`int32 isum` + hoisted `bias`/`ds`) Wave32 kernels for all 5 routed IQ expert quants + direct-`__restrict__` `uint4` `Q5_K` dense GEMVs | ~1,388 lines |
| `engines/deepseek-v41-flash/patches/ds4_nanobranch.patch` | Opt-in `DS4_NB=1|2` integration patch connecting `maya-ds4` verify loop to Apache-2.0 `wintercharm/nanobranch` (`NANOBRANCH_NOTICE` included) | ~175 lines |
| `engines/deepseek-v41-flash/benchmarks/bench_q5k_v2.hip` | Standalone RDNA 3 `Q5_K` `LPR=8` sub-warp benchmark (`+45.2%` on `gfx1100`, `+28.5%` on `gfx1101`) | Standalone bench |
| `engines/deepseek-v41-flash/benchmarks/bench_shared_gate.hip` | Standalone RDNA 3 `Q5_K W4` + `gate_bf16` (`1.93×`) benchmark | Standalone bench |
| `engines/hy41-flash/fitq2_format.zig` | Standalone Zig `0.17.0` FITQ 2.0 layout parser, F16/F32 scale decoder, FWHT-128 & INT4 Engram tests | 4/4 `zig test` passing |
| `engines/hy41-flash/fitq2_dequant_rdna3.hip` | Self-contained RDNA 3 (`gfx1100`/`gfx1101`) FITQ 2.0 dequant/GEMV/Engram `.hsaco` kernels | Compiles cleanly w/ `hipcc --genco` |
| `engines/hy41-flash/src/cpu_fitq2_moe_avx512.hpp` | Original zero-stack Zen 5 AVX-512 VNNI + `VPSHRDV` CPU `FITQ 2.0` MoE executor (`fq2p5`/`fq3`/`fq3p5`, `T>=2` unique-expert batching, drop-in for `WarpGrid` 3-tier `Hy4.1-flash`) | **`4.13×`** vs GTT trellis (`3.180 → 0.770 ms / 16 exp`) |
| `engines/hy41-flash/src/` | New custom C++20/HIP **multi-GPU + RAM tiered** `Hy4.1-flash-FITQ2` loader, memory planner, dual-VRAM smoke test & HSACO verifier | Day-1 working engine scaffold |
| `engines/vulkan-fitq2-rs/` | **Original MIT Rust (`ash 0.38`) + Vulkan 1.3 SPIR-V `FITQ 2.0` engine**: all 6 codes, exact signed `dotPacked4x8EXT`, BDA `grid.z=k` grouped `k=8` MoE, zero-LDS Wave32 `fwht128_q8`, `rmsnorm`, `swiglu` | Beats HIP on `RX 7900 XT` `fq6` (`730.8 GB/s`) & `fq3` MoE (`586.4 GB/s`) |

*Reference-only external comparison:* [`abliter8-ai/faf`](https://github.com/abliter8-ai/faf) (`feat/fitq2-wmma`, AGPL-3.0) was built separately solely as an external ROCm reference benchmark target on `gfx1100` — **no code from `faf` is included or copied in this MIT repository.**
*All measurements were produced strictly on local hardware. Rejected experiments (e.g., GPU-side `standins.bin`, `UNROLL=2` on AMDVLK, `ds4_iq1s_rdna3_v4` verify candidate, thinking-loop runs) are documented honestly alongside wins.*
