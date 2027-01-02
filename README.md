# RDNA-Engine-Lab

Per-model local LLM inference kernels, prototypes, and benchmark harnesses for **AMD RDNA 3 / 3.5** GPUs (`gfx1100`, `gfx1101`, `gfx1151`), organized cleanly by model family inside one repository.

> **Transparency & Attribution:** This repo clearly separates upstream engines/assets from our custom patches and prototypes. See [CREDITS.md](CREDITS.md) for full provenance.

## Engines Inside This Repo

**v1.4.0** adds an experimental [dual-GPU HIP DFlash2 adapter and packed Q8 kernels](engines/qwen4-35b-a3b/hip-dflash2/) for Qwen4 and a [Citri Vulkan IQ4_XS projection kernel](engines/qwen4-35b-a3b/citri-iq4/). Both are opt-in. The earlier MTP and Vulkan numbers below use their original configurations.

| Folder | Model | Status | Highlights |
|---|---|---|---|
| [`engines/vulkan-fitq2-rs/`](engines/vulkan-fitq2-rs/) | **Universal Cross-Vendor `FITQ 2.0` (Rust + Vulkan 1.3)** | **Verified `15/15` Codes + Chained FFN (`PASS`)** | **ZERO ROCm / ZERO CUDA!** All `15/15` `FITQ 2.0` codes (`fq0p5..fq6`, incl. `Ling-3.3-flash`); `fq6_dot4_tpb2` **`726.6 GB/s` (`94.5%`)** XT / **`568.2 GB/s` (`96.3%`)** 7800 XT; **INT8 WMMA `50.94 TOP/s` / `18.40 TB/s` (`23.9×`)**; chained `NemoChonk L0` FFN **`35.77 TOP/s` (`2,161.2 us`)** XT / **`22.47 TOP/s` (`3,440.1 us`)** 7800 XT! |
| [`engines/deepseek-v41-flash/`](engines/deepseek-v41-flash/) | DeepSeek-V4.1-Flash (`IQ1_M`, 262K ctx) | **Working & Verified (`v1.4.0` — `106.97 tok/s`!)** | **`pool_v5` (`STREAM_G` + direct-`__restrict__` `Q5_K`) + `DS4_ROUTE_FUSE=2` + `NanoBranch` (`DS4_NB=2`)**: quiet-NVMe `e6` `262K` **`81.93 → 106.97 tok/s` (`1.31×`) `base` / `90.00 → 101.73 tok/s` (`1.13×`) `types`**, pure-VRAM `1.21×–1.63×` across all 5 IQ expert quants (`rel_l2 = 0..1.7e-7`) |
| [`engines/hy41-flash/`](engines/hy41-flash/) | `Hy4.1-flash` (`83.57 GiB` FITQ 2.0 & `Maya-XS` GGUF) + `NemoChonk-Nano` (`39.22 GiB`) | **Full-Model 3-Tier Verified + Real-Tensor Kernels** | **3-tier `WarpGrid` (`GPU0 11 + GPU1 13 + CPU 6C AVX-512 VNNI 17` + `mmap` Engram): `22.52` plain / `33.48` code / `683.9` `real_pp4952`**; `cpu_fitq2_moe_avx512.hpp` **`4.13×`** vs GTT trellis; `maya-hy4 v1.2.45` tuned **`80.23` code / `54.46` prose / `715.3` `real_pp4096`** |
| [`engines/qwen4-35b-a3b/`](engines/qwen4-35b-a3b/) | Qwen4-35B-A3B (`SC117` / `UD3.5` / `EXL3`) | **Verified (`v1.3.0` patches)** | **`Citri` Vulkan `build/workspace/`** (`G_Q4/Q5/Q6` load coalescing + `lds_grid`): **`edit 700.6`, `java 383.9 (+9.5%)`, `verify_down -13.1%`, `width 8 9.605 → 9.389 ms`**, `UD-IQ3_XXS edit 641.0 / rust 414.9`; **Dual-GPU `maya-qwen4moe` `gfx1101` unlock on `UD-Q4_K_XL` (`23.37 GiB`, `100%` VRAM)**: **`114.1` plain / `154.1` code / `145.7` prose / `185.3` post-4K / `3,323.9` `PP4K`** (`2.18–2.33×` `llama-server`!) |
| [`engines/nemochonk-95b/`](engines/nemochonk-95b/) | NemoChonk-Nano-95B (`IQ3_S` & `FITQ2-3.15bpw`) | **Verified (`v1.3.0` patches, `1M` ctx + Vision!)** | **`MoE v2` 4-kernel fused (`2.90×` standalone `gfx1100`, `74.3%` peak `W2`) + exact-FP32 multi-token `fq6 v3` (`+6%..+20%` `k=1..3`)**: `69.48` code / `67.60` prose (`32K k=1`); **full `1,048,576` (1M) token context + `0 MiB` permanent VRAM Pixtral Vision PASS (`56.00 tok/s` prose, exact vision recognition in `2.95 s`!)** |

## Privacy & Safety
No model weights, no private logs, no hostnames/IPs, no personal paths, and no machine-specific private calibration dumps are committed here.

## License
Original code in this repository is MIT-licensed ([LICENSE](LICENSE)). Upstream dependencies and model weights retain their respective licenses ([CREDITS.md](CREDITS.md)).
