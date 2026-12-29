# RDNA-Engine-Lab

Per-model local LLM inference kernels, prototypes, and benchmark harnesses for **AMD RDNA 3 / 3.5** GPUs (`gfx1100`, `gfx1101`, `gfx1151`), organized cleanly by model family inside one repository.

> **Transparency & Attribution:** This repo clearly separates upstream engines/assets from our custom patches and prototypes. See [CREDITS.md](CREDITS.md) for full provenance.

## Engines Inside This Repo

| Folder | Model | Status | Highlights |
|---|---|---|---|
| [`engines/vulkan-fitq2-rs/`](engines/vulkan-fitq2-rs/) | **Universal Cross-Vendor `FITQ 2.0` (Rust + Vulkan 1.3)** | **Verified `15/15` Codes + Chained FFN (`PASS`)** | **ZERO ROCm / ZERO CUDA!** All `15/15` `FITQ 2.0` codes (`fq0p5..fq6`, incl. `Ling-3.3-flash`); `fq6_dot4_tpb2` **`726.6 GB/s` (`94.5%`)** XT / **`568.2 GB/s` (`96.3%`)** 7800 XT; **INT8 WMMA `50.94 TOP/s` / `18.40 TB/s` (`23.9×`)**; chained `NemoChonk L0` FFN **`35.77 TOP/s` (`2,161.2 us`)** XT / **`22.47 TOP/s` (`3,440.1 us`)** 7800 XT! |
| [`engines/deepseek-v41-flash/`](engines/deepseek-v41-flash/) | DeepSeek-V4.1-Flash (`IQ1_M`, 262K ctx) | **Working & Verified** | **`33.03 tok/s`** undrafted single-row; **`74.30–85.14 tok/s`** code / **`37.15 tok/s`** prose with `DSpark-XS2` MTP + `standins.bin` + custom RDNA 3 kernels (`DS4_PROF=0`) |
| [`engines/hy41-flash/`](engines/hy41-flash/) | `Hy4.1-flash` (`83.58 GiB`) & `NemoChonk-Nano` (`39.22 GiB`) FITQ 2.0 | **Verified Real-Tensor Kernels + TensorFold Header PASS** | **`rel_l2 = 1.09e-6` (`Hy4.1 fq4`) / `5.04e-7` (`NemoChonk fq6`)** GPU parity; **`617–697 GB/s` (`gfx1100`, `19.2x`)** / **`434–559 GB/s` (`gfx1101`, `20.3x`)** cold-VRAM `row_owner` + `sudot4`; **`TensorFold` `readHeaderCompat` PASS on all `43,882` real `Hy4.1` records (`53` shards)** |
| [`engines/qwen4-35b-a3b/`](engines/qwen4-35b-a3b/) | Qwen4-35B-A3B (`EXL3` / `IQ3_S`) | Index + Notes | Links to published [FeliksMaks/Qwen4-Vulkan-AMD](https://github.com/FeliksMaks/Qwen4-Vulkan-AMD) |
| [`engines/nemochonk-95b/`](engines/nemochonk-95b/) | NemoChonk-Nano-95B (`IQ3_S`) | Index + Notes | Summary of WP5 multi-row RDNA 3/3.5 kernels & async `memset` fixes |

## Privacy & Safety
No model weights, no private logs, no hostnames/IPs, no personal paths, and no machine-specific private calibration dumps are committed here.

## License
Original code in this repository is MIT-licensed ([LICENSE](LICENSE)). Upstream dependencies and model weights retain their respective licenses ([CREDITS.md](CREDITS.md)).
