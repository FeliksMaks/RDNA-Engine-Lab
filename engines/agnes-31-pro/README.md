# Agnes-3.1-Pro-46G — Custom RDNA 3 Wave32 HIP Kernels

Custom **AMD RDNA 3 Wave32 HIP** kernels, load-time `Q6_K -> Q4_0` dense requantization, Citri-inspired fusions/spin-sync, per-layer GGUF HIP Graphs with CPU/GPU expert overlap, and `NanoBranch` 0-VRAM speculative drafting integration on top of `maya-qwen4moe`.

Tested on a dual-Radeon workstation (`RX 7900 XT 20 GB` `gfx1100` + `RX 7800 XT 16 GB` `gfx1101`, `64 GB` DDR5 RAM, `6C/12T` Zen 5 CPU w/ AVX-512, PCIe Gen 4 x8, Linux ROCm).

## Architecture & Offload
- **Model:** `Agnes-3.1-Pro-46G` (`56` layers, `n_embd = 2560`, `hc = 4`, `512` routed experts, `248,320` vocab, native `1M` context, BF16 `mmproj` vision tower at `0 MiB` permanent VRAM)
- **2-GPU split (`42,14`):** `L0-41` on `RX 7900 XT` (`~18.4 GiB`), `L42-55 + Q6_K LM head` on `RX 7800 XT` (`~12.0 GiB`)
- **DDR5 RAM offloading (`MAYA_Q4_GPU_RAM_EXPERTS=cpu`):** `~9,735` cold experts (`~13.2 GiB`) stay in system RAM and run on the CPU AVX-512 lane (`MAYA_Q4_RAM_THREADS=9`), overlapping GPU `moe_up` + `sh_down` inside per-layer HIP Graphs (`MAYA_Q4_GGUF_LAYER_GRAPHS=1`).

## Key Kernels & Patches

### `src/`
- `q4k_agnes_rdna3.h` — RDNA 3 Wave32 HIP kernel suite:
  - `q6k_h16_entry` / `q6k_w32_u2_entry` (`Q6_K` LM head: `571–574 GB/s`, `~97%` RX 7800 XT peak)
  - `q4_0_h16_entry` / `q4_0_w32_entry` (`dot4_iu8 - 8 * xsum` dense projections, `2.34x` faster than orig `Q6_K`)
  - `agnes_shexp_gu_swiglu_q4_0_entry<256>` (fused `Q4_0` shared-expert `gate + up + SwiGLU` w/ LDS int8 quant; eliminates `56` `elem` launches/tok)
  - `q2_0_moe_down_w30_entry` (`3` rows/wave32, `93.75%` lane utilization, `v_perm_b32` 4x4 transpose) + `q2_0_moe_down_h16_entry`
  - `iq4_nl_moe_down_h16_entry`
  - `iq2_s_moe_gu_lds_entry` & `iq1_s_moe_gu_lds_entry` (`8 KB` grid cached in LDS, `STREAM_G` `int32`; optional multi-expert loop `MAYA_AGNES_IQ_LOOP=0/1`)
- `q4_nanobranch.h` — Optional 0-VRAM `NanoBranch` drafter integration (exact `248,320` vocab match, Apache-2.0 upstream credit to `wintercharm/nanobranch`).

### `patches/`
- `agnes_requant_q6_to_q4_0.patch` — Parallel load-time `Q6_K -> Q4_0` dense requantization (`MAYA_AGNES_REQUANT_Q6=1`, `MAYA_AGNES_KEEP_HEAD_Q6=1`), saving `968.4 MiB` VRAM (`+701` hot experts in VRAM at `500K`).
- `citri_hc_combine_norm_3072.patch` — Extends fused `q4k_hc_combine_norm` from `n_embd <= 2048` to `<= 3072` (`ok2` chunk, `0` extra LDS). Eliminates `~107` launches/tok (`156.8 -> 92.6 ms`, `-41%`).
- `citri_spin_sync.patch` — Bounded `hipStreamQuery` busy-poll sync (`MAYA_Q4_SPIN_SYNC_MS=30`) and optional `hipDeviceScheduleSpin` (`MAYA_Q4_SCHED_SPIN=1`) to eliminate `0.3–0.4 ms` OS wakeup stalls.
- `agnes_hc_up_mix_q8_0.patch` — `agnes_hc_up_mix_q8_0_320_v2_entry` (`3` rows/wave32 + LDS int8 quant + `sudot4`, `145.2 -> 115.6 ms`, `-20.4%`).
- `gguf_hip_layer_graphs.patch` + `ram_threads_and_layer_graphs.patch` — Unlocks `try_run_lane_graphs` on HIP + GGUF (`MAYA_Q4_GGUF_LAYER_GRAPHS=1`) and adds `MAYA_Q4_RAM_THREADS`.
- `agnes_attn_split.patch` — Enables 8-warp decode split `q4k_packed_entry<256>` on RDNA 3 (`2.7–2.8x` faster attention).
- `agnes_router_512.patch`, `agnes_moefast_lds.patch`, `agnes_gemvf_q6k_q4_0.patch`, `agnes_gemvp_q6k_q4_0.patch`, `agnes_backend_wiring.patch` — Wiring & env toggles (`MAYA_AGNES_WAVE32`, `MAYA_AGNES_HC_NORM`, `MAYA_AGNES_HC_V2`, `MAYA_AGNES_SHEXP_FUSE`, `MAYA_AGNES_Q2_3ROW`, `MAYA_AGNES_IQ1S_LDS`, `MAYA_AGNES_IQ_LOOP`, `MAYA_AGNES_ROUTER_V2=0`).

## Recommended Flags (Verified Winning Stack)
```bash
export HIP_VISIBLE_DEVICES=0,1
export MAYA_Q4_GPU_RAM_EXPERTS=cpu
export MAYA_Q4_GPU_EXPERT_SWAP=off
export MAYA_Q4_RAM_THREADS=9
export MAYA_AGNES_REQUANT_Q6=1
export MAYA_AGNES_KEEP_HEAD_Q6=1
export MAYA_AGNES_HC_NORM=1
export MAYA_AGNES_HC_V2=1
export MAYA_AGNES_SHEXP_FUSE=1
export MAYA_AGNES_Q2_3ROW=1
export MAYA_AGNES_IQ1S_LDS=1
export MAYA_AGNES_IQ_LOOP=0
export MAYA_AGNES_ROUTER_V2=0
export MAYA_Q4_SCHED_SPIN=1
export MAYA_Q4_SPIN_SYNC_MS=30
export MAYA_Q4_GGUF_LAYER_GRAPHS=1
# Layer split: --layer-split 42,14 --kv q4_0 --ctx 524288 --reserve-gb 0.25
```

## Verified Benchmarks (`Agnes-3.1-Pro-46G`, `q4_0` KV)

| Benchmark | Baseline (`RAM=gpu`) | Tuned (`42,14` + `RAM=cpu`) | Speedup |
|---|---:|---:|---:|
| **`500K` Code (`LRUCache`, warm, `157` tok)** | `21.19 tok/s` *(cold `14.37`)* | **`49.36 tok/s`** (`3.16s`, `GLG=1`) | **`3.43x` vs init cold** |
| **`500K` Code (`LRUCache`, cold, `157` tok)** | `14.37 tok/s` | **`43.61 tok/s`** | **`3.03x`** |
| **`500K` `NanoBranch` (`CONF=0.60`, `SPEC=4`)** | — | **`49.31 tok/s` warm / `43.21` cold** (`27/45` = `60%` accept) | Breaks even w/ plain |
| **`1M` native (`1,000,000`, `127` tok, cold)** | `16.41 tok/s` | **`40.59 tok/s`** (`3.10s` decode) | **`2.47x`** |
| **`PAR4` (`500K x 4 = 2M` KV, aggregate)** | `12.07 tok/s` | **`44.06 tok/s`** (`640 tok` in `14.52s`) | **`3.65x`** |
| **`500K` Vision (`GENI`, `0 MiB` VRAM)** | `10.43 tok/s` | **`33.30–36.13 tok/s`** (`36.13` at `38,18`, exact reply) | **`3.19–3.46x`** |
| **`32K` `128`-tok `--ids` (out-of-sample `mix.eprof`)** | `16.85 tok/s` *(500K)* | **`42.82 tok/s`** (`2.99s`, `38,18`, `GLG=1`, `t=8`) | **`2.54x`** |

Note: `MAYA_AGNES_ROUTER_V2=2` (`w256`) hung inside `--serve` and is left disabled by default (`0`).

## Attribution & Credits
- Base engine: **Project Maya** (`mw00/project-maya`)
- Fused `hc_combine_norm` & spin-poll sync concepts adapted from **Citri** (`Strata` toolchain)
- Optional 0-VRAM drafter: **NanoBranch** (`wintercharm/nanobranch`, Apache-2.0)
