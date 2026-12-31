# DeepSeek-V4.1-Flash (Dual AMD RDNA 3)

Custom RDNA 3 patches and benchmarks layered on top of upstream [`project-maya`](https://github.com/peasantsmith/project-maya) (`maya-ds4 1.2.43`) with MIT [`LocalMaxxer`](https://github.com/LocalMaxxer/LocalMaxxer) `standins.bin` rank-4 SVD stand-in format.

## Verified Decode Results (`262,144` Allocated Context, Dual RDNA 3 `gfx1100` + `gfx1101`, `128` tok)

| Configuration | Workload | Throughput | Draft Accept | Disk Wait | `UNIQ4` |
|---|---|---:|---|---:|---:|
| Baseline (`strata-dsv41`, default auto) | General | `3.07 tok/s` | `1.00 t/r` | — | — |
| `maya-ds4` untouched `e6` | General | `14.64 tok/s` | `1.00 t/r` | `24.59 ms` | — |
| `+ standins.bin` (`e6`, all 6 exp) | Architecture | `23.54 tok/s` | `1.00 t/r` | `0.99 ms` | `0.99` |
| `+ IQ1_S/Q5_K/W4/GATE + r018` (`DS4_PROF=1`) | Code | `33.23 tok/s` | `1.00 t/r` | `0.04 ms` | `0.99` |
| **`+ DSpark-XS2` (`off`, `DS4_PROF=0`)** | **Code (single-row)** | **`33.03 tok/s`** | `1.00 t/r` | `0.05 ms` | `0.96` |
| **`+ DSpark-XS2` (`conf=0.50`, `suffix=0`, `DS4_PROF=1`)** | **Prose** | **`33.64 tok/s`** | `35/46 (76%, 1.60 t/r)` | `0.33 ms` | `1.00` |
| **`+ DSpark-XS2` (`conf=0.25`, `suffix=8`, `DS4_PROF=1`, `--vision on`)** | **Code (+ Vision)** | **`64.69 tok/s`** | `100/107 (93.5%, 4.74 t/r)` | — | — |
| **`+ DSpark-XS2` (`conf=0.50`, `suffix=8`, `DS4_PROF=0`)** | **Code** | **`69.44 tok/s`** | `99/106 (93.4%, 4.57 t/r)` | `0.03 ms` | `0.98` |
| **`+ DSpark-XS2` (`conf=0.25`, `suffix=8`, `DS4_PROF=0`)** | **Code (128 tok)** | **`74.30 tok/s`** | `99/105 (94.3%, 4.57 t/r)` | `0.02 ms` | `0.98` |
| **`+ DSpark-XS2` (`conf=0.35`, `suffix=8`, `r018`, `DS4_PROF=0`)** | **Prose (128 tok)** | **`37.15 tok/s`** | — | `0.32 ms` | `1.00` |
| **`+ DSpark-XS2` (`e6`, `r018`, `conf=0.25`, `suffix=10`, `DS4_PROF=0`)** | **LRUCache (384 tok)** | **`70.35 tok/s`** | `284/323 (3.88 t/r)` | `0.03 ms` | `0.91` |
| **`+ DSpark-XS2` (`e5`, `r035`, `conf=0.15`, `suffix=12`, `DS4_PROF=0`)** | **Code Peak (128 tok)** | **`85.14 tok/s`** | `97/114 (85.1%, 4.27 t/r)` | `0.00 ms` | `0.96` |

> **Verified `DS4_PROF=1` `DSpark` Verify Window Breakdown (`5.08` rows/window, `73.04 tok/s`):**
> `GPU0 21.91 ms` / `GPU1 21.43 ms` (balanced), **`waiting for CPU lane = 0.00 ms`**, `down + post = 27.52 ms (49.5%)`, `attention = 18.92 ms (34.0%)`, `routing + shared = 8.97 ms (16.1%)`.
>
> **Quality sweet spot note:** On 384-token Python `LRUCache`, **`--experts 6` + `r018`** delivered **`70.35 tok/s`** (`+9.4%` faster than `e5 r018` `64.29 tok/s`) with clean spelling/docstrings, while `r025`+ introduced occasional phrasing drift (`"least-reused"`) and `e6 r025` terminated early on EOS.

> **Honest note on quality & rejected ideas:**
> - **All reported wins above passed `UNIQ4 >= 0.96` with valid, non-looping Python/prose.** Earlier greedy `<thinking>` loops (`50.17 tok/s`) were rejected.
> - **GPU-side `standins.bin` (`DS4_STANDIN_GPU=1`) was REJECTED:** Zen 5 AVX2 executes `35–53` stand-ins in **`0.102–0.150 ms/tok`** with zero VRAM cost, whereas putting `standins.bin` in VRAM (`~709 MB`) evicted real `7.5 MB` experts and dropped throughput (`29.31 → 27.92 tok/s` code, `28.43 → 25.09 tok/s` prose).
> - **`ds4_iq1s_rdna3_v4` (pre-multiplied `ds` + `NE=1..6` + `UNR=3`) was REJECTED:** Alternating A/B (`254` tok `LRUCache`, `e6 r018`, `DS4_PROF=0`) showed `v3` = **`69.55` / `68.18` tok/s** (`254/254` match, `3.88 t/r`) vs `v4` = `67.21` / `60.95` tok/s (diverged at token 53 due to `d*0.125*s` rounding change, `3.61 t/r`).
> - **Real Blender 5.2 codegen benchmark (`r000` vs `r018`):** `r018` (`75.66 tok/s`) truncated at line 175 with `bpys`/API typos; exact-RAM `r000` (`59.76 tok/s`, `4.70 t/r`, `6.6%` stand-ins) produced complete geometry & Blender 5.2 APIs (`create_cube`, `create_cone`, 13 radial voussoirs, 8 oak spokes, fluted column, trophy urn) but still hit `IndentationError` (line 13), `bppy` typos from line 122 onward, and truncated at line 250 (`cam.rotation_e`).
> - **Note on `DS4_PROF=0`:** Diagnostic profiling adds ~18% overhead when `DSpark-XS2` runs multi-row verify windows (`58.64 → 69.44 tok/s`).

## Files in This Folder
- [IQ1_S grouped expert experiment](benchmarks/iq1s-pool/README.md) includes HIP source, build and parity harness, dual-GPU timings and the preliminary 82.74 → 87.31 tok/s combined decode result.
- `src/ds4_standin.hpp` — AVX2/scalar evaluator for MIT LocalMaxxer `standins.bin` (`46,144 B/expert`).
- `src/ds4_iq1s_rdna3.inc` — Zero-LDS L1 + `address_space(1)` + `RPT=2/UNR=2/BT=128` + `sudot4` `IQ1_S` kernel (`2.06×` standalone GU on `gfx1100`, `1.49×` on `gfx1101`, `diff=0.00`).
- `benchmarks/bench_q5k_v2.hip` — Standalone `Q5_K` `LPR=8` sub-warp benchmark (`wq_b`: `+45.2%` on `gfx1100`, `+28.5%` on `gfx1101`, `rel=3.24e-07`).
- `benchmarks/bench_shared_gate.hip` — Standalone `Q5_K W4` (`+9.3%`) + `gate_bf16` (`1.93×`) benchmark.

## `v1.3.0` Patches (`patches/`)
- **`ds4_q5k_rpt2.patch`** — `mv_q5k_rpt2_lpr32_rdna3_kernel<1..8>` (`2` rows/Wave32, zero LDS, `sudot4`, reusing `Q8_1` activations on `wo_a`, `wo_b`, `sh_w1/s3`). Same-binary A/B (`r025`): `74.94 →` **`82.21 tok/s` (`+9.7%`, `255/255` exact)**; prose `+8.4%`.
- **`ds4_hip_mtp_graph_pos_fix.patch`** — Unlocks `DS4_MTP_GRAPH=1` on AMD HIP **plus** all 4 `mtp_pos_ptr` overrides (fixing frozen RoPE at round 1). Same-binary A/B (`r025`): `dr` **`7.49 → 6.86 ms/round` (`-8.4%`)**, `200/215 (93.0%, 4.65 t/r)`, exact `255/255` parity; peaks **`89.63 tok/s` code (`MTPG_A 88.39`)**, **`38.26 tok/s` prose**. *(Note: `DS4_Q5K_RPT4=1` VGPR-spilled and stays OFF by default.)*

## Attribution
~98% of the runtime executable is upstream `project-maya` (`maya-ds4 1.2.43`); `standins.bin` is a pre-trained MIT `LocalMaxxer` asset; `dspark-xs2.bin` and `vision.bin` are from `peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF`. See root [CREDITS.md](../../CREDITS.md).
