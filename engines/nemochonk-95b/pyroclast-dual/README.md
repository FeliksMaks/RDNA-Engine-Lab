# NemoChonk 95B GGUF on two RDNA 3 GPUs

This directory contains a downstream HIP patch for [Pyroclast eea9a48](https://github.com/AlienTekOrigin/Pyroclast/tree/eea9a48d4087db4536274f75b369699c67999bc1). The patch is distributed under the [upstream noncommercial license](LICENSE). Keep that license and its copyright notice with all copies. No model files or binaries are included.

## Five-token draft option

Apply [draft-depth.patch](draft-depth.patch) after dual.patch and before the release build. Add `--guess 5` to the launch command below. The unmodified command keeps three guesses. The extra patch raises the NemoChonk limit within the existing verification buffers. The main model verifies the guesses. The lookup predictor, other model families and HIP kernels are unchanged. The patches share the same [noncommercial license](LICENSE).

Three paired runs in AB, BA, AB order compared the original dual build at three guesses with five on the same weights. Each pair used fresh processes and identical prompts. [Per-request measurements](draft-results.csv) use indices 2–8 for code (8 is the edit), 9–11 for English and 12 for LRU. The first two warmups are omitted. Each reported rate is a median of three per-run means.

| Workload | Three guesses | Five guesses | Change | Same replies |
|---|---:|---:|---:|---:|
| Code | 228.43 | 231.17 | +1.20% | 21/21 |
| English | 144.00 | 144.53 | +0.37% | 7/9 |
| LRU | 196.30 | 201.30 | +2.55% | 3/3 |
| Edit | 364.30 | 363.20 | −0.30% | 3/3 |

Across 31 matched responses the median of the per-round means increased 0.99%. Compare message contents, finish reason and completion length. Two prose outputs differed and token IDs were unavailable. Four additional fixed-answer checks matched at 38, 522, 4,108 and 32,158 prompt tokens. Vision and high-effort arithmetic passed. Six guesses gained 0.61% on code in a separate screen but lost 0.62% on prose and 0.64% on LRU. Five is the tested mixed-workload choice. These comparisons use a fresh dual-card control, separate from the single-card comparison below.

## What changes

GPU 0 owns the model, draft, vision encoder and hot expert cache. GPU 1 holds the experts for nine of the 28 MoE layers, 4,608 experts in 14.34 GiB. During generation a service thread packs the input vectors and indices of cache misses, launches two HIP kernels and sends the results back through pinned host memory. The CPU keeps its original weighted sum order. Remaining misses use the CPU. Prefill still uses the upstream implementation.

## Build and run

Tested on Linux with ROCm 10, Rust 1.100.0, an RX 7900 XT as device 0 and RX 7800 XT as device 1. Check device order and free memory first. The model's experts must be resident in host RAM. Apply the patch from the root of a clean checkout at the pinned revision. Set PATCH to the absolute path of dual.patch.

```bash
git apply --check "$PATCH" && git apply "$PATCH"
PYROCLAST_CHIPS=gfx1100,gfx1101 PYROCLAST_ROCM=/opt/rocm cargo build --locked --release
```

Set MODEL to the UD-Q4_K_XL GGUF directory, DRAFT to the Q8_0 MTP directory and EYES to the matching BF16 mmproj file. Put Python with Pillow on PATH for vision. These settings follow the [single-card benchmark recipe](https://github.com/jarojarojaro-jaro/enigma-labz/tree/87cd9966e9df0634982c25e28038c9b2b475b469/mistral-5-nano-95b) with the second device enabled.

```bash
export HIP_VISIBLE_DEVICES=0,1 ROCR_VISIBLE_DEVICES=0,1
export HSA_USE_SVM=0 PYROCLAST_HUGEPAGES=1 PYROCLAST_ROCM=/opt/rocm
export LD_LIBRARY_PATH="/opt/rocm/lib:${LD_LIBRARY_PATH:-}"
export NC_SECOND_LAYERS=9 NC_SECOND_FIRST=0 NC_SECOND_EXCLUSIVE=1
taskset -c 0-11 target/release/pyroclast serve --gpu 0 --model "$MODEL" \
  --draft "$DRAFT" --eyes "$EYES" --ctx 500000 --threads 6 --ram 50 \
  --park 2 --reserve 0.75 --swaps 32 --port 18894
```

Use NC_SECOND_LAYERS=0 with the same executable for the single-card control. Use NC_SECOND_CHECK=96 in a separate validation run to compare individual GPU outputs with CPU results. Remove that setting before timing. Require GPU1 completion messages in the server log. This is a GGUF profile. FITQ2 uses a different loader.

## Measurements

Three alternating pairs used the same binary and vision settings with thinking off, two warmups, seven coding prompts, three English prompts and a separate LRU request. The context limit was 500K with short prompts. Rates are server decode tokens per second. The edit task is a subset of code.

| Workload | Single median | Dual median | Change |
|---|---:|---:|---:|
| Code | 198.11 | 227.01 | +14.59% |
| English | 131.10 | 142.87 | +8.98% |
| LRU | 146.30 | 197.70 | +35.13% |
| Edit | 314.60 | 366.00 | +16.34% |

Every paired workload mean improved. Responses differed across runs. For the 18 of 21 code pairs with identical text, completion length and stop reason, mean speed rose from 196.00 to 225.28. Only one English pair and one LRU pair matched. Throughput measurements do not establish answer quality. Maximum absolute CPU versus GPU1 difference was 1.66893e-6 over 96 checked batches. Two reversed color fixtures, JPEG text recognition and a follow-up arithmetic request passed on this machine.
