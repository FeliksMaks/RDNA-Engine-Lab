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

## Starting the secondary GPU earlier

Apply [wake.patch](wake.patch) after dual.patch and draft-depth.patch, then rebuild. This optional change is under the same [license](LICENSE). For the tested profile keep the first nine secondary layers, exclusive placement, six CPU workers, 32 swaps, vision and five guesses. Set NC_WAKE=1 in the server environment. Unset it or use 0 to disable the extra launch.

When the primary queues a pass, the secondary service thread starts one up-projection row from its last valid device inputs before waiting for the first route mailbox. This writes scratch only. The real batch replaces the inputs and rewrites its scratch on the same stream before the down projection. No previous answer is consumed. The first pass has no prior inputs and skips the launch. This costs a little extra GPU work. Power and clock transitions were not measured.

The first of nine consecutive secondary layers averaged 552 microseconds of host-observed service versus 161 for the last, with the same average row count. Moving layer 7 to 27 made an isolated batch cost 492 microseconds and lost 2.21% on matching replies in a screen. A 32-row warm-up gave little additional benefit over one row in a single screen.

[Three paired rounds](wake-results.csv) used the same request indices as the draft comparison above. Round A used the new binary with the switch off then on. Rounds B and C used the deployed five-guess binary as control, in reverse then forward order. No compilation ran during these measurements. Median of per-round mean server decode rates, short prompts, thinking off.

| Workload | Control tok/s | One row tok/s | Change | Matching replies |
|---|---:|---:|---:|---:|
| All requests | 205.11 | 208.01 | +1.41% | 25/33 |
| Matching subset | 217.32 | 220.13 | +1.29% | 25/25 |
| Code | 231.91 | 234.91 | +1.29% | 20/21 |
| Edit within code | 367.90 | 369.30 | +0.38% | 3/3 |
| LRU | 199.50 | 203.50 | +2.01% | 3/3 |
| English | 143.80 | 146.80 | +2.09% | 2/9 |

Matching compares message, completion count and finish reason. The matched subset improved in each round. The two deployed-control rounds alone gained 1.30% on 18 matching replies. English had too few matches to establish an equivalent-output gain. The small test set and changing expert cache limit generalization. Both image color orders, JPEG OCR and post-image arithmetic passed.

Apply [wake-test.patch](wake-test.patch) for the release unit suite. It aligns the synthetic expert buffer for AVX-512, matching the runtime arena. It affects tests only. With the image dependencies on PATH, 218 tests passed and 14 were ignored. The upstream server suite passed 49 checks after both listeners were ready. The same command with a 5,000-token prompt, 150 generated tokens and swaps disabled reproduced all 150 tokens for each temperature (0, 0.7, 1.0) between control and speculative paths within the enabled build.

## Single versus dual by drafting mode

[Per-request timings](mtp-matrix.csv) from the wake build with the same Q4 XL weights, vision enabled, 500K cap, six physical cores, 32 swaps, 0.35 confidence threshold and 160 history. A fresh process served two warmups followed by Python, Rust, editing, two prose prompts, LRU and a high-reasoning database request. Each timed set generated 2,351 tokens. The six other prompts had reasoning disabled. Time excludes model loading and includes prefill. The speed column divides total generated tokens after each first token by total decode time. This seven-request test uses different lengths and tasks from the code table above.

| Placement | Draft mode | Decode tok/s | Seven requests (s) |
|---|---|---:|---:|
| RX 7900 XT | Off | 98.8 | 24.80 |
| Both | Off | 101.1 | 24.43 |
| Both | Lookup only | 121.2 | 20.59 |
| Both | Q8 MTP depth 3 plus lookup | 193.1 | 13.40 |
| RX 7900 XT | Q8 MTP depth 5 plus lookup | 161.0 | 15.66 |
| Both | Q8 MTP depth 5 plus lookup | 192.2 | 13.44 |

The depth-five rows combine two runs in opposite order. Dual decode won 14/14 requests, with matching messages, token counts and finish reasons in 5/14. Other rows are single screens. The 0.05 s difference between depths three and five is inconclusive. The high-reasoning item hit its output limit. These runs measure throughput, not answer quality.

For run labels mxA and mxB, the first digit after the letter indicates secondary layer count, the next is --guess. The copy suffix means --draft off with positive --guess. That freed primary space for 4,641 expert slots versus 4,023 with the head loaded. Depth zero kept the head loaded and proposed zero tokens. The lookup-only run accepted 455 of 480 proposals yet only the edit exceeded 105 tok/s. With depth five, both cards together accepted 2,886 of 4,036 proposals across the two runs, combining lookup and MTP. Acceptance percentage alone is insufficient to predict speed.
A separate single screen produced identical 203-token answers on 38, 522 and 4,108 input tokens. Single-card prompt times were 127.8, 293.5 and 988.9 ms versus dual 136.5, 307.8 and 1004.4 ms. Combined prompt and decode time at 4,108 was 1839.9 ms single versus 1742.1 ms dual. Single-card startup also took about a second less. Next measure short answers at 4K and 32K with representative documents and cache misses before changing placement. Profile prefill separately from generation.
