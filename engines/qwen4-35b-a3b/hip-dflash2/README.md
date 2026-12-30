# Qwen4-35B-A3B on two RDNA 3 GPUs

Experimental single-slot greedy text decoding for Maya with a GPU DFlash2 drafter. The fastest tested setting overall remains Maya MTP plus lookup. This adapter lets you benchmark the alternative without overwriting Maya.

## Measured decode speed

Linux, ROCm 10.2.0, RX 7900 XT followed by RX 7800 XT, UD-Q4_K_XL GGUF with Q8 Engram, Q8 KV, 32,768 context capacity and 4,096 prefill chunk. Each column gives median generated tokens per second over three fresh processes per mode in varied order. Each process warmed up with 32 generated tokens, then generated 256 per prompt with no reused prefix. The code and prose inputs contained 34 and 36 tokens. Post-4K measures generation after 4,096 input tokens. Prompt processing is excluded.

| Mode | Target layers | Code | Prose | Post-4K |
|---|---|---:|---:|---:|
| Plain Maya | 26/14 | 111.23 | 111.25 | 106.78 |
| BF16 DFlash2 | 26/14 | 129.48 | 108.71 | 137.56 |
| Packed Q8 DFlash2 | 26/14 | 146.28 | 125.40 | 152.60 |
| Maya MTP + lookup | 28/12 | 154.05 | 146.02 | 178.72 |

The packed projections improved DFlash2 by 13.0%, 15.4% and 10.9%. The median of process mean proposal times was 5.2245 ms for BF16 and 2.6437 ms for Q8, including warmup and context updates. Q8 kept 163/270, 148/316 and 182/216 proposals. All 36 timed outputs matched the corresponding plain token hashes. These three inputs are a regression sample. Use your own tokenized prompts to check other workloads.

## Build a separate CLI

Use a Zen 5 Linux host with ROCm hipcc, hipBLAS, hipBLASLt, liburing development headers, CMake, GCC with C++17 support, patch and Python 3. Use trusted upstream checkouts matching the tested revisions. The build targets gfx1100 and gfx1101. Change `-march=znver5` in build.sh and rebuild the upstream libraries consistently on another CPU.

From this directory, set absolute paths. For a fresh [Maya](https://github.com/peasantsmith/project-maya) checkout at `a47693db`, apply the two accompanying v1.3.0 patches once before building. Skip the patch and CMake steps if using an already patched, compatible Maya build. Set `WARPGRID` to [WarpGrid](https://github.com/cglab-public/warpgrid) at `5a0ad0b`.

```bash
export MAYA=/path/to/project-maya WARPGRID=/path/to/warpgrid
export PATH=/opt/rocm/bin:$PATH
export LD_LIBRARY_PATH=/opt/rocm/lib:${LD_LIBRARY_PATH:-}
patch -d "$MAYA" -p0 --forward < ../patches/maya_qwen4moe_unlock_gfx1101.patch
patch -d "$MAYA" -p0 --forward < ../patches/maya_qwen4moe_ple_split_skip.patch
cmake -S "$MAYA" -B "$MAYA/build-qwen4moe" -DCMAKE_BUILD_TYPE=Release \
  -DMAYA_ENABLE_HIP=ON -DMAYA_ENABLE_CUDA=OFF -DMAYA_QWEN4MOE_ONLY=ON \
  -DMAYA_PORTABLE=OFF '-DCMAKE_HIP_ARCHITECTURES=gfx1100;gfx1101'
cmake --build "$MAYA/build-qwen4moe" --target maya-qwen4moe -j 6
bash build.sh
```

The measured build linked existing `libq4_core.a` and `libq4_gpu.a`. Set `MAYA_BUILD` for a nonstandard build directory. The adapter generates modified copies under `OUT` (default `out`), compiles WarpGrid's ROCm engine and links `maya-df2`. Set `REBUILD=1` after changing dependencies or flags. The source matcher fails if the expected code has changed.

## Run and compare

Supply the first GGUF shard with the expected companion shard arrangement, the compatible Q8 Engram file, and the five-layer Qwen4-35B-A3B DFlash2 **BF16 safetensors directory** with config.json. The draft input stays BF16 on disk. A GGUF drafter is incompatible with this adapter. Confirm GPU order and leave both devices free.

```bash
export ROCR_VISIBLE_DEVICES=0,1 HIP_VISIBLE_DEVICES=0,1
export TARGET=/path/to/first-shard.gguf PLE=/path/to/engram-Q8_0.gguf_file
export DRAFT=/path/to/Qwen4-35B-A3B-DFlash2
# Each input is a comma-separated list of target tokenizer IDs.
for mode in plain mtp bf16 q8; do
    MODE=$mode python3 bench.py --tokens 256 --repeat 3 \
        --ids code.txt --ids prose.txt --ids long.txt \
        -- bash run.sh --serve > "$mode.jsonl" || exit 1
done
python3 compare.py plain.jsonl mtp.jsonl bf16.jsonl q8.jsonl
MODE=q8 bash run.sh --tokens code.txt --greedy -n 128
```

The example repeats requests inside each process. For independent process measurements, use `--repeat 1` and vary mode order across launches. Keep input order fixed. The benchmark rejects early stops and prefix reuse. `--save DIR` stores generated IDs locally. Use `--spec 1` on bench.py to check target capture without proposals. The stdio protocol is Maya's native server protocol. No HTTP service is installed.

## Implementation and limits

- `run.sh` selects `MAYA_DFLASH_HIP=1` for the two DFlash2 modes. Q8 additionally sets `MAYA_DFLASH_Q8=1`. Set `SPEC` from 2 to 8, default 4 including the anchor. Width 4 beat width 5 in screening. `SPLIT` overrides layer placement. The 28/12 target split exhausted memory with the drafter on GPU 0. `MAYA_DFLASH_DEVICE=1` with 28/12 worked but was slower in screening.
- Maya supplies committed mixed features at block inputs 20, 24, 28, 32 and 36. The adapter preserves normalization fusion for mixed taps, packs FP32 rows to BF16 in tap-major order, expands the anchor and mask and runs WarpGrid's graph-enabled draft engine. Some host staging remains for features and embeddings. Prompt reuse is disabled for this path. Keep snapshot settings consistent with the baseline.
- Packed mode uses signed dot4 against 128-value Q8 groups for the draft head, MLP, attention and auxiliary projections. Each wave reuses a weight row across up to eight tokens. Q/K/V and gate/up reuse their input quantization. Larger context batches keep BF16 hipBLAS. Packed weights currently coexist with the originals.
- The draft head uses the first 65,536 tokens by default. Change `MAYA_DFLASH_VOCAB` in multiples of 256 up to 248,320 subject to available memory. Hierarchical top-16 preserves score order within this subset, breaking ties by token ID. Set `MAYA_DFLASH_SERIAL_TOPK=1` only with BF16 for the upstream selection control. The target still verifies over the full vocabulary.
- Greedy one-slot text only. Tree drafting, image requests, sampling and prefix reuse are outside the tested path. The 32K value is allocated capacity. The longest timed prompt had 4,096 tokens. Do not extrapolate these numbers to a full 32K prompt.
