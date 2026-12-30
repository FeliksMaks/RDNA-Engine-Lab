# IQ4_XS projection for Citri

Tested with the Enigma LABZ SC117 setup on Citri `c0b2cf2`, a Radeon RX 7900 XT and Mesa RADV. SC117 contains IQ4_XS projections even though its main quantization is IQ3_XXS. This shader uses a 1 KiB table to expand two signed levels per byte, interleaves them into packed dots and reuses decoded weights for 2–8 tokens. Four Wave32 subgroups process four rows per workgroup. The shader relies on the existing packed layout and padded dispatch.

## Build and compare

Use a separate built copy of [Enigma LABZ](https://github.com/jarojarojaro-jaro/enigma-labz) with its `citri/build/engine` directory, Ruby dependencies, `edit.py` and workspace support. Install glslc, spirv-val and patch. Set absolute paths and select the intended RADV device. The prepare step modifies this copy's Ruby graph and writes seven variants in both shader directories. Stop a running server before patching.

```bash
export CITRI=/path/to/citri
export TARGET=/path/to/first-SC117-shard.gguf
export DRAFT=/path/to/Qwen4-35B-A3B-DFlash2-BF16.gguf
export PROMPT=/path/to/short-text-file.txt
here=$PWD
bash "$here/prepare.sh"
mkdir results && cd results
taskset -c 2-5 bash "$here/compare.sh"
```

Set `CITRI_LAB_IQ4=1` when starting Citri to enable the workspace path for format pair `[55,0]` on verify widths 2–8 and tile_prompt. Omit the variable to use the old path. The default comparison checks for a 7900 XT. Change `EXPECTED_GPU` only after confirming Wave32 support and device selection. Pick CPU affinity for your machine.

## Results and limitations

The baseline already used tuned compact loads, LDS codebooks and a parallel draft pass. Capacity was 262,144 tokens with attention split 16 and 4 GiB cache. Across three pairs, the median width-8 QKV/gate time dropped from 0.4014 to 0.2811 ms. Whole width-8 verification dropped from 9.5148 to 9.3491 ms. Each verifier run used six warmups and 29 timed samples per width.

| Workload | Baseline tok/s | Pair table tok/s |
|---|---:|---:|
| Python | 427.72 | 435.33 |
| Story | 220.97 | 224.85 |
| JSON | 559.13 | 573.63 |
| File edit | 733.97 | 745.53 |

Generation medians use 400 greedy tokens per task, excluding prefill and first token, with the same recorded width choices in each pair. The two builds matched all 4,800 generated positions and the 29 acceptance/rollback cases in each pair. Independent adaptive runs produced different stories, including across baseline runs. The existing batched baseline also failed its scalar reference comparison at width 2, keep 1. These tests establish parity with that batched baseline only.
