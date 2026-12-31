# IQ1_S expert grouping on RDNA 3

Experimental link-time overrides for the 5120 × 2304 DeepSeek-V4.1-Flash expert shape. A persistent workgroup iterates over live experts and processes their entries in batches of six, specializing the last one through five rows. The recommended experiment enables only down projection. Gate/up regressed on mixed groups.

## Build and check

Copy this directory into a disposable working directory next to a tuned project-maya checkout named `project-maya`. Requires the matching Linux HIP build with `build-ds4/CMakeFiles/maya-ds4.dir/{flags.make,link.txt}`, its existing objects, the IQ1_S RDNA3 include and bundled llama.cpp tables. The linker wrappers depend on this specific C++ ABI. Check the symbol names and launch helpers before porting. No installed files are replaced.

```sh
python3 xbuild.py pool
bash psweep.sh
```

The sweep checks both cards, comparing final output buffers from the last bank of each case with cmp. Each line in [run 1](six.log) and [run 2](sixcheck.log) gives median microseconds for stock, 2, 4, 8 and uncapped workgroup rows. Case 0 mixes one through six entries. At four rows mixed down took 53.29 → 45.14 µs on gfx1100 and 75.11 → 60.40 µs on gfx1101 in run 1.

## Model results

Use the linked maya-pool executable. DS4_X=0 selects stock, 16 enables down, 8 enables gate/up and 24 enables both. Keep DS4_POOL=4. Bits 1, 2 and 4 are separate exploratory IQ2_XXS and wide-window paths and stayed disabled.

For the IQ1_M model with DSpark-XS2, use six experts, CPU stand-ins, RAM skip weight 0.25, disk skip weight 1, LFU 48 GB, repeatable mode, suffix 12, MTP and target graphs on. These approximate settings can produce different tokens across process starts. Use greedy generation, no prompt reuse and the same 32-token warmup. The prompt was “Write a complete Python LRU cache class using OrderedDict with type hints, get/put/delete methods, capacity validation, and brief docstrings. Output only Python code.”

| 256 generated tokens, confidence 0.15 and cumulative floor 0.4 | Run 1 | Run 2 | Rounds |
|---|---:|---:|---:|
| Stock dispatch | 83.27 | 82.20 | 60 |
| Down + router fusion + gated second draft | 86.88 | 87.74 | 56 |

The candidate used DS4_X=16, DS4_ROUTE_FUSE=2, DS4_DSPARK_CHAIN=1, DS4_DSPARK_LAZY=0, DS4_DSPARK_CHAIN_CUM=0.55 and DS4_DSPARK_CHAIN_C4=0.8. Throughput excludes prompt ingestion. Warmup and output token IDs matched across the pair of processes. The 5.5% mean improvement is preliminary and includes the change in draft policy. Isolate each switch before deployment. At 56 rounds, 100 tok/s requires 45.71 ms per round versus 52.10 measured on the second pass.
