# NemoChonk-Nano-95B-A7B (RDNA 3 / 3.5 Index)

Dedicated slot in `RDNA-Engine-Lab` for NemoChonk-Nano-95B-A7B RDNA 3 / 3.5 kernel notes and future consolidations.

## Key Verified Patterns
- **`IQ3_S` multi-row decode (WP5):**
  - UP (`nb=3`): `RPT=2 x ITER=2, BT=256`, pre-issued `u16 d/q16` loads cutting 2 KB LDS codebook loads/barriers `4×`
  - DN (`nb=16`): `RPT=2, BT=128, UNR=4`
  - Bit-exact (`max_diff=0.000e+00`) across tested shapes
- **Synchronization:** Use `cudaMemsetAsync` / `hipMemsetAsync` on non-blocking decode streams (default-stream `memset` caused silent Layer 0 divergence).
- **Speculative decoding:** Unthrottling adaptive draft width (`policy=0`) with MTP + suffix drafting yielded large end-to-end throughput gains on code, prose, and repetitive outputs.

## `v1.3.0` Patches (`patches/`)
- **`warpgrid_nc_moev2_fq6v3.patch`** (`src/rocm/kernels_fitq.hip`):
  1. **Ground-up 4-kernel fused `MoE v2` (`WARPGRID_NC_MOE_V2=2`):** Collapses 6 kernels → 4 (`prep_fwht_q8`, fused `W1+FWHT-128+osigns+omask+clamped_relu2+isigns+FWHT-128+Q8` in CTA LDS/regs, `480-CTA` `sudot4` `W2`, `fwht_wsum_bf16`). Standalone cold `fq3`: `gfx1100` **`159.81 → 55.03 us` (`2.90×`, `74.3%` peak `W2`)**; `gfx1101` **`88.01 → 65.76 us` (`1.34×`, `74.6%` peak `W2`)**.
  2. **Multi-token exact-FP32 `fq6 v3` (`WARPGRID_NC_FQ6_V2=2`):** Reads each dense `fq6` matrix once across `M=1..4` verify tokens with exact FP32 `fmaf` + `16..32` rows/CTA + fused `lm_head` `FWHT-128`. Same-binary A/B (`32K`): `k=1` **`69.48` code / `67.60` prose** (`+18.1%` / `+22.8%` vs session start), `k=2` `+8.8%`/`+6.2%`, `k=3` `+19.9%`/`+14.0%`.
  3. **`1,048,576` (1M) token context + `0 MiB` permanent VRAM Pixtral Vision PASS:** `gpu0=6 gpu1=13 gtt=10 (10.73 GiB)`, **`PROSE 56.00 tok/s`**, exact shape recognition (`2.95 s` wall).

*Credit: upstream `project-maya`, `WarpGrid` (`cglab-public/warpgrid`), & `Carnelian` (`android-imdad/Carnelian`).*
