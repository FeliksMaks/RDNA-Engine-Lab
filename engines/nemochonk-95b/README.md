# NemoChonk-Nano-95B-A7B (RDNA 3 / 3.5 Index)

Dedicated slot in `RDNA-Engine-Lab` for NemoChonk-Nano-95B-A7B RDNA 3 / 3.5 kernel notes and future consolidations.

## Key Verified Patterns
- **`IQ3_S` multi-row decode (WP5):**
  - UP (`nb=3`): `RPT=2 x ITER=2, BT=256`, pre-issued `u16 d/q16` loads cutting 2 KB LDS codebook loads/barriers `4×`
  - DN (`nb=16`): `RPT=2, BT=128, UNR=4`
  - Bit-exact (`max_diff=0.000e+00`) across tested shapes
- **Synchronization:** Use `cudaMemsetAsync` / `hipMemsetAsync` on non-blocking decode streams (default-stream `memset` caused silent Layer 0 divergence).
- **Speculative decoding:** Unthrottling adaptive draft width (`policy=0`) with MTP + suffix drafting yielded large end-to-end throughput gains on code, prose, and repetitive outputs.

*Credit: upstream `project-maya` & `Carnelian` (`android-imdad/Carnelian`).*
