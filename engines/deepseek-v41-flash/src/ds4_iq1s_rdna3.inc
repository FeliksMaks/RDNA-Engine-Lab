// src/ds4/ds4_iq1s_rdna3.inc - Custom RDNA 3 (gfx1100/gfx1101/gfx1151) Wave32 IQ1_S decode kernels.
// Included inside namespace maya::ds4::gguf::iq (or ds4::iq) in src/ds4/ds4_iq.cu.
//
// Targets DeepSeek-V4.1-Flash IQ1_S (75% of all expert matrices; K=5120->2304 gate/up, K=2304->5120 down):
//   - Zero-LDS L1/vector-cache codebook lookup (eliminates 8 KiB LDS copy + __syncthreads() per workgroup)
//   - Explicit address_space(1) non-flat global loads (__HIP_DEVICE_COMPILE__ guarded)
//   - Hoisted codebook loads (issues all 4*RPT lookups before first v_dot4_i32_iu8 / sudot4)
//   - RPT=2, UNR=2 fused Gate+Up sharing Q8_1 activations across 2 rows per wave (100% bit-exact vs RW=1)
//   - BT=128 (4 waves/block) for higher WGP occupancy across gfx1100 (84 CUs) and gfx1101 (60 CUs)
//   - Down: LPR=8 (72/8 = 9 exact iterations, zero idle lanes), UNR=2 hoisted dual-sub-block loads
//
// Standalone cold-382MiB G=6 benchmark (13.82 MB/call):
//   gfx1100 (RX 7900 XT): GU 216.7 -> 447.1 GB/s (2.06x, diff=0.00e+00), DN 369.2 -> 425.1 GB/s (+15.1%)
//   gfx1101 (RX 7800 XT): GU 242.9 -> 363.0 GB/s (1.49x, diff=0.00e+00), DN 276.0 -> 332.9 GB/s (+20.6%)
//
// Toggle: DS4_IQ1S_RDNA3=1 (default off until end-to-end A/B + parity gate passes).

#if defined(MAYA_USE_HIP)

namespace iq1s_rdna3 {

#if defined(__HIP_DEVICE_COMPILE__)
template <typename T>
__device__ __forceinline__ T gld_as1(const T* p) {
    return *(const T __attribute__((address_space(1)))*)(uintptr_t)p;
}
#else
template <typename T>
__device__ __forceinline__ T gld_as1(const T* p) { return *p; }
#endif

__device__ __forceinline__ uint32_t ld2_u32_as1(const uint8_t* p) {
    return (uint32_t) gld_as1((const uint16_t*) p) | ((uint32_t) gld_as1((const uint16_t*) (p + 2)) << 16);
}

__device__ __forceinline__ int sdot4_rn(int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    const int8_t* pa = (const int8_t*) &a;
    const int8_t* pb = (const int8_t*) &b;
    return c + pa[0] * pb[0] + pa[1] * pb[1] + pa[2] * pb[2] + pa[3] * pb[3];
#endif
}

__device__ __forceinline__ uint32_t ld_iq1s_tab(uint32_t idx) {
    return gld_as1(((const uint32_t*) iq1s_grid_gpu) + idx);
}

__device__ __forceinline__ float dot_from_g(uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3,
                                            uint16_t h, uint16_t d16, const int4 xv0, const int4 xv1) {
    const uint32_t bias = iq1_bias(h & 0x8000u);
    int a0 = sdot4_rn(iq1c(g0 << 3, bias), xv0.x, 0);
    int a1 = sdot4_rn(iq1c(g0 >> 1, bias), xv0.y, 0);
    a0 = sdot4_rn(iq1c(g1 << 3, bias), xv0.z, a0);
    a1 = sdot4_rn(iq1c(g1 >> 1, bias), xv0.w, a1);
    a0 = sdot4_rn(iq1c(g2 << 3, bias), xv1.x, a0);
    a1 = sdot4_rn(iq1c(g2 >> 1, bias), xv1.y, a1);
    a0 = sdot4_rn(iq1c(g3 << 3, bias), xv1.z, a0);
    a1 = sdot4_rn(iq1c(g3 >> 1, bias), xv1.w, a1);
    const int s = 2 * (int) ((h >> 12) & 7u) + 1;
    const float d = __half2float(__ushort_as_half(d16)) * 0.125f;
    return d * (float) ((a0 + a1) * s);
}

// Compute 2x IQ1_S sub-block dots per row (gate+up) sharing the same Q8_1 activation loads.
// BT=128 (4 waves/block), LPR=32 (1 row/wave per RPT slot), RPT=2 (2 rows/wave), UNR=2 (2 sub-blocks in flight).
template <int NE, int RPT = 2, int UNR = 2>
__global__ void __launch_bounds__(128) iq1s_gu_kernel(const Args a, int groups) {
    (void) groups;
    const int grp = (int) blockIdx.y;
    const uint8_t* blob;
    int m0, m1;
    if (!group(a, grp, blob, m0, m1)) return;

    const int nsb = a.n_embd / 32;
    const size_t rb = (size_t) (a.n_embd / 256) * 50;
    const int lane = threadIdx.x & 31;
    const int base_row = ((int) blockIdx.x * 4 + (int) (threadIdx.x >> 5)) * RPT;
    if (base_row >= a.n_ff) return;

    const uint8_t* gbase = blob + a.tr[0];
    const uint8_t* ubase = blob + a.tr[1];
    const int4* xq4_base = (const int4*) a.xq;

    for (int mm = m0; mm < m1; mm += NE) {
        const int ne = min(NE, m1 - mm);
        int es[NE], xr[NE];
        #pragma unroll
        for (int i = 0; i < NE; ++i) {
            if (i < ne) {
                es[i] = a.grp_ptr != nullptr ? a.grp_ent[mm + i] : mm + i;
                xr[i] = a.grp_ptr != nullptr ? (es[i] >> 3) : 0;
            } else {
                es[i] = xr[i] = 0;
            }
        }
        float ag[RPT][NE], au[RPT][NE];
        #pragma unroll
        for (int r = 0; r < RPT; ++r) {
            #pragma unroll
            for (int i = 0; i < NE; ++i) ag[r][i] = au[r][i] = 0.0f;
        }

        int kb = lane;
        for (; kb + (UNR - 1) * 32 < nsb; kb += UNR * 32) {
            #pragma unroll
            for (int u = 0; u < UNR; ++u) {
                const int kbu = kb + u * 32;
                const int ib = kbu & 7;
                const size_t boff = (size_t) (kbu >> 3) * 50;
                uint32_t qg[RPT], qu[RPT];
                uint16_t hg[RPT], dg[RPT], hu[RPT], du[RPT];
                uint32_t gg0[RPT], gg1[RPT], gg2[RPT], gg3[RPT];
                uint32_t gu0[RPT], gu1[RPT], gu2[RPT], gu3[RPT];

                // 1) Hoist all weight loads across RPT rows (both gate & up)
                #pragma unroll
                for (int r = 0; r < RPT; ++r) {
                    const int row = base_row + r < a.n_ff ? base_row + r : a.n_ff - 1;
                    const uint8_t* bg = gbase + (size_t) row * rb + boff;
                    const uint8_t* bu = ubase + (size_t) row * rb + boff;
                    qg[r] = ld2_u32_as1(bg + 2 + 4 * ib);
                    hg[r] = gld_as1((const uint16_t*) (bg + 34 + 2 * ib));
                    dg[r] = gld_as1((const uint16_t*) bg);
                    qu[r] = ld2_u32_as1(bu + 2 + 4 * ib);
                    hu[r] = gld_as1((const uint16_t*) (bu + 34 + 2 * ib));
                    du[r] = gld_as1((const uint16_t*) bu);
                }
                // 2) Hoist all L1 codebook lookups back-to-back (zero LDS copy, zero __syncthreads!)
                #pragma unroll
                for (int r = 0; r < RPT; ++r) {
                    gg0[r] = ld_iq1s_tab((qg[r] & 255u) | ((hg[r] & 7u) << 8));
                    gg1[r] = ld_iq1s_tab(((qg[r] >> 8) & 255u) | (((hg[r] >> 3) & 7u) << 8));
                    gg2[r] = ld_iq1s_tab(((qg[r] >> 16) & 255u) | (((hg[r] >> 6) & 7u) << 8));
                    gg3[r] = ld_iq1s_tab(((qg[r] >> 24) & 255u) | (((hg[r] >> 9) & 7u) << 8));
                    gu0[r] = ld_iq1s_tab((qu[r] & 255u) | ((hu[r] & 7u) << 8));
                    gu1[r] = ld_iq1s_tab(((qu[r] >> 8) & 255u) | (((hu[r] >> 3) & 7u) << 8));
                    gu2[r] = ld_iq1s_tab(((qu[r] >> 16) & 255u) | (((hu[r] >> 6) & 7u) << 8));
                    gu3[r] = ld_iq1s_tab(((qu[r] >> 24) & 255u) | (((hu[r] >> 9) & 7u) << 8));
                }
                // 3) Reuse Q8_1 activation loads across all RPT rows
                #pragma unroll
                for (int i = 0; i < NE; ++i) {
                    if (i < ne) {
                        const int4* xp = xq4_base + ((size_t) xr[i] * nsb + kbu) * 2;
                        const int4 xa = gld_as1(xp);
                        const int4 xb = gld_as1(xp + 1);
                        const float dx = gld_as1(a.xd + (size_t) xr[i] * nsb + kbu);
                        #pragma unroll
                        for (int r = 0; r < RPT; ++r) {
                            ag[r][i] = fma_no_contract(dx, dot_from_g(gg0[r], gg1[r], gg2[r], gg3[r], hg[r], dg[r], xa, xb), ag[r][i]);
                            au[r][i] = fma_no_contract(dx, dot_from_g(gu0[r], gu1[r], gu2[r], gu3[r], hu[r], du[r], xa, xb), au[r][i]);
                        }
                    }
                }
            }
        }
        // Tail sub-blocks (when nsb is not a multiple of UNR*32)
        for (; kb < nsb; kb += 32) {
            const int ib = kb & 7;
            const size_t boff = (size_t) (kb >> 3) * 50;
            uint32_t qg[RPT], qu[RPT];
            uint16_t hg[RPT], dg[RPT], hu[RPT], du[RPT];
            uint32_t gg0[RPT], gg1[RPT], gg2[RPT], gg3[RPT];
            uint32_t gu0[RPT], gu1[RPT], gu2[RPT], gu3[RPT];
            #pragma unroll
            for (int r = 0; r < RPT; ++r) {
                const int row = base_row + r < a.n_ff ? base_row + r : a.n_ff - 1;
                const uint8_t* bg = gbase + (size_t) row * rb + boff;
                const uint8_t* bu = ubase + (size_t) row * rb + boff;
                qg[r] = ld2_u32_as1(bg + 2 + 4 * ib);
                hg[r] = gld_as1((const uint16_t*) (bg + 34 + 2 * ib));
                dg[r] = gld_as1((const uint16_t*) bg);
                qu[r] = ld2_u32_as1(bu + 2 + 4 * ib);
                hu[r] = gld_as1((const uint16_t*) (bu + 34 + 2 * ib));
                du[r] = gld_as1((const uint16_t*) bu);
            }
            #pragma unroll
            for (int r = 0; r < RPT; ++r) {
                gg0[r] = ld_iq1s_tab((qg[r] & 255u) | ((hg[r] & 7u) << 8));
                gg1[r] = ld_iq1s_tab(((qg[r] >> 8) & 255u) | (((hg[r] >> 3) & 7u) << 8));
                gg2[r] = ld_iq1s_tab(((qg[r] >> 16) & 255u) | (((hg[r] >> 6) & 7u) << 8));
                gg3[r] = ld_iq1s_tab(((qg[r] >> 24) & 255u) | (((hg[r] >> 9) & 7u) << 8));
                gu0[r] = ld_iq1s_tab((qu[r] & 255u) | ((hu[r] & 7u) << 8));
                gu1[r] = ld_iq1s_tab(((qu[r] >> 8) & 255u) | (((hu[r] >> 3) & 7u) << 8));
                gu2[r] = ld_iq1s_tab(((qu[r] >> 16) & 255u) | (((hu[r] >> 6) & 7u) << 8));
                gu3[r] = ld_iq1s_tab(((qu[r] >> 24) & 255u) | (((hu[r] >> 9) & 7u) << 8));
            }
            #pragma unroll
            for (int i = 0; i < NE; ++i) {
                if (i < ne) {
                    const int4* xp = xq4_base + ((size_t) xr[i] * nsb + kb) * 2;
                    const int4 xa = gld_as1(xp), xb = gld_as1(xp + 1);
                    const float dx = gld_as1(a.xd + (size_t) xr[i] * nsb + kb);
                    #pragma unroll
                    for (int r = 0; r < RPT; ++r) {
                        ag[r][i] = fma_no_contract(dx, dot_from_g(gg0[r], gg1[r], gg2[r], gg3[r], hg[r], dg[r], xa, xb), ag[r][i]);
                        au[r][i] = fma_no_contract(dx, dot_from_g(gu0[r], gu1[r], gu2[r], gu3[r], hu[r], du[r], xa, xb), au[r][i]);
                    }
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < RPT; ++r) {
            if (base_row + r < a.n_ff) {
                #pragma unroll
                for (int i = 0; i < NE; ++i) {
                    if (i < ne) {
                        const float gv = lanes_sum<1>(ag[r][i]);
                        const float uv = lanes_sum<1>(au[r][i]);
                        if (lane == 0) a.h[(size_t) es[i] * a.n_ff + base_row + r] = act_out<0>(gv, uv, a.limit, a.pexp);
                    }
                }
            }
        }
    }
}

// Custom RDNA 3 IQ1_S Down kernel: BT=128 (4 waves), RW=4 (LPR=8, 4 rows/wave), UNR=2 hoisted dual sub-block loads.
// Exact 72/8 = 9 iterations for DeepSeek-V4.1 n_ff=2304 (zero idle lanes, zero LDS copy, zero __syncthreads!).
template <int NE, int UNR = 2>
__global__ void __launch_bounds__(128) iq1s_dn_kernel(const Args a, int groups) {
    (void) groups;
    const int grp = (int) blockIdx.y;
    const uint8_t* blob;
    int m0, m1;
    if (!group(a, grp, blob, m0, m1)) return;

    const int nsb = a.n_ff / 32;
    const size_t rb = (size_t) (a.n_ff / 256) * 50;
    const int lane32 = threadIdx.x & 31, lane = lane32 & 7;
    const int row = ((int) blockIdx.x * 4 + (int) (threadIdx.x >> 5)) * 4 + (lane32 >> 3);
    if (row >= a.n_embd) return;

    const uint8_t* drow = blob + a.tr[2] + (size_t) row * rb;
    const int4* hq4_base = (const int4*) a.hq;

    for (int mm = m0; mm < m1; mm += NE) {
        const int ne = min(NE, m1 - mm);
        int es[NE];
        #pragma unroll
        for (int i = 0; i < NE; ++i)
            es[i] = i < ne ? (a.grp_ptr != nullptr ? a.grp_ent[mm + i] : mm + i) : 0;

        float ad[NE];
        #pragma unroll
        for (int i = 0; i < NE; ++i) ad[i] = 0.0f;

        int kb = lane;
        for (; kb + (UNR - 1) * 8 < nsb; kb += UNR * 8) {
            uint32_t q4[UNR]; uint16_t h[UNR], d16[UNR];
            uint32_t g0[UNR], g1[UNR], g2[UNR], g3[UNR];
            #pragma unroll
            for (int u = 0; u < UNR; ++u) {
                const int kbu = kb + u * 8;
                const int ib = kbu & 7;
                const uint8_t* b = drow + (size_t) (kbu >> 3) * 50;
                q4[u] = ld2_u32_as1(b + 2 + 4 * ib);
                h[u] = gld_as1((const uint16_t*) (b + 34 + 2 * ib));
                d16[u] = gld_as1((const uint16_t*) b);
            }
            #pragma unroll
            for (int u = 0; u < UNR; ++u) {
                g0[u] = ld_iq1s_tab((q4[u] & 255u) | ((h[u] & 7u) << 8));
                g1[u] = ld_iq1s_tab(((q4[u] >> 8) & 255u) | (((h[u] >> 3) & 7u) << 8));
                g2[u] = ld_iq1s_tab(((q4[u] >> 16) & 255u) | (((h[u] >> 6) & 7u) << 8));
                g3[u] = ld_iq1s_tab(((q4[u] >> 24) & 255u) | (((h[u] >> 9) & 7u) << 8));
            }
            #pragma unroll
            for (int u = 0; u < UNR; ++u) {
                const int kbu = kb + u * 8;
                #pragma unroll
                for (int i = 0; i < NE; ++i) {
                    if (i < ne) {
                        const int4* hp = hq4_base + ((size_t) es[i] * nsb + kbu) * 2;
                        const float dh = gld_as1(a.hd + (size_t) es[i] * nsb + kbu);
                        ad[i] = fma_no_contract(dh, dot_from_g(g0[u], g1[u], g2[u], g3[u], h[u], d16[u], gld_as1(hp), gld_as1(hp + 1)), ad[i]);
                    }
                }
            }
        }
        for (; kb < nsb; kb += 8) {
            const int ib = kb & 7;
            const uint8_t* b = drow + (size_t) (kb >> 3) * 50;
            const uint32_t q4 = ld2_u32_as1(b + 2 + 4 * ib);
            const uint16_t h = gld_as1((const uint16_t*) (b + 34 + 2 * ib));
            const uint16_t d16 = gld_as1((const uint16_t*) b);
            const uint32_t g0 = ld_iq1s_tab((q4 & 255u) | ((h & 7u) << 8));
            const uint32_t g1 = ld_iq1s_tab(((q4 >> 8) & 255u) | (((h >> 3) & 7u) << 8));
            const uint32_t g2 = ld_iq1s_tab(((q4 >> 16) & 255u) | (((h >> 6) & 7u) << 8));
            const uint32_t g3 = ld_iq1s_tab(((q4 >> 24) & 255u) | (((h >> 9) & 7u) << 8));
            #pragma unroll
            for (int i = 0; i < NE; ++i) {
                if (i < ne) {
                    const int4* hp = hq4_base + ((size_t) es[i] * nsb + kb) * 2;
                    const float dh = gld_as1(a.hd + (size_t) es[i] * nsb + kb);
                    ad[i] = fma_no_contract(dh, dot_from_g(g0, g1, g2, g3, h, d16, gld_as1(hp), gld_as1(hp + 1)), ad[i]);
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < NE; ++i) {
            if (i < ne) {
                const float v = lanes_sum<4>(ad[i]);
                if (lane == 0) a.part[(size_t) es[i] * a.n_embd + row] = v;
            }
        }
    }
}

inline bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("DS4_IQ1S_RDNA3");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

template <int NE>
inline bool try_launch_gu(const Args& a, int groups, cudaStream_t s) {
    if (!enabled() || NE > 4 || a.tg != kIQ1_S || a.tu != kIQ1_S || a.n_ff % 8 != 0 || a.n_embd % 256 != 0) return false;
    const dim3 g((unsigned) (a.n_ff / 8), (unsigned) groups);
    pdl_launch(iq1s_gu_kernel<NE, 2, 2>, g, 128, 0, s, a, groups);
    return true;
}

template <int NE>
inline bool try_launch_dn(const Args& a, int groups, cudaStream_t s) {
    if (!enabled() || NE > 4 || a.td != kIQ1_S || a.n_embd % 16 != 0 || a.n_ff % 256 != 0) return false;
    const dim3 g((unsigned) (a.n_embd / 16), (unsigned) groups);
    pdl_launch(iq1s_dn_kernel<NE, 2>, g, 128, 0, s, a, groups);
    return true;
}

}  // namespace iq1s_rdna3

#endif  // MAYA_USE_HIP
