using namespace iq1s_rdna3;
template<int NE>
__device__ __forceinline__ void rows_gu(const Args &a,const uint8_t *blob,int m0,int m1) {
    constexpr int UNR=2;
    constexpr int RPT=2;
    (void)RPT;
    const int nsb = 5120 / 32;
    const size_t rb = (size_t) (5120 / 256) * 50;
    const int lane = threadIdx.x & 31;
    const int base_row = ((int) blockIdx.x * 4 + (int) (threadIdx.x >> 5)) * RPT;
    if (base_row >= 2304) return;

    const uint8_t* gbase = blob + a.tr[0];
    const uint8_t* ubase = blob + a.tr[1];
    const int4* xq4_base = (const int4*) a.xq;

    for (int mm = m0; mm < m1; mm += NE) {
        constexpr int ne = NE;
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
                    const int row = base_row + r < 2304 ? base_row + r : 2304 - 1;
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
                const int row = base_row + r < 2304 ? base_row + r : 2304 - 1;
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
            if (base_row + r < 2304) {
                #pragma unroll
                for (int i = 0; i < NE; ++i) {
                    if (i < ne) {
                        const float gv = lanes_sum<1>(ag[r][i]);
                        const float uv = lanes_sum<1>(au[r][i]);
                        if (lane == 0) a.h[(size_t) es[i] * 2304 + base_row + r] = act_out<0>(gv, uv, a.limit, a.pexp);
                    }
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128) pool_gu(Args a,int groups) {
    const int live = a.grp_ptr ? min(*a.n_groups,groups) : groups;
    for(int id=blockIdx.y;id<live;id+=gridDim.y) {
        const uint8_t* blob; int l,h;
        if(!group(a,id,blob,l,h)) continue;
        // An expert receives a distinct row for every entry. No cross-group
        // reduction here. Unroll the exact active count, with a 6-row loop.
        for(;l+6<=h;l+=6) rows_gu<6>(a,blob,l,l+6);
        switch(h-l) {
          case 5: rows_gu<5>(a,blob,l,h);break;
          case 4: rows_gu<4>(a,blob,l,h);break;
          case 3: rows_gu<3>(a,blob,l,h);break;
          case 2: rows_gu<2>(a,blob,l,h);break;
          case 1: rows_gu<1>(a,blob,l,h);break;
        }
    }
}
template<int NE>
__device__ __forceinline__ void rows_dn(const Args &a,const uint8_t *blob,int m0,int m1) {
    constexpr int UNR=3;
    constexpr int RPT=2;
    (void)RPT;
    const int nsb = 2304 / 32;
    const size_t rb = (size_t) (2304 / 256) * 50;
    const int lane32 = threadIdx.x & 31, lane = lane32 & 7;
    const int row = ((int) blockIdx.x * 4 + (int) (threadIdx.x >> 5)) * 4 + (lane32 >> 3);
    if (row >= 5120) return;

    const uint8_t* drow = blob + a.tr[2] + (size_t) row * rb;
    const int4* hq4_base = (const int4*) a.hq;

    for (int mm = m0; mm < m1; mm += NE) {
        constexpr int ne = NE;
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
                if (lane == 0) a.part[(size_t) es[i] * 5120 + row] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(128) pool_dn(Args a,int groups) {
    const int live = a.grp_ptr ? min(*a.n_groups,groups) : groups;
    for(int id=blockIdx.y;id<live;id+=gridDim.y) {
        const uint8_t* blob; int l,h;
        if(!group(a,id,blob,l,h)) continue;
        // An expert receives a distinct row for every entry. No cross-group
        // reduction here. Unroll the exact active count, with a 6-row loop.
        for(;l+6<=h;l+=6) rows_dn<6>(a,blob,l,l+6);
        switch(h-l) {
          case 5: rows_dn<5>(a,blob,l,h);break;
          case 4: rows_dn<4>(a,blob,l,h);break;
          case 3: rows_dn<3>(a,blob,l,h);break;
          case 2: rows_dn<2>(a,blob,l,h);break;
          case 1: rows_dn<1>(a,blob,l,h);break;
        }
    }
}


template<int NE, int RPT_D, int UNR_D>
__device__ __forceinline__ void rows_dn_v2(const Args &a, const uint8_t *blob, int m0, int m1, int base_row) {
    constexpr int nsb = 2304 / 32; // 72
    constexpr size_t rb = (size_t)(2304 / 256) * 50;
    const int lane = threadIdx.x & 7;
    const uint8_t* dbase = blob + a.tr[2];
    const int4* hq4_base = (const int4*)a.hq;
    for (int mm = m0; mm < m1; mm += NE) {
        int es[NE];
        #pragma unroll
        for (int i = 0; i < NE; ++i) es[i] = a.grp_ptr ? a.grp_ent[mm + i] : mm + i;
        float ad[RPT_D][NE];
        #pragma unroll
        for (int r = 0; r < RPT_D; ++r)
            #pragma unroll
            for (int i = 0; i < NE; ++i) ad[r][i] = 0.0f;
        for (int kb = lane; kb < nsb; kb += UNR_D * 8) {
            uint32_t q4[RPT_D][UNR_D], g0[RPT_D][UNR_D], g1[RPT_D][UNR_D], g2[RPT_D][UNR_D], g3[RPT_D][UNR_D];
            uint16_t h[RPT_D][UNR_D], d16[RPT_D][UNR_D];
            #pragma unroll
            for (int u = 0; u < UNR_D; ++u) {
                const int kbu = kb + u * 8;
                const int ib = kbu & 7;
                const size_t boff = (size_t)(kbu >> 3) * 50;
                #pragma unroll
                for (int r = 0; r < RPT_D; ++r) {
                    const uint8_t* b = dbase + (size_t)(base_row + r) * rb + boff;
                    q4[r][u] = ld2_u32_as1(b + 2 + 4 * ib);
                    h[r][u] = gld_as1((const uint16_t*)(b + 34 + 2 * ib));
                    d16[r][u] = gld_as1((const uint16_t*)b);
                }
            }
            #pragma unroll
            for (int u = 0; u < UNR_D; ++u)
                #pragma unroll
                for (int r = 0; r < RPT_D; ++r) {
                    g0[r][u] = ld_iq1s_tab((q4[r][u] & 255u) | ((h[r][u] & 7u) << 8));
                    g1[r][u] = ld_iq1s_tab(((q4[r][u] >> 8) & 255u) | (((h[r][u] >> 3) & 7u) << 8));
                    g2[r][u] = ld_iq1s_tab(((q4[r][u] >> 16) & 255u) | (((h[r][u] >> 6) & 7u) << 8));
                    g3[r][u] = ld_iq1s_tab(((q4[r][u] >> 24) & 255u) | (((h[r][u] >> 9) & 7u) << 8));
                }
            #pragma unroll
            for (int u = 0; u < UNR_D; ++u) {
                const int kbu = kb + u * 8;
                #pragma unroll
                for (int i = 0; i < NE; ++i) {
                    const int4* hp = hq4_base + ((size_t)es[i] * nsb + kbu) * 2;
                    const int4 ha = gld_as1(hp), hb = gld_as1(hp + 1);
                    const float dh = gld_as1(a.hd + (size_t)es[i] * nsb + kbu);
                    #pragma unroll
                    for (int r = 0; r < RPT_D; ++r)
                        ad[r][i] = fma_no_contract(dh, dot_from_g(g0[r][u], g1[r][u], g2[r][u], g3[r][u], h[r][u], d16[r][u], ha, hb), ad[r][i]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < RPT_D; ++r)
            #pragma unroll
            for (int i = 0; i < NE; ++i) {
                const float v = lanes_sum<4>(ad[r][i]);
                if (lane == 0) a.part[(size_t)es[i] * 5120 + base_row + r] = v;
            }
    }
}

__global__ void __launch_bounds__(128) pool_dn_v2(Args a, int groups) {
    const int lane32 = threadIdx.x & 31;
    const int base_row = (((int)blockIdx.x * 4 + (int)(threadIdx.x >> 5)) * 4 + (lane32 >> 3)) * 4;
    if (base_row >= 5120) return;
    const int live = a.grp_ptr ? min(*a.n_groups, groups) : groups;
    for (int id = blockIdx.y; id < live; id += gridDim.y) {
        const uint8_t* blob; int l, h;
        if (!group(a, id, blob, l, h)) continue;
        for (; l + 6 <= h; l += 6) rows_dn_v2<6, 4, 1>(a, blob, l, l + 6, base_row);
        switch (h - l) {
            case 5: rows_dn_v2<5, 4, 1>(a, blob, l, h, base_row); break;
            case 4: rows_dn_v2<4, 4, 1>(a, blob, l, h, base_row); break;
            case 3:
                rows_dn_v2<3, 2, 3>(a, blob, l, h, base_row);
                rows_dn_v2<3, 2, 3>(a, blob, l, h, base_row + 2);
                break;
            case 2:
                rows_dn_v2<2, 2, 3>(a, blob, l, h, base_row);
                rows_dn_v2<2, 2, 3>(a, blob, l, h, base_row + 2);
                break;
            case 1:
                rows_dn_v2<1, 2, 3>(a, blob, l, h, base_row);
                rows_dn_v2<1, 2, 3>(a, blob, l, h, base_row + 2);
                break;
        }
    }
}


// =========================================================================
// pool_v3.inc additions (2027-01-02):
//   DS4_X bitmask:
//     1|2  = legacy xxs_down (1=LUT, 2=no-LUT)
//     4    = iq1s_rdna3 n>6
//     8    = legacy pool_gu (247 VGPRs)
//     16   = pool_dn (197 VGPRs)
//     32   = pool_dn_v2 (176 VGPRs, bit-exact -26.4%)
//     64   = pool_dn_v3 (STREAM_G + hoisted bias/ds, FAST_DS=true, 152 VGPRs, -34.2% XT / -32.6% 7800XT)
//     128  = pool_gu_v3 (STREAM_G + hoisted bias/ds, 146 VGPRs, -26.6% XT / -27.9% 7800XT)
//     256  = xxs_dn_v3  (STREAM_J + hoisted ds, no-LDS, LANES=8 RPT=4, -38.3% XT / -34.1% 7800XT)
//     512  = xxs_gu_v3  (STREAM_J + hoisted ds, no-LDS, RPT=2)
//     1024 = pool_dn_v3_exact (STREAM_G, FAST_DS=false, 100% bit-exact vs pool_dn_v2)
//     2048 = xxs_dn_v3_lds_e6 (use 2 KiB LDS for h-l>=6: -44.1% XT / -41.8% 7800XT!)
// =========================================================================

// --- 1. IQ1_S DOWN v3: STREAM_G + hoisted bias/ds ---
template<int NE, int RPT_D, bool FAST_DS>
__device__ __forceinline__ void rows_dn_v3(const Args &a, const uint8_t *blob, int m0, int m1, int base_row) {
    constexpr int nsb = 72;
    constexpr size_t rb = 9 * 50;
    const int lane = threadIdx.x & 7;
    const uint8_t* dbase = blob + a.tr[2];
    const uint32_t* tp = (const uint32_t*)iq1s_grid_gpu;
    for (int mm = m0; mm < m1; mm += NE) {
        int es[NE];
        #pragma unroll
        for (int i = 0; i < NE; ++i) es[i] = a.grp_ptr ? a.grp_ent[mm + i] : mm + i;
        float ad[RPT_D][NE];
        #pragma unroll
        for (int r = 0; r < RPT_D; ++r)
            #pragma unroll
            for (int i = 0; i < NE; ++i) ad[r][i] = 0.0f;

        for (int kb = lane; kb < nsb; kb += 8) {
            const int ib = kb & 7;
            const size_t boff = (size_t)(kb >> 3) * 50;
            uint32_t q4[RPT_D], bias[RPT_D];
            uint16_t h[RPT_D];
            float ds[RPT_D];
            #pragma unroll
            for (int r = 0; r < RPT_D; ++r) {
                const uint8_t* b = dbase + (size_t)(base_row + r) * rb + boff;
                q4[r] = ld2_u32_as1(b + 2 + 4 * ib);
                h[r] = gld_as1((const uint16_t*)(b + 34 + 2 * ib));
                const uint16_t d16 = gld_as1((const uint16_t*)b);
                bias[r] = iq1_bias(h[r] & 0x8000u);
                const int s = 2 * (int)((h[r] >> 12) & 7u) + 1;
                ds[r] = (__half2float(__ushort_as_half(d16)) * 0.125f) * (float)s;
            }
            int isum[RPT_D][NE];
            #pragma unroll
            for (int r = 0; r < RPT_D; ++r)
                #pragma unroll
                for (int i = 0; i < NE; ++i) isum[r][i] = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int w0[RPT_D], w1[RPT_D];
                #pragma unroll
                for (int r = 0; r < RPT_D; ++r) {
                    const uint32_t idx = ((q4[r] >> (8 * j)) & 255u) | (((h[r] >> (3 * j)) & 7u) << 8);
                    const uint32_t g = gld_as1(tp + idx);
                    w0[r] = iq1c(g << 3, bias[r]);
                    w1[r] = iq1c(g >> 1, bias[r]);
                }
                #pragma unroll
                for (int i = 0; i < NE; ++i) {
                    const int2 hv = gld_as1((const int2*)a.hq + ((size_t)es[i] * nsb + kb) * 4 + j);
                    #pragma unroll
                    for (int r = 0; r < RPT_D; ++r)
                        isum[r][i] = sdot4_rn(w1[r], hv.y, sdot4_rn(w0[r], hv.x, isum[r][i]));
                }
            }
            #pragma unroll
            for (int i = 0; i < NE; ++i) {
                const float dh = gld_as1(a.hd + (size_t)es[i] * nsb + kb);
                #pragma unroll
                for (int r = 0; r < RPT_D; ++r) {
                    if constexpr (FAST_DS) ad[r][i] = fma_no_contract(dh * ds[r], (float)isum[r][i], ad[r][i]);
                    else ad[r][i] = fma_no_contract(dh, fmul_no_fma(ds[r], (float)isum[r][i]), ad[r][i]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < RPT_D; ++r)
            #pragma unroll
            for (int i = 0; i < NE; ++i) {
                const float v = lanes_sum<4>(ad[r][i]);
                if (!lane) a.part[(size_t)es[i] * 5120 + base_row + r] = v;
            }
    }
}

template<bool FAST_DS>
__global__ void __launch_bounds__(128) pool_dn_v3(Args a, int groups) {
    const int lane32 = threadIdx.x & 31;
    const int base_row = (((int)blockIdx.x * 4 + (int)(threadIdx.x >> 5)) * 4 + (lane32 >> 3)) * 4;
    if (base_row >= 5120) return;
    const int live = a.grp_ptr ? min(*a.n_groups, groups) : groups;
    for (int id = blockIdx.y; id < live; id += gridDim.y) {
        const uint8_t* blob; int l, h;
        if (!group(a, id, blob, l, h)) continue;
        for (; l + 6 <= h; l += 6) rows_dn_v3<6, 4, FAST_DS>(a, blob, l, l + 6, base_row);
        switch (h - l) {
            case 5: rows_dn_v3<5, 4, FAST_DS>(a, blob, l, h, base_row); break;
            case 4: rows_dn_v3<4, 4, FAST_DS>(a, blob, l, h, base_row); break;
            case 3: rows_dn_v3<3, 4, FAST_DS>(a, blob, l, h, base_row); break;
            case 2: rows_dn_v3<2, 4, FAST_DS>(a, blob, l, h, base_row); break;
            case 1: rows_dn_v3<1, 4, FAST_DS>(a, blob, l, h, base_row); break;
        }
    }
}

// --- 2. IQ1_S GATE_UP v3: STREAM_G + hoisted bias/ds (146 VGPRs vs 247!) ---
template<int NE, int RPT_G, bool FAST_DS>
__device__ __forceinline__ void rows_gu_v3(const Args &a, const uint8_t *blob, int m0, int m1, int base_row) {
    constexpr int nsb = 160;
    constexpr size_t rb = 20 * 50;
    const int lane = threadIdx.x & 31;
    const uint8_t* gbase = blob + a.tr[0];
    const uint8_t* ubase = blob + a.tr[1];
    const uint32_t* tp = (const uint32_t*)iq1s_grid_gpu;
    for (int mm = m0; mm < m1; mm += NE) {
        int es[NE], xr[NE];
        #pragma unroll
        for (int i = 0; i < NE; ++i) {
            es[i] = a.grp_ptr ? a.grp_ent[mm + i] : mm + i;
            xr[i] = a.grp_ptr ? (es[i] >> 3) : 0;
        }
        float ag[RPT_G][NE], au[RPT_G][NE];
        #pragma unroll
        for (int r = 0; r < RPT_G; ++r)
            #pragma unroll
            for (int i = 0; i < NE; ++i) ag[r][i] = au[r][i] = 0.0f;
        for (int kb = lane; kb < nsb; kb += 32) {
            const int ib = kb & 7;
            const size_t boff = (size_t)(kb >> 3) * 50;
            uint32_t qg[RPT_G], qu[RPT_G], bg_b[RPT_G], bu_b[RPT_G];
            uint16_t hg[RPT_G], hu[RPT_G];
            float dsg[RPT_G], dsu[RPT_G];
            #pragma unroll
            for (int r = 0; r < RPT_G; ++r) {
                const uint8_t* bg = gbase + (size_t)(base_row + r) * rb + boff;
                const uint8_t* bu = ubase + (size_t)(base_row + r) * rb + boff;
                qg[r] = ld2_u32_as1(bg + 2 + 4 * ib); hg[r] = gld_as1((const uint16_t*)(bg + 34 + 2 * ib));
                qu[r] = ld2_u32_as1(bu + 2 + 4 * ib); hu[r] = gld_as1((const uint16_t*)(bu + 34 + 2 * ib));
                bg_b[r] = iq1_bias(hg[r] & 0x8000u); bu_b[r] = iq1_bias(hu[r] & 0x8000u);
                dsg[r] = (__half2float(__ushort_as_half(gld_as1((const uint16_t*)bg))) * 0.125f) * (float)(2 * int((hg[r] >> 12) & 7u) + 1);
                dsu[r] = (__half2float(__ushort_as_half(gld_as1((const uint16_t*)bu))) * 0.125f) * (float)(2 * int((hu[r] >> 12) & 7u) + 1);
            }
            int ig[RPT_G][NE], iu[RPT_G][NE];
            #pragma unroll
            for (int r = 0; r < RPT_G; ++r)
                #pragma unroll
                for (int i = 0; i < NE; ++i) ig[r][i] = iu[r][i] = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int gw0[RPT_G], gw1[RPT_G], uw0[RPT_G], uw1[RPT_G];
                #pragma unroll
                for (int r = 0; r < RPT_G; ++r) {
                    const uint32_t g = gld_as1(tp + (((qg[r] >> (8 * j)) & 255u) | (((hg[r] >> (3 * j)) & 7u) << 8)));
                    const uint32_t u = gld_as1(tp + (((qu[r] >> (8 * j)) & 255u) | (((hu[r] >> (3 * j)) & 7u) << 8)));
                    gw0[r] = iq1c(g << 3, bg_b[r]); gw1[r] = iq1c(g >> 1, bg_b[r]);
                    uw0[r] = iq1c(u << 3, bu_b[r]); uw1[r] = iq1c(u >> 1, bu_b[r]);
                }
                #pragma unroll
                for (int i = 0; i < NE; ++i) {
                    const int2 xv = gld_as1((const int2*)a.xq + ((size_t)xr[i] * nsb + kb) * 4 + j);
                    #pragma unroll
                    for (int r = 0; r < RPT_G; ++r) {
                        ig[r][i] = sdot4_rn(gw1[r], xv.y, sdot4_rn(gw0[r], xv.x, ig[r][i]));
                        iu[r][i] = sdot4_rn(uw1[r], xv.y, sdot4_rn(uw0[r], xv.x, iu[r][i]));
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < NE; ++i) {
                const float dx = gld_as1(a.xd + (size_t)xr[i] * nsb + kb);
                #pragma unroll
                for (int r = 0; r < RPT_G; ++r) {
                    if constexpr (FAST_DS) {
                        ag[r][i] = fma_no_contract(dx * dsg[r], (float)ig[r][i], ag[r][i]);
                        au[r][i] = fma_no_contract(dx * dsu[r], (float)iu[r][i], au[r][i]);
                    } else {
                        ag[r][i] = fma_no_contract(dx, fmul_no_fma(dsg[r], (float)ig[r][i]), ag[r][i]);
                        au[r][i] = fma_no_contract(dx, fmul_no_fma(dsu[r], (float)iu[r][i]), au[r][i]);
                    }
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < RPT_G; ++r)
            #pragma unroll
            for (int i = 0; i < NE; ++i) {
                const float gv = lanes_sum<1>(ag[r][i]), uv = lanes_sum<1>(au[r][i]);
                if (!lane) a.h[(size_t)es[i] * 2304 + base_row + r] = act_out<0>(gv, uv, a.limit, a.pexp);
            }
    }
}

__global__ void __launch_bounds__(128) pool_gu_v3(Args a, int groups) {
    const int base_row = ((int)blockIdx.x * 4 + (int)(threadIdx.x >> 5)) * 2;
    if (base_row >= 2304) return;
    const int live = a.grp_ptr ? min(*a.n_groups, groups) : groups;
    for (int id = blockIdx.y; id < live; id += gridDim.y) {
        const uint8_t* blob; int l, h;
        if (!group(a, id, blob, l, h)) continue;
        for (; l + 6 <= h; l += 6) rows_gu_v3<6, 2, true>(a, blob, l, l + 6, base_row);
        switch (h - l) {
            case 5: rows_gu_v3<5, 2, true>(a, blob, l, h, base_row); break;
            case 4: rows_gu_v3<4, 2, true>(a, blob, l, h, base_row); break;
            case 3: rows_gu_v3<3, 2, true>(a, blob, l, h, base_row); break;
            case 2: rows_gu_v3<2, 2, true>(a, blob, l, h, base_row); break;
            case 1: rows_gu_v3<1, 2, true>(a, blob, l, h, base_row); break;
        }
    }
}

// --- 3. IQ2_XXS DOWN v3: STREAM_J + hoisted ds, no-LDS (default) & 2 KiB LDS option ---
template<int LANES, int RPT, int M, bool LDS_GRID>
__device__ __forceinline__ void xxs_dn_v3_core(const Args& a, const uint8_t* blob, int first, int end, int base_row, const uint2* __restrict__ gp) {
    constexpr int D = 5120, S = 72;
    const int lane = threadIdx.x & (LANES - 1);
    const uint8_t* dbase = blob + a.tr[2];
    for (int m = first; m < end; m += M) {
        int e[M];
        #pragma unroll
        for (int i = 0; i < M; ++i) e[i] = a.grp_ent ? a.grp_ent[m + i] : m + i;
        float acc[RPT][M];
        #pragma unroll
        for (int r = 0; r < RPT; ++r)
            #pragma unroll
            for (int i = 0; i < M; ++i) acc[r][i] = 0.0f;
        for (int k = lane; k < S; k += LANES) {
            const size_t sb_off = 66 * (k >> 3) + 2 + 8 * (k & 7);
            const size_t d_off = 66 * (k >> 3);
            uint32_t idx_r[RPT], sign_r[RPT];
            float ds[RPT];
            #pragma unroll
            for (int r = 0; r < RPT; ++r) {
                const uint8_t* rowp = dbase + (size_t)(base_row + r) * 594;
                const uint8_t* p = rowp + sb_off;
                idx_r[r] = ld2_u32_as1(p);
                sign_r[r] = ld2_u32_as1(p + 4);
                const uint16_t d16 = gld_as1((const uint16_t*)(rowp + d_off));
                ds[r] = (__half2float(__ushort_as_half(d16)) * 0.125f) * (float)(2 * int(sign_r[r] >> 28) + 1);
            }
            int isum[RPT][M];
            #pragma unroll
            for (int r = 0; r < RPT; ++r)
                #pragma unroll
                for (int i = 0; i < M; ++i) isum[r][i] = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t q0[RPT], q1[RPT];
                #pragma unroll
                for (int r = 0; r < RPT; ++r) {
                    const unsigned v = (idx_r[r] >> (8 * j)) & 255u;
                    const unsigned s = (sign_r[r] >> (7 * j)) & 127u;
                    const uint2 pair = LDS_GRID ? gp[v] : gld_as1(gp + v);
                    q0[r] = (uint32_t)sgn4(pair.x, s);
                    q1[r] = (uint32_t)sgn4(pair.y, ksigns8(s) >> 4);
                }
                #pragma unroll
                for (int i = 0; i < M; ++i) {
                    const int pos = e[i] * S + k;
                    const int2 xv = gld_as1((const int2*)a.hq + 4 * pos + j);
                    #pragma unroll
                    for (int r = 0; r < RPT; ++r)
                        isum[r][i] = sdot4_rn((int)q1[r], xv.y, sdot4_rn((int)q0[r], xv.x, isum[r][i]));
                }
            }
            #pragma unroll
            for (int i = 0; i < M; ++i) {
                const float dh = gld_as1(a.hd + e[i] * S + k);
                #pragma unroll
                for (int r = 0; r < RPT; ++r)
                    acc[r][i] = fma_no_contract(dh * ds[r], (float)isum[r][i], acc[r][i]);
            }
        }
        #pragma unroll
        for (int r = 0; r < RPT; ++r)
            #pragma unroll
            for (int i = 0; i < M; ++i) {
                float sum = (LANES == 16) ? lanes_sum<2>(acc[r][i]) : lanes_sum<4>(acc[r][i]);
                if (!lane) a.part[(size_t)e[i] * D + base_row + r] = sum;
            }
    }
}

template<bool LDS_GRID, int BT>
__global__ void __launch_bounds__(BT) xxs_dn_v3(Args a, int groups) {
    __shared__ uint2 sgrid[LDS_GRID ? 256 : 1];
    if constexpr (LDS_GRID) {
        for (int i = threadIdx.x; i < 256; i += BT) sgrid[i] = gld_as1((const uint2*)iq2xxs_grid + i);
        __syncthreads();
    }
    const uint2* gp = LDS_GRID ? sgrid : (const uint2*)iq2xxs_grid;
    const int base_row = (((int)blockIdx.x * (BT / 32) + (int)(threadIdx.x >> 5)) * 4 + ((threadIdx.x & 31) >> 3)) * 4;
    if (base_row >= 5120) return;
    const int live = a.grp_ptr ? min(*a.n_groups, groups) : groups;
    for (int id = blockIdx.y; id < live; id += gridDim.y) {
        const uint8_t* w; int l, h;
        if (!group(a, id, w, l, h)) continue;
        for (; l + 6 <= h; l += 6) xxs_dn_v3_core<8, 4, 6, LDS_GRID>(a, w, l, l + 6, base_row, gp);
        switch (h - l) {
            case 5: xxs_dn_v3_core<8, 4, 5, LDS_GRID>(a, w, l, h, base_row, gp); break;
            case 4: xxs_dn_v3_core<8, 4, 4, LDS_GRID>(a, w, l, h, base_row, gp); break;
            case 3: xxs_dn_v3_core<8, 4, 3, LDS_GRID>(a, w, l, h, base_row, gp); break;
            case 2: xxs_dn_v3_core<8, 4, 2, LDS_GRID>(a, w, l, h, base_row, gp); break;
            case 1: xxs_dn_v3_core<8, 4, 1, LDS_GRID>(a, w, l, h, base_row, gp); break;
        }
    }
}

// --- 4. IQ2_XXS GATE_UP v3: STREAM_J + hoisted ds, no-LDS ---
template<int RPT, int M>
__device__ __forceinline__ void xxs_gu_v3_core(const Args& a, const uint8_t* blob, int first, int end, int base_row) {
    constexpr int S = 160;
    constexpr size_t rb = 20 * 66;
    const int lane = threadIdx.x & 31;
    const uint8_t* gbase = blob + a.tr[0];
    const uint8_t* ubase = blob + a.tr[1];
    const uint2* gp = (const uint2*)iq2xxs_grid;
    for (int m = first; m < end; m += M) {
        int es[M], xr[M];
        #pragma unroll
        for (int i = 0; i < M; ++i) {
            es[i] = a.grp_ent ? a.grp_ent[m + i] : m + i;
            xr[i] = a.grp_ptr ? (es[i] >> 3) : 0;
        }
        float ag[RPT][M], au[RPT][M];
        #pragma unroll
        for (int r = 0; r < RPT; ++r)
            #pragma unroll
            for (int i = 0; i < M; ++i) ag[r][i] = au[r][i] = 0.0f;
        for (int k = lane; k < S; k += 32) {
            const size_t sb_off = 66 * (k >> 3) + 2 + 8 * (k & 7);
            const size_t d_off = 66 * (k >> 3);
            uint32_t gi[RPT], gs[RPT], ui[RPT], us[RPT];
            float dsg[RPT], dsu[RPT];
            #pragma unroll
            for (int r = 0; r < RPT; ++r) {
                const uint8_t* gr = gbase + (size_t)(base_row + r) * rb;
                const uint8_t* ur = ubase + (size_t)(base_row + r) * rb;
                gi[r] = ld2_u32_as1(gr + sb_off); gs[r] = ld2_u32_as1(gr + sb_off + 4);
                ui[r] = ld2_u32_as1(ur + sb_off); us[r] = ld2_u32_as1(ur + sb_off + 4);
                dsg[r] = (__half2float(__ushort_as_half(gld_as1((const uint16_t*)(gr + d_off)))) * 0.125f) * (float)(2 * int(gs[r] >> 28) + 1);
                dsu[r] = (__half2float(__ushort_as_half(gld_as1((const uint16_t*)(ur + d_off)))) * 0.125f) * (float)(2 * int(us[r] >> 28) + 1);
            }
            int ig[RPT][M], iu[RPT][M];
            #pragma unroll
            for (int r = 0; r < RPT; ++r)
                #pragma unroll
                for (int i = 0; i < M; ++i) ig[r][i] = iu[r][i] = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t g0[RPT], g1[RPT], u0[RPT], u1[RPT];
                #pragma unroll
                for (int r = 0; r < RPT; ++r) {
                    const unsigned gv = (gi[r] >> (8 * j)) & 255u, gsg = (gs[r] >> (7 * j)) & 127u;
                    const unsigned uv = (ui[r] >> (8 * j)) & 255u, usg = (us[r] >> (7 * j)) & 127u;
                    const uint2 pg = gld_as1(gp + gv), pu = gld_as1(gp + uv);
                    g0[r] = (uint32_t)sgn4(pg.x, gsg); g1[r] = (uint32_t)sgn4(pg.y, ksigns8(gsg) >> 4);
                    u0[r] = (uint32_t)sgn4(pu.x, usg); u1[r] = (uint32_t)sgn4(pu.y, ksigns8(usg) >> 4);
                }
                #pragma unroll
                for (int i = 0; i < M; ++i) {
                    const int pos = xr[i] * S + k;
                    const int2 xv = gld_as1((const int2*)a.xq + 4 * pos + j);
                    #pragma unroll
                    for (int r = 0; r < RPT; ++r) {
                        ig[r][i] = sdot4_rn((int)g1[r], xv.y, sdot4_rn((int)g0[r], xv.x, ig[r][i]));
                        iu[r][i] = sdot4_rn((int)u1[r], xv.y, sdot4_rn((int)u0[r], xv.x, iu[r][i]));
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < M; ++i) {
                const float dx = gld_as1(a.xd + xr[i] * S + k);
                #pragma unroll
                for (int r = 0; r < RPT; ++r) {
                    ag[r][i] = fma_no_contract(dx * dsg[r], (float)ig[r][i], ag[r][i]);
                    au[r][i] = fma_no_contract(dx * dsu[r], (float)iu[r][i], au[r][i]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < RPT; ++r)
            #pragma unroll
            for (int i = 0; i < M; ++i) {
                const float gv = lanes_sum<1>(ag[r][i]), uv = lanes_sum<1>(au[r][i]);
                if (!lane) a.h[(size_t)es[i] * 2304 + base_row + r] = act_out<0>(gv, uv, a.limit, a.pexp);
            }
    }
}
__global__ void __launch_bounds__(128) xxs_gu_v3(Args a, int groups) {
    const int base_row = ((int)blockIdx.x * 4 + (int)(threadIdx.x >> 5)) * 2;
    if (base_row >= 2304) return;
    const int live = a.grp_ptr ? min(*a.n_groups, groups) : groups;
    for (int id = blockIdx.y; id < live; id += gridDim.y) {
        const uint8_t* w; int l, h;
        if (!group(a, id, w, l, h)) continue;
        for (; l + 6 <= h; l += 6) xxs_gu_v3_core<2, 6>(a, w, l, l + 6, base_row);
        switch (h - l) {
            case 5: xxs_gu_v3_core<2, 5>(a, w, l, h, base_row); break;
            case 4: xxs_gu_v3_core<2, 4>(a, w, l, h, base_row); break;
            case 3: xxs_gu_v3_core<2, 3>(a, w, l, h, base_row); break;
            case 2: xxs_gu_v3_core<2, 2>(a, w, l, h, base_row); break;
            case 1: xxs_gu_v3_core<2, 1>(a, w, l, h, base_row); break;
        }
    }
}

// Legacy xxs_down (for bitmask 1|2 rollback)
#include "signed_grid.inc"
template<int M,bool LUT>
__device__ __forceinline__ void xxs_rows(const Args& a,const uint8_t* blob,int first,int end) {
    constexpr int F=2304,D=5120,S=72;
    const int lane=threadIdx.x%16;
    const int row=blockIdx.x*8+threadIdx.x/16;
    const uint8_t *w=blob+a.tr[2]+row*594;
    for(int m=first;m<end;m+=M) {
        int n=min(M,end-m);
        int e[M];float acc[M]={};
        #pragma unroll
        for(int i=0;i<M;i++) e[i]=i<n?(a.grp_ent?a.grp_ent[m+i]:m+i):0;
        #pragma unroll 2
        for(int k=lane;k<S;k+=16) {
            const uint8_t *b=w+66*(k/8);
            const uint8_t *p=b+2+8*(k&7);
            unsigned idx=iq1s_rdna3::ld2_u32_as1(p),sign=iq1s_rdna3::ld2_u32_as1(p+4);
            Sub sub;
            sub.d=h2f(b)*0.125f;
            sub.s0=sub.s1=2*int(sign>>28)+1;
            #pragma unroll
            for(int j=0;j<4;j++) {
                unsigned v=(idx>>(8*j))&255, s=(sign>>(7*j))&127;
                if constexpr (LUT) {
                    const uint2 pair=iq1s_rdna3::gld_as1((const uint2*)signed_grid+(s*256+v));
                    sub.q[2*j]=pair.x;sub.q[2*j+1]=pair.y;
                } else {
                    const uint2 pair=iq1s_rdna3::gld_as1((const uint2*)iq2xxs_grid+v);
                    sub.q[2*j]=sgn4(pair.x,s);sub.q[2*j+1]=sgn4(pair.y,ksigns8(s)>>4);
                }
            }
            #pragma unroll
            for(int i=0;i<M;i++) if(i<n) {
                const int pos=e[i]*S+k;
                const int4* x=(const int4*)a.hq+2*pos;
                acc[i]=fma_no_contract(iq1s_rdna3::gld_as1(a.hd+pos),sub_dot<kIQ2_XXS,kMinDN>(sub,iq1s_rdna3::gld_as1(x),iq1s_rdna3::gld_as1(x+1)),acc[i]);
            }
        }
        #pragma unroll
        for(int i=0;i<M;i++) if(i<n) {
            float sum=lanes_sum<2>(acc[i]);
            if(!lane) a.part[e[i]*D+row]=sum;
        }
    }
}
template<bool LUT>
__global__ void __launch_bounds__(128) xxs_down(Args a,int groups) {
    const uint8_t* w;int l,h;
    if(!group(a,blockIdx.y,w,l,h))return;
    if(h-l==1) xxs_rows<1,LUT>(a,w,l,h);
    else if(h-l==2) xxs_rows<2,LUT>(a,w,l,h);
    else xxs_rows<5,LUT>(a,w,l,h);
}

// Unified STREAM_J/STREAM_G zero-LDS kernels for IQ1_M (29), IQ2_S (22), IQ2_XS (17)!
// Covers the remaining 11.4% of DeepSeek-V4.1-Flash experts -> 100.0% custom RDNA3 coverage.

template<int QT, int LANES, int RPT, int M>
__device__ __forceinline__ void rem_dn_core(const Args& a, const uint8_t* blob, int first, int end, int base_row) {
    constexpr int D = 5120, S = 72;
    constexpr size_t B = (QT == kIQ1_M) ? 56 : (QT == kIQ2_S) ? 82 : 74;
    constexpr size_t RB = 9 * B;
    const int lane = threadIdx.x & (LANES - 1);
    const uint8_t* dbase = blob + a.tr[2];
    const uint32_t* t1 = (const uint32_t*)iq1s_grid_gpu;
    const uint2* t2s = (const uint2*)iq2s_grid;
    const uint2* t2x = (const uint2*)iq2xs_grid;
    for (int m = first; m < end; m += M) {
        int e[M];
        #pragma unroll
        for (int i = 0; i < M; ++i) e[i] = a.grp_ent ? a.grp_ent[m + i] : m + i;
        float acc[RPT][M];
        #pragma unroll
        for (int r = 0; r < RPT; ++r)
            #pragma unroll
            for (int i = 0; i < M; ++i) acc[r][i] = 0.0f;

        for (int k = lane; k < S; k += LANES) {
            const int ib = k & 7;
            const size_t boff = (size_t)(k >> 3) * B;
            uint32_t w_i[RPT], w_sg[RPT], w_h[RPT];
            uint32_t w_lo[RPT], w_hi[RPT]; // for IQ2_XS 4x uint16
            float ds0[RPT], ds1[RPT];
            #pragma unroll
            for (int r = 0; r < RPT; ++r) {
                const uint8_t* b = dbase + (size_t)(base_row + r) * RB + boff;
                if constexpr (QT == kIQ1_M) {
                    w_i[r] = ld2_u32_as1(b + 4 * ib);
                    w_h[r] = gld_as1((const uint16_t*)(b + 32 + 2 * ib));
                    const uint32_t s01 = ld2_u32_as1(b + 48);
                    const uint32_t s23 = ld2_u32_as1(b + 52);
                    int s0, s1; iq1m_scales(s01, s23, ib, s0, s1);
                    const float d = iq1m_d(s01, s23) * 0.125f;
                    ds0[r] = d * (float)s0; ds1[r] = d * (float)s1;
                } else if constexpr (QT == kIQ2_S) {
                    w_i[r] = ld2_u32_as1(b + 2 + 4 * ib);
                    w_sg[r] = ld2_u32_as1(b + 34 + 4 * ib);
                    w_h[r] = gld_as1(b + 66 + ib);
                    const uint32_t sc = gld_as1(b + 74 + ib);
                    const float d = __half2float(__ushort_as_half(gld_as1((const uint16_t*)b))) * 0.125f;
                    ds0[r] = d * (float)(2 * int(sc & 15) + 1);
                    ds1[r] = d * (float)(2 * int(sc >> 4) + 1);
                } else { // kIQ2_XS
                    const uint8_t* q = b + 2 + 8 * ib;
                    w_lo[r] = ld2_u32_as1(q);
                    w_hi[r] = ld2_u32_as1(q + 4);
                    const uint32_t sc = gld_as1(b + 66 + ib);
                    const float d = __half2float(__ushort_as_half(gld_as1((const uint16_t*)b))) * 0.125f;
                    ds0[r] = d * (float)(2 * int(sc & 15) + 1);
                    ds1[r] = d * (float)(2 * int(sc >> 4) + 1);
                }
            }
            int ilo[RPT][M], ihi[RPT][M];
            #pragma unroll
            for (int r = 0; r < RPT; ++r)
                #pragma unroll
                for (int i = 0; i < M; ++i) ilo[r][i] = ihi[r][i] = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int q0[RPT], q1[RPT];
                #pragma unroll
                for (int r = 0; r < RPT; ++r) {
                    if constexpr (QT == kIQ1_M) {
                        const uint32_t g = gld_as1(t1 + (((w_i[r] >> (8 * j)) & 255u) | (((w_h[r] >> (4 * j)) & 7u) << 8)));
                        const uint32_t bias = iq1_bias((w_h[r] >> (4 * j + 3)) & 1u);
                        q0[r] = iq1c(g << 3, bias);
                        q1[r] = iq1c(g >> 1, bias);
                    } else if constexpr (QT == kIQ2_S) {
                        const uint32_t idx = ((w_i[r] >> (8 * j)) & 255u) | ((w_h[r] << (8 - 2 * j)) & 0x300u);
                        const uint2 pair = gld_as1(t2s + idx);
                        const uint32_t sg = w_sg[r] >> (8 * j);
                        q0[r] = sgn4(pair.x, sg);
                        q1[r] = sgn4(pair.y, sg >> 4);
                    } else {
                        const uint32_t packed = (j < 2) ? (w_lo[r] >> (16 * j)) : (w_hi[r] >> (16 * (j - 2)));
                        const uint32_t v = packed & 0xFFFFu;
                        const uint2 pair = gld_as1(t2x + (v & 511u));
                        const uint32_t sg = ksigns8(v >> 9);
                        q0[r] = sgn4(pair.x, sg);
                        q1[r] = sgn4(pair.y, sg >> 4);
                    }
                }
                #pragma unroll
                for (int i = 0; i < M; ++i) {
                    const int pos = e[i] * S + k;
                    const int2 xv = gld_as1((const int2*)a.hq + 4 * pos + j);
                    #pragma unroll
                    for (int r = 0; r < RPT; ++r) {
                        if (j < 2) ilo[r][i] = sdot4_rn(q1[r], xv.y, sdot4_rn(q0[r], xv.x, ilo[r][i]));
                        else       ihi[r][i] = sdot4_rn(q1[r], xv.y, sdot4_rn(q0[r], xv.x, ihi[r][i]));
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < M; ++i) {
                const float dh = gld_as1(a.hd + e[i] * S + k);
                #pragma unroll
                for (int r = 0; r < RPT; ++r)
                    acc[r][i] = fma_no_contract(dh, fma_no_contract(ds0[r], (float)ilo[r][i], ds1[r] * (float)ihi[r][i]), acc[r][i]);
            }
        }
        #pragma unroll
        for (int r = 0; r < RPT; ++r)
            #pragma unroll
            for (int i = 0; i < M; ++i) {
                float sum = (LANES == 16) ? lanes_sum<2>(acc[r][i]) : lanes_sum<4>(acc[r][i]);
                if (!lane) a.part[(size_t)e[i] * D + base_row + r] = sum;
            }
    }
}

template<int QT, int RPT>
__global__ void __launch_bounds__(128) k_rem_dn(Args a, int groups) {
    const int base_row = (((int)blockIdx.x * 4 + (int)(threadIdx.x >> 5)) * 4 + ((threadIdx.x & 31) >> 3)) * RPT;
    if (base_row >= 5120) return;
    const int live = a.grp_ptr ? min(*a.n_groups, groups) : groups;
    for (int id = blockIdx.y; id < live; id += gridDim.y) {
        const uint8_t* w; int l, h;
        if (!group(a, id, w, l, h)) continue;
        for (; l + 6 <= h; l += 6) rem_dn_core<QT, 8, RPT, 6>(a, w, l, l + 6, base_row);
        switch (h - l) {
            case 5: rem_dn_core<QT, 8, RPT, 5>(a, w, l, h, base_row); break;
            case 4: rem_dn_core<QT, 8, RPT, 4>(a, w, l, h, base_row); break;
            case 3: rem_dn_core<QT, 8, RPT, 3>(a, w, l, h, base_row); break;
            case 2: rem_dn_core<QT, 8, RPT, 2>(a, w, l, h, base_row); break;
            case 1: rem_dn_core<QT, 8, RPT, 1>(a, w, l, h, base_row); break;
        }
    }
}

// ================================= GATE_UP (K=5120 -> F=2304, S=160)
template<int QT, int RPT, int M>
__device__ __forceinline__ void rem_gu_core(const Args& a, const uint8_t* blob, int first, int end, int base_row) {
    constexpr int S = 160;
    constexpr size_t B = (QT == kIQ1_M) ? 56 : (QT == kIQ2_S) ? 82 : 74;
    constexpr size_t RB = 20 * B;
    const int lane = threadIdx.x & 31;
    const uint8_t* gbase = blob + a.tr[0];
    const uint8_t* ubase = blob + a.tr[1];
    const uint32_t* t1 = (const uint32_t*)iq1s_grid_gpu;
    const uint2* t2s = (const uint2*)iq2s_grid;
    const uint2* t2x = (const uint2*)iq2xs_grid;
    for (int m = first; m < end; m += M) {
        int es[M], xr[M];
        #pragma unroll
        for (int i = 0; i < M; ++i) {
            es[i] = a.grp_ent ? a.grp_ent[m + i] : m + i;
            xr[i] = a.grp_ptr ? (es[i] >> 3) : 0;
        }
        float ag[RPT][M], au[RPT][M];
        #pragma unroll
        for (int r = 0; r < RPT; ++r)
            #pragma unroll
            for (int i = 0; i < M; ++i) ag[r][i] = au[r][i] = 0.0f;

        for (int k = lane; k < S; k += 32) {
            const int ib = k & 7;
            const size_t boff = (size_t)(k >> 3) * B;
            uint32_t gi[RPT], gsg[RPT], gh[RPT], glo[RPT], ghi[RPT];
            uint32_t ui[RPT], usg[RPT], uh[RPT], ulo[RPT], uhi[RPT];
            float gds0[RPT], gds1[RPT], uds0[RPT], uds1[RPT];
            #pragma unroll
            for (int r = 0; r < RPT; ++r) {
                const uint8_t* bg = gbase + (size_t)(base_row + r) * RB + boff;
                const uint8_t* bu = ubase + (size_t)(base_row + r) * RB + boff;
                if constexpr (QT == kIQ1_M) {
                    gi[r] = ld2_u32_as1(bg + 4 * ib); gh[r] = gld_as1((const uint16_t*)(bg + 32 + 2 * ib));
                    const uint32_t s01 = ld2_u32_as1(bg + 48), s23 = ld2_u32_as1(bg + 52);
                    int s0, s1; iq1m_scales(s01, s23, ib, s0, s1); float d = iq1m_d(s01, s23) * 0.125f;
                    gds0[r] = d * (float)s0; gds1[r] = d * (float)s1;
                    ui[r] = ld2_u32_as1(bu + 4 * ib); uh[r] = gld_as1((const uint16_t*)(bu + 32 + 2 * ib));
                    const uint32_t u01 = ld2_u32_as1(bu + 48), u23 = ld2_u32_as1(bu + 52);
                    iq1m_scales(u01, u23, ib, s0, s1); d = iq1m_d(u01, u23) * 0.125f;
                    uds0[r] = d * (float)s0; uds1[r] = d * (float)s1;
                } else if constexpr (QT == kIQ2_S) {
                    gi[r] = ld2_u32_as1(bg + 2 + 4 * ib); gsg[r] = ld2_u32_as1(bg + 34 + 4 * ib); gh[r] = gld_as1(bg + 66 + ib);
                    uint32_t sc = gld_as1(bg + 74 + ib); float d = __half2float(__ushort_as_half(gld_as1((const uint16_t*)bg))) * 0.125f;
                    gds0[r] = d * (float)(2 * int(sc & 15) + 1); gds1[r] = d * (float)(2 * int(sc >> 4) + 1);
                    ui[r] = ld2_u32_as1(bu + 2 + 4 * ib); usg[r] = ld2_u32_as1(bu + 34 + 4 * ib); uh[r] = gld_as1(bu + 66 + ib);
                    sc = gld_as1(bu + 74 + ib); d = __half2float(__ushort_as_half(gld_as1((const uint16_t*)bu))) * 0.125f;
                    uds0[r] = d * (float)(2 * int(sc & 15) + 1); uds1[r] = d * (float)(2 * int(sc >> 4) + 1);
                } else {
                    glo[r] = ld2_u32_as1(bg + 2 + 8 * ib); ghi[r] = ld2_u32_as1(bg + 6 + 8 * ib);
                    uint32_t sc = gld_as1(bg + 66 + ib); float d = __half2float(__ushort_as_half(gld_as1((const uint16_t*)bg))) * 0.125f;
                    gds0[r] = d * (float)(2 * int(sc & 15) + 1); gds1[r] = d * (float)(2 * int(sc >> 4) + 1);
                    ulo[r] = ld2_u32_as1(bu + 2 + 8 * ib); uhi[r] = ld2_u32_as1(bu + 6 + 8 * ib);
                    sc = gld_as1(bu + 66 + ib); d = __half2float(__ushort_as_half(gld_as1((const uint16_t*)bu))) * 0.125f;
                    uds0[r] = d * (float)(2 * int(sc & 15) + 1); uds1[r] = d * (float)(2 * int(sc >> 4) + 1);
                }
            }
            int glo_i[RPT][M], ghi_i[RPT][M], ulo_i[RPT][M], uhi_i[RPT][M];
            #pragma unroll
            for (int r = 0; r < RPT; ++r)
                #pragma unroll
                for (int i = 0; i < M; ++i) glo_i[r][i] = ghi_i[r][i] = ulo_i[r][i] = uhi_i[r][i] = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int gw0[RPT], gw1[RPT], uw0[RPT], uw1[RPT];
                #pragma unroll
                for (int r = 0; r < RPT; ++r) {
                    if constexpr (QT == kIQ1_M) {
                        const uint32_t g = gld_as1(t1 + (((gi[r] >> (8 * j)) & 255u) | (((gh[r] >> (4 * j)) & 7u) << 8)));
                        const uint32_t gb = iq1_bias((gh[r] >> (4 * j + 3)) & 1u);
                        gw0[r] = iq1c(g << 3, gb); gw1[r] = iq1c(g >> 1, gb);
                        const uint32_t u = gld_as1(t1 + (((ui[r] >> (8 * j)) & 255u) | (((uh[r] >> (4 * j)) & 7u) << 8)));
                        const uint32_t ub = iq1_bias((uh[r] >> (4 * j + 3)) & 1u);
                        uw0[r] = iq1c(u << 3, ub); uw1[r] = iq1c(u >> 1, ub);
                    } else if constexpr (QT == kIQ2_S) {
                        const uint2 pg = gld_as1(t2s + (((gi[r] >> (8 * j)) & 255u) | ((gh[r] << (8 - 2 * j)) & 0x300u)));
                        const uint32_t sg = gsg[r] >> (8 * j);
                        gw0[r] = sgn4(pg.x, sg); gw1[r] = sgn4(pg.y, sg >> 4);
                        const uint2 pu = gld_as1(t2s + (((ui[r] >> (8 * j)) & 255u) | ((uh[r] << (8 - 2 * j)) & 0x300u)));
                        const uint32_t su = usg[r] >> (8 * j);
                        uw0[r] = sgn4(pu.x, su); uw1[r] = sgn4(pu.y, su >> 4);
                    } else {
                        const uint32_t gv = ((j < 2) ? (glo[r] >> (16 * j)) : (ghi[r] >> (16 * (j - 2)))) & 0xFFFFu;
                        const uint2 pg = gld_as1(t2x + (gv & 511u)); const uint32_t sg = ksigns8(gv >> 9);
                        gw0[r] = sgn4(pg.x, sg); gw1[r] = sgn4(pg.y, sg >> 4);
                        const uint32_t uv = ((j < 2) ? (ulo[r] >> (16 * j)) : (uhi[r] >> (16 * (j - 2)))) & 0xFFFFu;
                        const uint2 pu = gld_as1(t2x + (uv & 511u)); const uint32_t su = ksigns8(uv >> 9);
                        uw0[r] = sgn4(pu.x, su); uw1[r] = sgn4(pu.y, su >> 4);
                    }
                }
                #pragma unroll
                for (int i = 0; i < M; ++i) {
                    const int pos = xr[i] * S + k;
                    const int2 xv = gld_as1((const int2*)a.xq + 4 * pos + j);
                    #pragma unroll
                    for (int r = 0; r < RPT; ++r) {
                        if (j < 2) {
                            glo_i[r][i] = sdot4_rn(gw1[r], xv.y, sdot4_rn(gw0[r], xv.x, glo_i[r][i]));
                            ulo_i[r][i] = sdot4_rn(uw1[r], xv.y, sdot4_rn(uw0[r], xv.x, ulo_i[r][i]));
                        } else {
                            ghi_i[r][i] = sdot4_rn(gw1[r], xv.y, sdot4_rn(gw0[r], xv.x, ghi_i[r][i]));
                            uhi_i[r][i] = sdot4_rn(uw1[r], xv.y, sdot4_rn(uw0[r], xv.x, uhi_i[r][i]));
                        }
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < M; ++i) {
                const float dx = gld_as1(a.xd + xr[i] * S + k);
                #pragma unroll
                for (int r = 0; r < RPT; ++r) {
                    ag[r][i] = fma_no_contract(dx, fma_no_contract(gds0[r], (float)glo_i[r][i], gds1[r] * (float)ghi_i[r][i]), ag[r][i]);
                    au[r][i] = fma_no_contract(dx, fma_no_contract(uds0[r], (float)ulo_i[r][i], uds1[r] * (float)uhi_i[r][i]), au[r][i]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < RPT; ++r)
            #pragma unroll
            for (int i = 0; i < M; ++i) {
                const float gv = lanes_sum<1>(ag[r][i]), uv = lanes_sum<1>(au[r][i]);
                if (!lane) a.h[(size_t)es[i] * 2304 + base_row + r] = act_out<0>(gv, uv, a.limit, a.pexp);
            }
    }
}

template<int QT, int RPT>
__global__ void __launch_bounds__(128) k_rem_gu(Args a, int groups) {
    const int base_row = ((int)blockIdx.x * 4 + (int)(threadIdx.x >> 5)) * RPT;
    if (base_row >= 2304) return;
    const int live = a.grp_ptr ? min(*a.n_groups, groups) : groups;
    for (int id = blockIdx.y; id < live; id += gridDim.y) {
        const uint8_t* w; int l, h;
        if (!group(a, id, w, l, h)) continue;
        for (; l + 6 <= h; l += 6) rem_gu_core<QT, RPT, 6>(a, w, l, l + 6, base_row);
        switch (h - l) {
            case 5: rem_gu_core<QT, RPT, 5>(a, w, l, h, base_row); break;
            case 4: rem_gu_core<QT, RPT, 4>(a, w, l, h, base_row); break;
            case 3: rem_gu_core<QT, RPT, 3>(a, w, l, h, base_row); break;
            case 2: rem_gu_core<QT, RPT, 2>(a, w, l, h, base_row); break;
            case 1: rem_gu_core<QT, RPT, 1>(a, w, l, h, base_row); break;
        }
    }
}




// --- 5. Q5_K DENSE GEMV (DS4_Q5K_U4=1): DIRECT __restrict__ ARGS (avoids 1280B Jobs struct SMEM/alias penalty!) ---
// Verified vs stock maya-ds4 (Q5kJobs): -17% to -32% across wq_b/sh_dn/sh_gu/wo_a on BOTH RX 7900 XT & RX 7800 XT!
using q5k_u4_a4 = uint32_t __attribute__((ext_vector_type(4), aligned(4)));
__device__ __forceinline__ int q5k_sdot4_uf(uint32_t a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
    return __builtin_amdgcn_sudot4(false, (int)a, true, b, c, false);
#else
    const uint8_t* pa = (const uint8_t*)&a; const int8_t* pb = (const int8_t*)&b;
    return c + pa[0]*pb[0] + pa[1]*pb[1] + pa[2]*pb[2] + pa[3]*pb[3];
#endif
}
__device__ __forceinline__ float q5k_sum8(float v) {
    v += __shfl_xor(v, 4, 8);
    v += __shfl_xor(v, 2, 8);
    v += __shfl_xor(v, 1, 8);
    return v;
}

template<int NC>
__global__ void __launch_bounds__(128) mv_q5k_lpr16_u4_1j(
        const uint8_t* __restrict__ w, size_t ld, int k, int n,
        const int8_t* __restrict__ xqp, const float* __restrict__ xdp,
        float* __restrict__ y, size_t ycs, const float* __restrict__ bias, float alpha) {
    const int tid = threadIdx.x, row = blockIdx.x * 8 + (tid >> 4);
    if (row >= n) return;
    const int l = tid & 15, nsb = k / 32;
    const uint8_t* wp = w + (size_t)row * ld;
    float acc[NC] = {};
    for (int kb = l; kb < nsb; kb += 16) {
        const uint8_t* blk = wp + (size_t)(kb >> 3) * 176;
        const int ib = kb & 7, sh = 4 * (ib & 1);
        const q5k_u4_a4* qsp = (const q5k_u4_a4*)(blk + 48 + 32 * (ib >> 1));
        const q5k_u4_a4* qhp = (const q5k_u4_a4*)(blk + 16);
        const q5k_u4_a4 qsa = qsp[0], qsb = qsp[1], qha = qhp[0], qhb = qhp[1];
        const uint32_t qs[8] = {qsa.x,qsa.y,qsa.z,qsa.w,qsb.x,qsb.y,qsb.z,qsb.w};
        const uint32_t qh[8] = {qha.x,qha.y,qha.z,qha.w,qhb.x,qhb.y,qhb.z,qhb.w};
        uint32_t qw[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) qw[t] = ((qs[t] >> sh) & 0x0f0f0f0fu) | (((qh[t] >> ib) & 0x01010101u) << 4);
        int sc, m; q4k_scale(blk + 4, ib, sc, m);
        const float ds = h2f(blk) * (float)sc, mn = h2f(blk + 2) * (float)m;
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int4* xp = (const int4*)(xqp + (size_t)c * k + (size_t)kb * 32);
            const int4 xa = xp[0], xb = xp[1];
            const int xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            int sd = 0, xs = 0;
            #pragma unroll
            for (int t = 0; t < 8; ++t) { sd = q5k_sdot4_uf(qw[t], xv[t], sd); xs = q5k_sdot4_uf(0x01010101u, xv[t], xs); }
            acc[c] = fmaf(xdp[(size_t)c * nsb + kb], ds * (float)sd - mn * (float)xs, acc[c]);
        }
    }
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        float v = acc[c]; v += __shfl_xor(v, 8, 16); v = q5k_sum8(v);
        if (!l) y[(size_t)c * ycs + row] = alpha * v + (bias ? bias[row] : 0.0f);
    }
}

template<int NC>
__global__ void __launch_bounds__(256) mv_q5k_lpr8_u4_1j(
        const uint8_t* __restrict__ w, size_t ld, int k, int n,
        const int8_t* __restrict__ xqp, const float* __restrict__ xdp,
        float* __restrict__ y, size_t ycs, const float* __restrict__ bias, float alpha) {
    const int tid = threadIdx.x, row = blockIdx.x * 32 + (tid >> 3);
    if (row >= n) return;
    const int l = tid & 7, nsb = k / 32;
    const uint8_t* wp = w + (size_t)row * ld;
    float acc[NC] = {};
    for (int kb = l; kb < nsb; kb += 8) {
        const uint8_t* blk = wp + (size_t)(kb >> 3) * 176;
        const int ib = kb & 7, sh = 4 * (ib & 1);
        const q5k_u4_a4* qsp = (const q5k_u4_a4*)(blk + 48 + 32 * (ib >> 1));
        const q5k_u4_a4* qhp = (const q5k_u4_a4*)(blk + 16);
        const q5k_u4_a4 qsa = qsp[0], qsb = qsp[1], qha = qhp[0], qhb = qhp[1];
        const uint32_t qs[8] = {qsa.x,qsa.y,qsa.z,qsa.w,qsb.x,qsb.y,qsb.z,qsb.w};
        const uint32_t qh[8] = {qha.x,qha.y,qha.z,qha.w,qhb.x,qhb.y,qhb.z,qhb.w};
        uint32_t qw[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) qw[t] = ((qs[t] >> sh) & 0x0f0f0f0fu) | (((qh[t] >> ib) & 0x01010101u) << 4);
        int sc, m; q4k_scale(blk + 4, ib, sc, m);
        const float ds = h2f(blk) * (float)sc, mn = h2f(blk + 2) * (float)m;
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int4* xp = (const int4*)(xqp + (size_t)c * k + (size_t)kb * 32);
            const int4 xa = xp[0], xb = xp[1];
            const int xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            int sd = 0, xs = 0;
            #pragma unroll
            for (int t = 0; t < 8; ++t) { sd = q5k_sdot4_uf(qw[t], xv[t], sd); xs = q5k_sdot4_uf(0x01010101u, xv[t], xs); }
            acc[c] = fmaf(xdp[(size_t)c * nsb + kb], ds * (float)sd - mn * (float)xs, acc[c]);
        }
    }
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        float v = q5k_sum8(acc[c]);
        if (!l) y[(size_t)c * ycs + row] = alpha * v + (bias ? bias[row] : 0.0f);
    }
}

template<int NC>
__global__ void __launch_bounds__(128) mv_q5k_rpt2_u4_1j(
        const uint8_t* __restrict__ w, size_t ld, int k, int n,
        const int8_t* __restrict__ xqp, const float* __restrict__ xdp,
        float* __restrict__ y, size_t ycs, const float* __restrict__ bias, float alpha) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, base = (blockIdx.x * 4 + warp) * 2;
    if (base >= n) return;
    const int nsb = k / 32;
    float a0[NC] = {}, a1[NC] = {};
    const uint8_t* w0 = w + (size_t)base * ld;
    const uint8_t* w1 = (base + 1 < n) ? w0 + ld : w0;
    for (int kb = lane; kb < nsb; kb += 32) {
        const int ib = kb & 7, sh = 4 * (ib & 1);
        const size_t boff = (size_t)(kb >> 3) * 176;
        const uint8_t *b0 = w0 + boff, *b1 = w1 + boff;
        const q5k_u4_a4* qs0p = (const q5k_u4_a4*)(b0 + 48 + 32*(ib>>1));
        const q5k_u4_a4* qh0p = (const q5k_u4_a4*)(b0 + 16);
        const q5k_u4_a4* qs1p = (const q5k_u4_a4*)(b1 + 48 + 32*(ib>>1));
        const q5k_u4_a4* qh1p = (const q5k_u4_a4*)(b1 + 16);
        const q5k_u4_a4 q0a=qs0p[0], q0b=qs0p[1], h0a=qh0p[0], h0b=qh0p[1];
        const q5k_u4_a4 q1a=qs1p[0], q1b=qs1p[1], h1a=qh1p[0], h1b=qh1p[1];
        const uint32_t qs0[8]={q0a.x,q0a.y,q0a.z,q0a.w,q0b.x,q0b.y,q0b.z,q0b.w};
        const uint32_t qh0[8]={h0a.x,h0a.y,h0a.z,h0a.w,h0b.x,h0b.y,h0b.z,h0b.w};
        const uint32_t qs1[8]={q1a.x,q1a.y,q1a.z,q1a.w,q1b.x,q1b.y,q1b.z,q1b.w};
        const uint32_t qh1[8]={h1a.x,h1a.y,h1a.z,h1a.w,h1b.x,h1b.y,h1b.z,h1b.w};
        uint32_t qw0[8], qw1[8];
        #pragma unroll
        for (int t=0;t<8;++t) {
            qw0[t]=((qs0[t]>>sh)&0x0f0f0f0fu)|(((qh0[t]>>ib)&0x01010101u)<<4);
            qw1[t]=((qs1[t]>>sh)&0x0f0f0f0fu)|(((qh1[t]>>ib)&0x01010101u)<<4);
        }
        int sc0,m0,sc1,m1; q4k_scale(b0+4,ib,sc0,m0); q4k_scale(b1+4,ib,sc1,m1);
        const float ds0=h2f(b0)*(float)sc0, mn0=h2f(b0+2)*(float)m0;
        const float ds1=h2f(b1)*(float)sc1, mn1=h2f(b1+2)*(float)m1;
        #pragma unroll
        for (int c=0;c<NC;++c) {
            const int4* xp = (const int4*)(xqp + (size_t)c*k + (size_t)kb*32);
            const int4 xa=xp[0], xb=xp[1];
            const int xv[8]={xa.x,xa.y,xa.z,xa.w,xb.x,xb.y,xb.z,xb.w};
            int sd0=0, sd1=0, xs=0;
            #pragma unroll
            for (int t=0;t<8;++t) { sd0=q5k_sdot4_uf(qw0[t],xv[t],sd0); sd1=q5k_sdot4_uf(qw1[t],xv[t],sd1); xs=q5k_sdot4_uf(0x01010101u,xv[t],xs); }
            const float d = xdp[(size_t)c*nsb+kb];
            a0[c] = fmaf(d, ds0*(float)sd0 - mn0*(float)xs, a0[c]);
            a1[c] = fmaf(d, ds1*(float)sd1 - mn1*(float)xs, a1[c]);
        }
    }
    #pragma unroll
    for (int c=0;c<NC;++c) {
        float v0=a0[c], v1=a1[c];
        v0+=__shfl_xor(v0,16,32); v0+=__shfl_xor(v0,8,32); v0=q5k_sum8(v0);
        v1+=__shfl_xor(v1,16,32); v1+=__shfl_xor(v1,8,32); v1=q5k_sum8(v1);
        if (!lane) {
            y[(size_t)c*ycs+base]=alpha*v0+(bias?bias[base]:0.0f);
            if(base+1<n) y[(size_t)c*ycs+base+1]=alpha*v1+(bias?bias[base+1]:0.0f);
        }
    }
}

}
extern "C" bool __real_DOWN(const Args&,int,int,cudaStream_t);
extern "C" bool __real_GATE(const Args&,int,int,cudaStream_t);
static int probe_mode(){
    static const int mode=getenv("DS4_X")?atoi(getenv("DS4_X")):0;
    return mode;
}
extern "C" bool __wrap_DOWN(const Args& a,int g,int n,cudaStream_t s) {
    const int mode = probe_mode();
    if (a.n_embd==5120 && a.n_ff==2304) {
        static const int pool=getenv("DS4_POOL")?atoi(getenv("DS4_POOL")):4;
        const int tiles=pool>0?std::min(pool,g):g;
        if (a.td==kIQ1_S) {
            if (mode & 64)   { pdl_launch(pool_dn_v3<true>,  dim3(80, tiles), 128, 0, s, a, g); return true; }
            if (mode & 1024) { pdl_launch(pool_dn_v3<false>, dim3(80, tiles), 128, 0, s, a, g); return true; }
            if (mode & 32)   { pdl_launch(pool_dn_v2,        dim3(80, tiles), 128, 0, s, a, g); return true; }
            if (mode & 16)   { pdl_launch(pool_dn,           dim3(320, tiles), 128, 0, s, a, g); return true; }
        } else if (a.td==kIQ2_XXS) {
            if ((mode & 2048) && n >= 6) { pdl_launch(xxs_dn_v3<true, 64>,   dim3(160, tiles), 64, 0, s, a, g); return true; }
            if (mode & 256)              { pdl_launch(xxs_dn_v3<false, 128>, dim3(80, tiles), 128, 0, s, a, g); return true; }
            if (mode & 3) {
                if (mode & 1) pdl_launch(xxs_down<true>,  dim3(640,g),128,0,s,a,g);
                else          pdl_launch(xxs_down<false>, dim3(640,g),128,0,s,a,g);
                return true;
            }
        } else if (a.td==kIQ1_M && (mode & 4096)) {
            pdl_launch(k_rem_dn<kIQ1_M, 4>, dim3(80, tiles), 128, 0, s, a, g); return true;
        } else if (a.td==kIQ2_S && (mode & 8192)) {
            pdl_launch(k_rem_dn<kIQ2_S, 4>, dim3(80, tiles), 128, 0, s, a, g); return true;
        } else if (a.td==kIQ2_XS && (mode & 16384)) {
            pdl_launch(k_rem_dn<kIQ2_XS, 4>, dim3(80, tiles), 128, 0, s, a, g); return true;
        }
    }
    if (n>6 && (mode&4) && iq1s_rdna3::try_launch_dn<6>(a,g,s)) return true;
    return __real_DOWN(a,g,n,s);
}
extern "C" bool __wrap_GATE(const Args& a,int g,int n,cudaStream_t s) {
    const int mode = probe_mode();
    if (a.n_embd==5120 && a.n_ff==2304 && a.act==kActSwiglu) {
        static const int pool=getenv("DS4_POOL")?atoi(getenv("DS4_POOL")):4;
        const int tiles=pool>0?std::min(pool,g):g;
        if (a.tg==kIQ1_S && a.tu==kIQ1_S) {
            if (mode & 128) { pdl_launch(pool_gu_v3, dim3(288, tiles), 128, 0, s, a, g); return true; }
            if (mode & 8)   { pdl_launch(pool_gu,    dim3(288, tiles), 128, 0, s, a, g); return true; }
        } else if (a.tg==kIQ2_XXS && a.tu==kIQ2_XXS && (mode & 512)) {
            pdl_launch(xxs_gu_v3, dim3(288, tiles), 128, 0, s, a, g); return true;
        } else if (a.tg==kIQ1_M && a.tu==kIQ1_M && (mode & 4096)) {
            pdl_launch(k_rem_gu<kIQ1_M, 2>, dim3(288, tiles), 128, 0, s, a, g); return true;
        } else if (a.tg==kIQ2_S && a.tu==kIQ2_S && (mode & 8192)) {
            pdl_launch(k_rem_gu<kIQ2_S, 2>, dim3(288, tiles), 128, 0, s, a, g); return true;
        } else if (a.tg==kIQ2_XS && a.tu==kIQ2_XS && (mode & 16384)) {
            pdl_launch(k_rem_gu<kIQ2_XS, 2>, dim3(288, tiles), 128, 0, s, a, g); return true;
        }
    }
    if (n>6 && a.act==kActSwiglu && (mode&4) && iq1s_rdna3::try_launch_gu<6>(a,g,s)) return true;
    return __real_GATE(a,g,n,s);
}

extern "C" bool __real_MV(const MvJob*, int, cudaStream_t);
extern "C" bool __wrap_MV(const MvJob* jobs, int nj, cudaStream_t s) {
    static const int q5k_u4 = getenv("DS4_Q5K_U4") ? atoi(getenv("DS4_Q5K_U4")) : 0;
    if (q5k_u4 && jobs != nullptr && nj >= 1 && nj <= 16) {
        bool all_ok = true;
        for (int i = 0; i < nj; ++i) {
            const MvJob& b = jobs[i];
            if (b.type != kQ5_K || b.k <= 0 || (b.k & 255) != 0 || b.n <= 0 || b.ncol <= 0 || b.ncol > 8 ||
                (((uintptr_t)b.w) & 3u) != 0 || (b.ld & 3u) != 0 || (((uintptr_t)b.xq) & 15u) != 0) {
                all_ok = false; break;
            }
        }
        if (all_ok && (nj == 1 || q5k_u4 >= 2)) {
            for (int i = 0; i < nj; ++i) {
                const MvJob& b = jobs[i];
                if (b.ncol == 1) {
                    const int g = (b.n + 7) / 8;
                    pdl_launch(mv_q5k_lpr16_u4_1j<1>, g, 128, 0, s, b.w, b.ld, b.k, b.n, b.xq, b.xd, b.y, b.ycs, b.bias, b.alpha);
                } else if (b.k >= 5120 && b.n <= 4096) {
                    const int g = (b.n + 7) / 8;
                    switch (b.ncol) {
                        case 2: pdl_launch(mv_q5k_rpt2_u4_1j<2>, g, 128, 0, s, b.w, b.ld, b.k, b.n, b.xq, b.xd, b.y, b.ycs, b.bias, b.alpha); break;
                        case 3: pdl_launch(mv_q5k_rpt2_u4_1j<3>, g, 128, 0, s, b.w, b.ld, b.k, b.n, b.xq, b.xd, b.y, b.ycs, b.bias, b.alpha); break;
                        case 4: pdl_launch(mv_q5k_rpt2_u4_1j<4>, g, 128, 0, s, b.w, b.ld, b.k, b.n, b.xq, b.xd, b.y, b.ycs, b.bias, b.alpha); break;
                        case 5: pdl_launch(mv_q5k_rpt2_u4_1j<5>, g, 128, 0, s, b.w, b.ld, b.k, b.n, b.xq, b.xd, b.y, b.ycs, b.bias, b.alpha); break;
                        case 6: pdl_launch(mv_q5k_rpt2_u4_1j<6>, g, 128, 0, s, b.w, b.ld, b.k, b.n, b.xq, b.xd, b.y, b.ycs, b.bias, b.alpha); break;
                        case 7: pdl_launch(mv_q5k_rpt2_u4_1j<7>, g, 128, 0, s, b.w, b.ld, b.k, b.n, b.xq, b.xd, b.y, b.ycs, b.bias, b.alpha); break;
                        case 8: pdl_launch(mv_q5k_rpt2_u4_1j<8>, g, 128, 0, s, b.w, b.ld, b.k, b.n, b.xq, b.xd, b.y, b.ycs, b.bias, b.alpha); break;
                    }
                } else {
                    const int g = (b.n + 31) / 32;
                    switch (b.ncol) {
                        case 2: pdl_launch(mv_q5k_lpr8_u4_1j<2>, g, 256, 0, s, b.w, b.ld, b.k, b.n, b.xq, b.xd, b.y, b.ycs, b.bias, b.alpha); break;
                        case 3: pdl_launch(mv_q5k_lpr8_u4_1j<3>, g, 256, 0, s, b.w, b.ld, b.k, b.n, b.xq, b.xd, b.y, b.ycs, b.bias, b.alpha); break;
                        case 4: pdl_launch(mv_q5k_lpr8_u4_1j<4>, g, 256, 0, s, b.w, b.ld, b.k, b.n, b.xq, b.xd, b.y, b.ycs, b.bias, b.alpha); break;
                        case 5: pdl_launch(mv_q5k_lpr8_u4_1j<5>, g, 256, 0, s, b.w, b.ld, b.k, b.n, b.xq, b.xd, b.y, b.ycs, b.bias, b.alpha); break;
                        case 6: pdl_launch(mv_q5k_lpr8_u4_1j<6>, g, 256, 0, s, b.w, b.ld, b.k, b.n, b.xq, b.xd, b.y, b.ycs, b.bias, b.alpha); break;
                        case 7: pdl_launch(mv_q5k_lpr8_u4_1j<7>, g, 256, 0, s, b.w, b.ld, b.k, b.n, b.xq, b.xd, b.y, b.ycs, b.bias, b.alpha); break;
                        case 8: pdl_launch(mv_q5k_lpr8_u4_1j<8>, g, 256, 0, s, b.w, b.ld, b.k, b.n, b.xq, b.xd, b.y, b.ycs, b.bias, b.alpha); break;
                    }
                }
            }
            return true;
        }
    }
    return __real_MV(jobs, nj, s);
}
}
