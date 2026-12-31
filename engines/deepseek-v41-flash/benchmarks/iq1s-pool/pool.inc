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

// IQ2_XXS down with 16 lanes per output, 72 subblocks per row.
// Predecode all 256 x 128 signed grid choices at build time.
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
}
extern "C" bool __real_DOWN(const Args&,int,int,cudaStream_t);
extern "C" bool __real_GATE(const Args&,int,int,cudaStream_t);
static int probe_mode(){
    static const int mode=getenv("DS4_X")?atoi(getenv("DS4_X")):0;
    return mode;
}
extern "C" bool __wrap_DOWN(const Args& a,int g,int n,cudaStream_t s) {
    if ((probe_mode()&16) && a.n_embd==5120 && a.n_ff==2304 && a.td==kIQ1_S) {
        static const int pool=getenv("DS4_POOL")?atoi(getenv("DS4_POOL")):4;
        const int tiles=pool>0?std::min(pool,g):g;
        pdl_launch(pool_dn,dim3(320,tiles),128,0,s,a,g);
        return true;
    }
    if(a.n_embd==5120 && a.n_ff==2304 && a.td==kIQ2_XXS && (probe_mode()&3)) {
        if (probe_mode()&1) pdl_launch(xxs_down<true>,dim3(640,g),128,0,s,a,g);
        else pdl_launch(xxs_down<false>,dim3(640,g),128,0,s,a,g);
        return true;
    }
    if(n>6 && (probe_mode()&4) && iq1s_rdna3::try_launch_dn<6>(a,g,s)) return true;
    return __real_DOWN(a,g,n,s);
}
extern "C" bool __wrap_GATE(const Args& a,int g,int n,cudaStream_t s) {
    if ((probe_mode()&8) && a.n_embd==5120 && a.n_ff==2304 && a.act==kActSwiglu && a.tg==kIQ1_S && a.tu==kIQ1_S) {
        static const int pool=getenv("DS4_POOL")?atoi(getenv("DS4_POOL")):4;
        const int tiles=pool>0?std::min(pool,g):g;
        pdl_launch(pool_gu,dim3(288,tiles),128,0,s,a,g);
        return true;
    }
    if(n>6 && a.act==kActSwiglu && (probe_mode()&4) && iq1s_rdna3::try_launch_gu<6>(a,g,s))return true;
    return __real_GATE(a,g,n,s);
}
}
