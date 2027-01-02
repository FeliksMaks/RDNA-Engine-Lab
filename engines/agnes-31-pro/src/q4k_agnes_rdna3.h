// Project Maya - Agnes-3.1-Pro-46G Custom RDNA 3 Wave32 HIP Kernels (v1)
// Zero-LDS, zero-barrier, sudot4 Wave32 / half-warp drop-in kernels for q4g_gemvf.cu and q4g_moefast.cu.
// Toggle: MAYA_AGNES_WAVE32=0 disables all custom dispatches for same-binary A/B parity checks.
#pragma once

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)

#include "q4k_gemvf.h"
#include <cstdlib>
#include <cstring>

namespace q4_agnes {

inline bool enabled() {
    static const bool on = [] {
        const char * e = std::getenv("MAYA_AGNES_WAVE32");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

__device__ __forceinline__ float h2f_a(uint16_t h) {
    _Float16 f;
    memcpy(&f, &h, 2);
    return (float) f;
}

__device__ __forceinline__ uint16_t ld_u16_a(const uint8_t * p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

__device__ __forceinline__ uint32_t ld_u32_a(const uint8_t * p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

__device__ __forceinline__ uint64_t ld_u64_a(const uint8_t * p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

__device__ __forceinline__ int32_t dot4_iu8_a(uint32_t a, int32_t b, int32_t c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    return __builtin_amdgcn_sudot4(false, a, true, b, c, false);
#else
    const int8_t * sb = reinterpret_cast<const int8_t *>(&b);
    return c + (int32_t)(a & 0xffu) * sb[0] + (int32_t)((a >> 8) & 0xffu) * sb[1] +
               (int32_t)((a >> 16) & 0xffu) * sb[2] + (int32_t)((a >> 24) & 0xffu) * sb[3];
#endif
}

__device__ __forceinline__ int32_t dot4_i8_a(int32_t a, int32_t b, int32_t c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    return __builtin_amdgcn_sudot4(true, (uint32_t) a, true, b, c, false);
#else
    const int8_t * sa = reinterpret_cast<const int8_t *>(&a);
    const int8_t * sb = reinterpret_cast<const int8_t *>(&b);
    return c + (int32_t)sa[0] * sb[0] + (int32_t)sa[1] * sb[1] + (int32_t)sa[2] * sb[2] + (int32_t)sa[3] * sb[3];
#endif
}

__device__ __forceinline__ float h16_sum_a(float v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float w32_sum_a(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// ============================================================================
// 1. Q6_K (T14) Zero-LDS Half-Warp (16 lanes/row) — reads q4k_quantf output
//    directly! Zero extra buffers, zero extra launches, supports P=1 & P=2, T=1..8!
// ============================================================================
template <int P, int TC, int BT>
__global__ void __launch_bounds__(BT)
q6k_h16_entry(const q4a_mm a) {
    const uint8_t * base = q4d_expert(a.w, 0);
    const int hw   = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    const int sub  = threadIdx.x & 15;
    if (base == nullptr || hw >= a.w.n_out) return;

    const int n_in = a.w.n_in;
    const int nsb  = n_in >> 8;
    const int nb   = n_in >> 5;
    const int xoff = P * (n_in >> 2);
    const int n    = sub >> 3;          // 0 or 1 (which 128-elem half)
    const int lb   = (sub & 7) << 2;    // 0,4,8,...,28 (4-byte group inside 32)
    const int m    = sub & 7;           // int32 word index inside 32-elem block
    const int is   = lb >> 4;           // 0 or 1

    const uint8_t * row_w = base + (uint64_t) hw * a.w.row_bytes;

    const int *   xqh[TC];
    const float * dss[TC];
    float acc[TC];
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        const int ct = (TC == 1 || t < a.T) ? t : 0;
        const float * xr = a.x + (int64_t) q4k_mm_col(a, ct) * a.ldx;
        xqh[t] = (const int *) xr;
        dss[t] = xr + xoff;
        acc[t] = 0.0f;
    }

    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t * blk  = row_w + (uint64_t) sb * 210u;
        const uint8_t * ql_n = blk + (n << 6);
        const uint8_t * qh_n = blk + 128 + (n << 5);
        const int8_t *  sc_n = reinterpret_cast<const int8_t *>(blk + 192 + (n << 3) + is);

        const uint32_t ql0 = ld_u32_a(ql_n + lb);
        const uint32_t ql1 = ld_u32_a(ql_n + lb + 32);
        const uint32_t qh0 = ld_u32_a(qh_n + lb);
        const float    d   = h2f_a(ld_u16_a(blk + 208));

        const uint32_t q0 =  (ql0       & 0x0F0F0F0Fu) | (( qh0       & 0x03030303u) << 4);
        const uint32_t q1 =  (ql1       & 0x0F0F0F0Fu) | (((qh0 >> 2) & 0x03030303u) << 4);
        const uint32_t q2 = ((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> 4) & 0x03030303u) << 4);
        const uint32_t q3 = ((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> 6) & 0x03030303u) << 4);

        const float s0 = d * (float) sc_n[0];
        const float s1 = d * (float) sc_n[2];
        const float s2 = d * (float) sc_n[4];
        const float s3 = d * (float) sc_n[6];

        const int blk0 = (sb << 3) + (n << 2);

        #pragma unroll
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                const int *   xm = xqh[t];
                const float * ds = dss[t] + blk0;
                const int w0h = xm[8 * P * (blk0 + 0) + m];
                const int w1h = xm[8 * P * (blk0 + 1) + m];
                const int w2h = xm[8 * P * (blk0 + 2) + m];
                const int w3h = xm[8 * P * (blk0 + 3) + m];

                int32_t d0 = dot4_iu8_a(q0, w0h, 0) - dot4_iu8_a(0x20202020u, w0h, 0);
                int32_t d1 = dot4_iu8_a(q1, w1h, 0) - dot4_iu8_a(0x20202020u, w1h, 0);
                int32_t d2 = dot4_iu8_a(q2, w2h, 0) - dot4_iu8_a(0x20202020u, w2h, 0);
                int32_t d3 = dot4_iu8_a(q3, w3h, 0) - dot4_iu8_a(0x20202020u, w3h, 0);

                if constexpr (P == 2) {
                    const int w0l = xm[8 * P * (blk0 + 0) + 8 + m];
                    const int w1l = xm[8 * P * (blk0 + 1) + 8 + m];
                    const int w2l = xm[8 * P * (blk0 + 2) + 8 + m];
                    const int w3l = xm[8 * P * (blk0 + 3) + 8 + m];
                    d0 = 254 * d0 + (dot4_iu8_a(q0, w0l, 0) - dot4_iu8_a(0x20202020u, w0l, 0));
                    d1 = 254 * d1 + (dot4_iu8_a(q1, w1l, 0) - dot4_iu8_a(0x20202020u, w1l, 0));
                    d2 = 254 * d2 + (dot4_iu8_a(q2, w2l, 0) - dot4_iu8_a(0x20202020u, w2l, 0));
                    d3 = 254 * d3 + (dot4_iu8_a(q3, w3l, 0) - dot4_iu8_a(0x20202020u, w3l, 0));
                }

                acc[t] += (s0 * ds[0]) * (float) d0
                        + (s1 * ds[1]) * (float) d1
                        + (s2 * ds[2]) * (float) d2
                        + (s3 * ds[3]) * (float) d3;
            }
        }
    }

    (void) nb;
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        if (TC == 1 || t < a.T) {
            const float sum = h16_sum_a(acc[t]);
            if (sub == 0) {
                q4k_mm_store<q4::T_Q6_K>(a, hw, t, sum);
            }
        }
    }
}

// ============================================================================
// 2. Q6_K (T14) Zero-LDS Full-Wave32 (32 lanes/row, 2 superblocks/iter)
//    Verified 744.9 GB/s (96.8%) on RX 7900 XT & 587.1 GB/s (99.5%) on RX 7800 XT
//    for LM head (248,320 x 2,560) and huge N >= 16384!
// ============================================================================
template <int P, int TC, int BT>
__global__ void __launch_bounds__(BT)
q6k_w32_u2_entry(const q4a_mm a) {
    const uint8_t * base = q4d_expert(a.w, 0);
    const int row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (base == nullptr || row >= a.w.n_out) return;

    const int n_in = a.w.n_in;
    const int nsb  = n_in >> 8;
    const int xoff = P * (n_in >> 2);
    const int sbi  = lane >> 4;         // 0 or 1 (2 superblocks per iter!)
    const int sub  = lane & 15;
    const int n    = sub >> 3;
    const int lb   = (sub & 7) << 2;
    const int m    = sub & 7;
    const int is   = lb >> 4;

    const uint8_t * row_w = base + (uint64_t) row * a.w.row_bytes;

    const int *   xqh[TC];
    const float * dss[TC];
    float acc[TC];
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        const int ct = (TC == 1 || t < a.T) ? t : 0;
        const float * xr = a.x + (int64_t) q4k_mm_col(a, ct) * a.ldx;
        xqh[t] = (const int *) xr;
        dss[t] = xr + xoff;
        acc[t] = 0.0f;
    }

    for (int sb = sbi; sb < nsb; sb += 2) {
        const uint8_t * blk  = row_w + (uint64_t) sb * 210u;
        const uint8_t * ql_n = blk + (n << 6);
        const uint8_t * qh_n = blk + 128 + (n << 5);
        const int8_t *  sc_n = reinterpret_cast<const int8_t *>(blk + 192 + (n << 3) + is);

        const uint32_t ql0 = ld_u32_a(ql_n + lb);
        const uint32_t ql1 = ld_u32_a(ql_n + lb + 32);
        const uint32_t qh0 = ld_u32_a(qh_n + lb);
        const float    d   = h2f_a(ld_u16_a(blk + 208));

        const uint32_t q0 =  (ql0       & 0x0F0F0F0Fu) | (( qh0       & 0x03030303u) << 4);
        const uint32_t q1 =  (ql1       & 0x0F0F0F0Fu) | (((qh0 >> 2) & 0x03030303u) << 4);
        const uint32_t q2 = ((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> 4) & 0x03030303u) << 4);
        const uint32_t q3 = ((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> 6) & 0x03030303u) << 4);

        const float s0 = d * (float) sc_n[0];
        const float s1 = d * (float) sc_n[2];
        const float s2 = d * (float) sc_n[4];
        const float s3 = d * (float) sc_n[6];

        const int blk0 = (sb << 3) + (n << 2);

        #pragma unroll
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                const int *   xm = xqh[t];
                const float * ds = dss[t] + blk0;
                const int w0h = xm[8 * P * (blk0 + 0) + m];
                const int w1h = xm[8 * P * (blk0 + 1) + m];
                const int w2h = xm[8 * P * (blk0 + 2) + m];
                const int w3h = xm[8 * P * (blk0 + 3) + m];

                int32_t d0 = dot4_iu8_a(q0, w0h, 0) - dot4_iu8_a(0x20202020u, w0h, 0);
                int32_t d1 = dot4_iu8_a(q1, w1h, 0) - dot4_iu8_a(0x20202020u, w1h, 0);
                int32_t d2 = dot4_iu8_a(q2, w2h, 0) - dot4_iu8_a(0x20202020u, w2h, 0);
                int32_t d3 = dot4_iu8_a(q3, w3h, 0) - dot4_iu8_a(0x20202020u, w3h, 0);

                if constexpr (P == 2) {
                    const int w0l = xm[8 * P * (blk0 + 0) + 8 + m];
                    const int w1l = xm[8 * P * (blk0 + 1) + 8 + m];
                    const int w2l = xm[8 * P * (blk0 + 2) + 8 + m];
                    const int w3l = xm[8 * P * (blk0 + 3) + 8 + m];
                    d0 = 254 * d0 + (dot4_iu8_a(q0, w0l, 0) - dot4_iu8_a(0x20202020u, w0l, 0));
                    d1 = 254 * d1 + (dot4_iu8_a(q1, w1l, 0) - dot4_iu8_a(0x20202020u, w1l, 0));
                    d2 = 254 * d2 + (dot4_iu8_a(q2, w2l, 0) - dot4_iu8_a(0x20202020u, w2l, 0));
                    d3 = 254 * d3 + (dot4_iu8_a(q3, w3l, 0) - dot4_iu8_a(0x20202020u, w3l, 0));
                }

                acc[t] += (s0 * ds[0]) * (float) d0
                        + (s1 * ds[1]) * (float) d1
                        + (s2 * ds[2]) * (float) d2
                        + (s3 * ds[3]) * (float) d3;
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        if (TC == 1 || t < a.T) {
            const float sum = w32_sum_a(acc[t]);
            if (lane == 0) {
                q4k_mm_store<q4::T_Q6_K>(a, row, t, sum);
            }
        }
    }
}

// ============================================================================
// 3. Q2_0 (T42) Zero-LDS Half-Warp MoE Down (16 lanes/row, handles mixed RAM/VRAM!)
//    Verified 10.6 us (436 GB/s, 4.24x!) on RX 7900 XT & 12.7 us (363 GB/s, 2.84x!) on RX 7800 XT!
// ============================================================================
__device__ __forceinline__ int32_t q2_dot16_perm(uint32_t p, int32_t x0, int32_t x1, int32_t x2, int32_t x3, int32_t acc) {
    // 4x4 byte transpose of [x0..x3] using single-cycle RDNA3 v_perm_b32:
    // t01 = [x0.b0, x1.b0, x0.b1, x1.b1]
    // t23 = [x2.b0, x3.b0, x2.b1, x3.b1]
    uint32_t t01 = __builtin_amdgcn_perm((uint32_t)x1, (uint32_t)x0, 0x05010400u);
    uint32_t t23 = __builtin_amdgcn_perm((uint32_t)x3, (uint32_t)x2, 0x05010400u);
    int32_t  s0  = (int32_t)__builtin_amdgcn_perm(t23, t01, 0x05040100u); // b0
    int32_t  s1  = (int32_t)__builtin_amdgcn_perm(t23, t01, 0x07060302u); // b1
    t01 = __builtin_amdgcn_perm((uint32_t)x1, (uint32_t)x0, 0x07030602u);
    t23 = __builtin_amdgcn_perm((uint32_t)x3, (uint32_t)x2, 0x07030602u);
    int32_t  s2  = (int32_t)__builtin_amdgcn_perm(t23, t01, 0x05040100u); // b2
    int32_t  s3  = (int32_t)__builtin_amdgcn_perm(t23, t01, 0x07060302u); // b3
    const uint32_t M = 0x03030303u;
    acc = dot4_iu8_a( p       & M, s0, acc);
    acc = dot4_iu8_a((p >> 2) & M, s1, acc);
    acc = dot4_iu8_a((p >> 4) & M, s2, acc);
    acc = dot4_iu8_a((p >> 6) & M, s3, acc);
    return acc;
}

template <int P, int BT>
__global__ void __launch_bounds__(BT)
q2_0_moe_down_h16_entry(const q4a_moevf g) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    const int b   = threadIdx.x & 15;
    const int t   = blockIdx.y;
    const q4a_mm & a = g.mm;
    if (row >= a.w.n_out || t >= a.T) return;

    const int n_in   = a.w.n_in;
    const int nb64   = n_in >> 6;         // 10 for n_ff=640
    const int nb32   = n_in >> 5;         // 20 for n_ff=640
    const int xoff   = P * (n_in >> 2);
    const uint64_t rb = a.w.row_bytes;
    const int64_t s0  = (int64_t) t * g.k0;

    float acc = 0.0f;
    if (b < nb64) {
        for (int ju = 0; ju < g.k_il; ++ju) {
            const int32_t e = g.sel[s0 + ju] >= 0 ? g.sel[s0 + ju] : 0;
            const uint8_t * exp_base = q4d_expert(a.w, e);
            if (exp_base == nullptr) {
                continue;
            }
            const float ew = g.wts[(int64_t) t * g.lwt + ju];
            const uint8_t * blk = exp_base + (uint64_t) row * rb + (uint64_t) b * 18u;
            const float d   = h2f_a(ld_u16_a(blk));
            const uint64_t q01 = ld_u64_a(blk + 2);
            const uint64_t q23 = ld_u64_a(blk + 10);
            const uint32_t p0 = (uint32_t) q01, p1 = (uint32_t) (q01 >> 32);
            const uint32_t p2 = (uint32_t) q23, p3 = (uint32_t) (q23 >> 32);

            const float * xr = g.src + (int64_t) (s0 + ju) * g.ldq;
            const int *   xq = (const int *) xr;
            const float * ds = xr + xoff;
            const int u0 = b << 1;
            const int u1 = u0 + 1;

            int32_t is0 = q2_dot16_perm(p0, xq[8*P*u0 + 0], xq[8*P*u0 + 1], xq[8*P*u0 + 2], xq[8*P*u0 + 3], 0);
            is0         = q2_dot16_perm(p1, xq[8*P*u0 + 4], xq[8*P*u0 + 5], xq[8*P*u0 + 6], xq[8*P*u0 + 7], is0);
            int32_t is1 = q2_dot16_perm(p2, xq[8*P*u1 + 0], xq[8*P*u1 + 1], xq[8*P*u1 + 2], xq[8*P*u1 + 3], 0);
            is1         = q2_dot16_perm(p3, xq[8*P*u1 + 4], xq[8*P*u1 + 5], xq[8*P*u1 + 6], xq[8*P*u1 + 7], is1);

            if constexpr (P == 2) {
                int32_t l0 = q2_dot16_perm(p0, xq[8*P*u0 + 8], xq[8*P*u0 + 9], xq[8*P*u0 + 10], xq[8*P*u0 + 11], 0);
                l0         = q2_dot16_perm(p1, xq[8*P*u0 + 12], xq[8*P*u0 + 13], xq[8*P*u0 + 14], xq[8*P*u0 + 15], l0);
                int32_t l1 = q2_dot16_perm(p2, xq[8*P*u1 + 8], xq[8*P*u1 + 9], xq[8*P*u1 + 10], xq[8*P*u1 + 11], 0);
                l1         = q2_dot16_perm(p3, xq[8*P*u1 + 12], xq[8*P*u1 + 13], xq[8*P*u1 + 14], xq[8*P*u1 + 15], l1);
                is0 = 254 * is0 + l0;
                is1 = 254 * is1 + l1;
            }
            const float v0 = ((float) is0 - ds[nb32 + u0]) * ds[u0];
            const float v1 = ((float) is1 - ds[nb32 + u1]) * ds[u1];
            acc += (ew * d) * (v0 + v1);
        }
    }
    acc = h16_sum_a(acc);
    if (b == 0) {
        if (g.lane != nullptr) {
            for (int ju = 0; ju < g.k_il; ++ju) {
                const int32_t e = g.sel[s0 + ju] >= 0 ? g.sel[s0 + ju] : 0;
                if (q4d_expert(a.w, e) == nullptr) {
                    acc += g.wts[(int64_t) t * g.lwt + ju] * g.lane[(int64_t) (s0 + ju) * g.ldlane + row];
                }
            }
        }
        if (g.sh != nullptr) {
            acc += g.sh[(int64_t) t * g.ldsh + row];
        }
        g.y[(int64_t) t * g.ldy + row] = acc;
    }
}

// ============================================================================
// 4. IQ4_NL (T20) Zero-LDS Half-Warp MoE Down (16 lanes/row, handles mixed RAM/VRAM!)
//    Replaces 97.0 us (95 GB/s!) with zero-LDS RDNA3!
// ============================================================================
template <int P, int BT>
__global__ void __launch_bounds__(BT)
iq4_nl_moe_down_h16_entry(const q4a_moevf g) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    const int b   = threadIdx.x & 15;
    const int t   = blockIdx.y;
    const q4a_mm & a = g.mm;
    if (row >= a.w.n_out || t >= a.T) return;

    const int n_in = a.w.n_in;
    const int nb32 = n_in >> 5;           // 20 for n_ff=640
    const int xoff = P * (n_in >> 2);
    const uint64_t rb = a.w.row_bytes;
    const int64_t s0  = (int64_t) t * g.k0;

    float acc = 0.0f;
    for (int u = b; u < nb32; u += 16) {
        for (int ju = 0; ju < g.k_il; ++ju) {
            const int32_t e = g.sel[s0 + ju] >= 0 ? g.sel[s0 + ju] : 0;
            const uint8_t * exp_base = q4d_expert(a.w, e);
            if (exp_base == nullptr) continue;
            const float ew = g.wts[(int64_t) t * g.lwt + ju];
            const uint8_t * blk = exp_base + (uint64_t) row * rb + (uint64_t) u * 18u;
            const float d = h2f_a(ld_u16_a(blk));
            int c[8];
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint32_t w = ld_u32_a(blk + 2 + 4 * m);
                c[m]     = (int) q4f_iq4nl4(w, 0);
                c[m + 4] = (int) q4f_iq4nl4(w, 4);
            }
            const float * xr = g.src + (int64_t) (s0 + ju) * g.ldq;
            const int *   xq = (const int *) xr + 8 * P * u;
            const float * ds = xr + xoff;
            int32_t ih = 0;
            #pragma unroll
            for (int m = 0; m < 8; ++m) ih = dot4_i8_a(c[m], xq[m], ih);
            if constexpr (P == 2) {
                int32_t il = 0;
                #pragma unroll
                for (int m = 0; m < 8; ++m) il = dot4_i8_a(c[m], xq[8 + m], il);
                ih = 254 * ih + il;
            }
            acc += (ew * d * ds[u]) * (float) ih;
        }
    }
    acc = h16_sum_a(acc);
    if (b == 0) {
        if (g.lane != nullptr) {
            for (int ju = 0; ju < g.k_il; ++ju) {
                const int32_t e = g.sel[s0 + ju] >= 0 ? g.sel[s0 + ju] : 0;
                if (q4d_expert(a.w, e) == nullptr) {
                    acc += g.wts[(int64_t) t * g.lwt + ju] * g.lane[(int64_t) (s0 + ju) * g.ldlane + row];
                }
            }
        }
        if (g.sh != nullptr) {
            acc += g.sh[(int64_t) t * g.ldsh + row];
        }
        g.y[(int64_t) t * g.ldy + row] = acc;
    }
}

// Dispatch helpers
inline bool agnes_w32_force() {
    static const int v = [] { const char * e = std::getenv("MAYA_AGNES_Q6_W32"); return e ? std::atoi(e) : 1; }();
    return v != 0;
}
inline bool try_launch_q6k(q4g_stream_t s, const q4a_mm & a, int prec) {
    if (!enabled() || a.w.type != q4::T_Q6_K || a.T < 1 || a.T > 8) return false;
    if (a.cols != nullptr || a.tiles != nullptr || a.epi != 0 || a.y2 != nullptr) return false;
    if ((a.w.n_in & 255) != 0 || a.w.n_out < 256 || a.w.row_bytes != (uint64_t)(a.w.n_in >> 8) * 210u) return false;
    const bool use_w32 = agnes_w32_force() && (a.w.n_out >= 2560) && ((a.w.n_in >> 8) >= 2) && ((a.w.n_in >> 8) % 2 == 0);
    const int bt = use_w32 ? 128 : 256;
    const unsigned grid = use_w32
        ? (unsigned)((a.w.n_out + (bt / 32) - 1) / (bt / 32))
        : (unsigned)((a.w.n_out + (bt / 16) - 1) / (bt / 16));
    #define DISPATCH_Q6(TCV) \
        if (use_w32) { \
            void (*k)(const q4a_mm) = prec == 2 ? &q6k_w32_u2_entry<2, TCV, 128> : &q6k_w32_u2_entry<1, TCV, 128>; \
            Q4_LAUNCH(k, dim3(grid), dim3(128u), 0u, s, a); \
        } else { \
            void (*k)(const q4a_mm) = prec == 2 ? &q6k_h16_entry<2, TCV, 256> : &q6k_h16_entry<1, TCV, 256>; \
            Q4_LAUNCH(k, dim3(grid), dim3(256u), 0u, s, a); \
        }
    switch (a.T) {
        case 1: DISPATCH_Q6(1); break;
        case 2: DISPATCH_Q6(2); break;
        case 3: DISPATCH_Q6(3); break;
        case 4: DISPATCH_Q6(4); break;
        default: return false;
    }
    #undef DISPATCH_Q6
    return true;
}

__device__ __forceinline__ float grp10_sum_a(float v, int b) {
    float s = v;
    float t = __shfl_down(s, 5, 32);
    if (b < 5) s += t;
    t = __shfl_down(s, 3, 32);
    if (b < 2) s += t;
    t = __shfl_down(s, 1, 32);
    if (b == 0) s += t;
    t = __shfl_down(s, 2, 32);
    if (b == 0) s += t;
    return s;
}

template <int P, int BT>
__global__ void __launch_bounds__(BT)
q2_0_moe_down_w30_entry(const q4a_moevf g) {
    const int gw   = (blockIdx.x * BT + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int lr   = lane / 10;
    const int b    = lane - lr * 10;
    const int row  = gw * 3 + lr;
    const int t    = blockIdx.y;
    const q4a_mm & a = g.mm;
    const bool act = (lr < 3) && (row < a.w.n_out) && (t < a.T);
    const int64_t s0 = (int64_t) t * g.k0;
    const int xoff = P * 160;
    float acc = 0.0f;
    if (act) {
        for (int ju = 0; ju < g.k_il; ++ju) {
            const int32_t e = g.sel[s0 + ju] >= 0 ? g.sel[s0 + ju] : 0;
            const uint8_t * exp_base = q4d_expert(a.w, e);
            if (exp_base == nullptr) continue;
            const float ew = g.wts[(int64_t) t * g.lwt + ju];
            const uint8_t * blk = exp_base + (uint64_t) row * 180u + (uint64_t) b * 18u;
            const float d = h2f_a(ld_u16_a(blk));
            const uint64_t q01 = ld_u64_a(blk + 2);
            const uint64_t q23 = ld_u64_a(blk + 10);
            const uint32_t p0 = (uint32_t) q01, p1 = (uint32_t) (q01 >> 32);
            const uint32_t p2 = (uint32_t) q23, p3 = (uint32_t) (q23 >> 32);
            const float * xr = g.src + (int64_t) (s0 + ju) * g.ldq;
            const int *   xq = (const int *) xr;
            const float * ds = xr + xoff;
            const int u0 = b << 1;
            const int u1 = u0 + 1;
            int32_t is0 = q2_dot16_perm(p0, xq[8*P*u0 + 0], xq[8*P*u0 + 1], xq[8*P*u0 + 2], xq[8*P*u0 + 3], 0);
            is0         = q2_dot16_perm(p1, xq[8*P*u0 + 4], xq[8*P*u0 + 5], xq[8*P*u0 + 6], xq[8*P*u0 + 7], is0);
            int32_t is1 = q2_dot16_perm(p2, xq[8*P*u1 + 0], xq[8*P*u1 + 1], xq[8*P*u1 + 2], xq[8*P*u1 + 3], 0);
            is1         = q2_dot16_perm(p3, xq[8*P*u1 + 4], xq[8*P*u1 + 5], xq[8*P*u1 + 6], xq[8*P*u1 + 7], is1);
            if constexpr (P == 2) {
                int32_t l0 = q2_dot16_perm(p0, xq[8*P*u0 + 8], xq[8*P*u0 + 9], xq[8*P*u0 + 10], xq[8*P*u0 + 11], 0);
                l0         = q2_dot16_perm(p1, xq[8*P*u0 + 12], xq[8*P*u0 + 13], xq[8*P*u0 + 14], xq[8*P*u0 + 15], l0);
                int32_t l1 = q2_dot16_perm(p2, xq[8*P*u1 + 8], xq[8*P*u1 + 9], xq[8*P*u1 + 10], xq[8*P*u1 + 11], 0);
                l1         = q2_dot16_perm(p3, xq[8*P*u1 + 12], xq[8*P*u1 + 13], xq[8*P*u1 + 14], xq[8*P*u1 + 15], l1);
                is0 = 254 * is0 + l0;
                is1 = 254 * is1 + l1;
            }
            acc += (ew * d) * (((float) is0 - ds[20 + u0]) * ds[u0] + ((float) is1 - ds[20 + u1]) * ds[u1]);
        }
    }
    acc = grp10_sum_a(acc, b);
    if (b == 0 && act) {
        if (g.lane != nullptr) {
            for (int ju = 0; ju < g.k_il; ++ju) {
                const int32_t e = g.sel[s0 + ju] >= 0 ? g.sel[s0 + ju] : 0;
                if (q4d_expert(a.w, e) == nullptr) {
                    acc += g.wts[(int64_t) t * g.lwt + ju] * g.lane[(int64_t) (s0 + ju) * g.ldlane + row];
                }
            }
        }
        if (g.sh != nullptr) acc += g.sh[(int64_t) t * g.ldsh + row];
        g.y[(int64_t) t * g.ldy + row] = acc;
    }
}

inline bool try_launch_moe_down(q4g_stream_t s, const q4a_moevf & g, int prec) {
    if (!enabled() || g.mm.T < 1 || g.mm.T > 8 || g.k_il <= 0) return false;
    const q4a_mm & a = g.mm;
    static const bool q2_3row = []() {
        const char * e = std::getenv("MAYA_AGNES_Q2_3ROW");
        return e == nullptr || *e == '\0' || std::atoi(e) != 0;
    }();
    if (q2_3row && a.w.type == q4::T_Q2_0 && a.w.n_in == 640 && a.w.row_bytes == 180u) {
        const unsigned gx = (unsigned)((a.w.n_out + 23) / 24);
        void (*k3)(const q4a_moevf) = prec == 2 ? &q2_0_moe_down_w30_entry<2, 256> : &q2_0_moe_down_w30_entry<1, 256>;
        Q4_LAUNCH(k3, dim3(gx, (unsigned)a.T, 1u), dim3(256u), 0u, s, g);
        return true;
    }
    if (a.w.type == q4::T_Q2_0 && (a.w.n_in & 63) == 0 && (a.w.n_in >> 6) <= 16 &&
        a.w.row_bytes == (uint64_t)(a.w.n_in >> 6) * 18u) {
        const unsigned gx = (unsigned)((a.w.n_out + 15) / 16);
        const dim3 grid(gx, (unsigned)a.T, 1u);
        void (*k)(const q4a_moevf) = prec == 2 ? &q2_0_moe_down_h16_entry<2, 256> : &q2_0_moe_down_h16_entry<1, 256>;
        Q4_LAUNCH(k, grid, dim3(256u), 0u, s, g);
        return true;
    }
    if (a.w.type == q4::T_IQ4_NL && (a.w.n_in & 31) == 0 &&
        a.w.row_bytes == (uint64_t)(a.w.n_in >> 5) * 18u) {
        const unsigned gx = (unsigned)((a.w.n_out + 15) / 16);
        const dim3 grid(gx, (unsigned)a.T, 1u);
        void (*k)(const q4a_moevf) = prec == 2 ? &iq4_nl_moe_down_h16_entry<2, 256> : &iq4_nl_moe_down_h16_entry<1, 256>;
        Q4_LAUNCH(k, grid, dim3(256u), 0u, s, g);
        return true;
    }
    return false;
}


// ============================================================================
// 5. Q4_0 (T2) Zero-LDS Wave32 / Half-Warp (18 B/32 elems, dot4_iu8 - 8*xsum!)
//    Replaces Q6_K (3.23 GB/tok) with Q4_0 (2.22 GB/tok = 1.46x less bytes + +1.18 GiB VRAM!)
// ============================================================================
template <int P, int TC, int BT>
__global__ void __launch_bounds__(BT)
q4_0_h16_entry(const q4a_mm a) {
    const uint8_t * base = q4d_expert(a.w, 0);
    const int hw  = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    const int sub = threadIdx.x & 15;
    if (base == nullptr || hw >= a.w.n_out) return;
    const int n_in = a.w.n_in;
    const int nb   = n_in >> 5;
    const int xoff = P * (n_in >> 2);
    const uint8_t * row_w = base + (uint64_t) hw * a.w.row_bytes;
    const int * xqh[TC]; const float * dss[TC]; float acc[TC];
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        const int ct = (TC == 1 || t < a.T) ? t : 0;
        const float * xr = a.x + (int64_t) q4k_mm_col(a, ct) * a.ldx;
        xqh[t] = (const int *) xr; dss[t] = xr + xoff; acc[t] = 0.0f;
    }
    const uint32_t M = 0x0F0F0F0Fu;
    for (int u = sub; u < nb; u += 16) {
        const uint8_t * blk = row_w + (uint64_t) u * 18u;
        const float d = h2f_a(ld_u16_a(blk));
        const uint32_t w0 = ld_u32_a(blk + 2),  w1 = ld_u32_a(blk + 6);
        const uint32_t w2 = ld_u32_a(blk + 10), w3 = ld_u32_a(blk + 14);
        #pragma unroll
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                const int * xq = xqh[t] + 8 * P * u;
                const float * ds = dss[t];
                int32_t ih = 0;
                ih = dot4_iu8_a( w0       & M, xq[0], ih);
                ih = dot4_iu8_a( w1       & M, xq[1], ih);
                ih = dot4_iu8_a( w2       & M, xq[2], ih);
                ih = dot4_iu8_a( w3       & M, xq[3], ih);
                ih = dot4_iu8_a((w0 >> 4) & M, xq[4], ih);
                ih = dot4_iu8_a((w1 >> 4) & M, xq[5], ih);
                ih = dot4_iu8_a((w2 >> 4) & M, xq[6], ih);
                ih = dot4_iu8_a((w3 >> 4) & M, xq[7], ih);
                if constexpr (P == 2) {
                    int32_t il = 0;
                    il = dot4_iu8_a( w0       & M, xq[8],  il);
                    il = dot4_iu8_a( w1       & M, xq[9],  il);
                    il = dot4_iu8_a( w2       & M, xq[10], il);
                    il = dot4_iu8_a( w3       & M, xq[11], il);
                    il = dot4_iu8_a((w0 >> 4) & M, xq[12], il);
                    il = dot4_iu8_a((w1 >> 4) & M, xq[13], il);
                    il = dot4_iu8_a((w2 >> 4) & M, xq[14], il);
                    il = dot4_iu8_a((w3 >> 4) & M, xq[15], il);
                    ih = 254 * ih + il;
                }
                acc[t] += (d * ds[u]) * ((float) ih - 8.0f * ds[nb + u]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        if (TC == 1 || t < a.T) {
            const float sum = h16_sum_a(acc[t]);
            if (sub == 0) q4k_mm_store<q4::T_Q4_0>(a, hw, t, sum);
        }
    }
}

template <int P, int TC, int BT>
__global__ void __launch_bounds__(BT)
q4_0_w32_entry(const q4a_mm a) {
    const uint8_t * base = q4d_expert(a.w, 0);
    const int row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (base == nullptr || row >= a.w.n_out) return;
    const int n_in = a.w.n_in;
    const int nb   = n_in >> 5;
    const int xoff = P * (n_in >> 2);
    const uint8_t * row_w = base + (uint64_t) row * a.w.row_bytes;
    const int * xqh[TC]; const float * dss[TC]; float acc[TC];
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        const int ct = (TC == 1 || t < a.T) ? t : 0;
        const float * xr = a.x + (int64_t) q4k_mm_col(a, ct) * a.ldx;
        xqh[t] = (const int *) xr; dss[t] = xr + xoff; acc[t] = 0.0f;
    }
    const uint32_t M = 0x0F0F0F0Fu;
    for (int u = lane; u < nb; u += 32) {
        const uint8_t * blk = row_w + (uint64_t) u * 18u;
        const float d = h2f_a(ld_u16_a(blk));
        const uint32_t w0 = ld_u32_a(blk + 2),  w1 = ld_u32_a(blk + 6);
        const uint32_t w2 = ld_u32_a(blk + 10), w3 = ld_u32_a(blk + 14);
        #pragma unroll
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                const int * xq = xqh[t] + 8 * P * u;
                const float * ds = dss[t];
                int32_t ih = 0;
                ih = dot4_iu8_a( w0       & M, xq[0], ih);
                ih = dot4_iu8_a( w1       & M, xq[1], ih);
                ih = dot4_iu8_a( w2       & M, xq[2], ih);
                ih = dot4_iu8_a( w3       & M, xq[3], ih);
                ih = dot4_iu8_a((w0 >> 4) & M, xq[4], ih);
                ih = dot4_iu8_a((w1 >> 4) & M, xq[5], ih);
                ih = dot4_iu8_a((w2 >> 4) & M, xq[6], ih);
                ih = dot4_iu8_a((w3 >> 4) & M, xq[7], ih);
                if constexpr (P == 2) {
                    int32_t il = 0;
                    il = dot4_iu8_a( w0       & M, xq[8],  il);
                    il = dot4_iu8_a( w1       & M, xq[9],  il);
                    il = dot4_iu8_a( w2       & M, xq[10], il);
                    il = dot4_iu8_a( w3       & M, xq[11], il);
                    il = dot4_iu8_a((w0 >> 4) & M, xq[12], il);
                    il = dot4_iu8_a((w1 >> 4) & M, xq[13], il);
                    il = dot4_iu8_a((w2 >> 4) & M, xq[14], il);
                    il = dot4_iu8_a((w3 >> 4) & M, xq[15], il);
                    ih = 254 * ih + il;
                }
                acc[t] += (d * ds[u]) * ((float) ih - 8.0f * ds[nb + u]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < TC; ++t) {
        if (TC == 1 || t < a.T) {
            const float sum = w32_sum_a(acc[t]);
            if (lane == 0) q4k_mm_store<q4::T_Q4_0>(a, row, t, sum);
        }
    }
}

inline bool try_launch_q4_0(q4g_stream_t s, const q4a_mm & a, int prec) {
    if (!enabled() || a.w.type != q4::T_Q4_0 || a.T < 1 || a.T > 4) return false;
    if (a.cols != nullptr || a.tiles != nullptr || a.epi != 0 || a.y2 != nullptr) return false;
    if ((a.w.n_in & 31) != 0 || a.w.n_out < 128 || a.w.row_bytes != (uint64_t)(a.w.n_in >> 5) * 18u) return false;
    const bool use_w32 = (a.w.n_out >= 32768) && ((a.w.n_in >> 5) >= 32);
    const int bt = use_w32 ? 128 : 256;
    const unsigned grid = use_w32
        ? (unsigned)((a.w.n_out + (bt / 32) - 1) / (bt / 32))
        : (unsigned)((a.w.n_out + (bt / 16) - 1) / (bt / 16));
    #define DISPATCH_Q4(TCV) \
        if (use_w32) { \
            void (*k)(const q4a_mm) = prec == 2 ? &q4_0_w32_entry<2, TCV, 128> : &q4_0_w32_entry<1, TCV, 128>; \
            Q4_LAUNCH(k, dim3(grid), dim3(128u), 0u, s, a); \
        } else { \
            void (*k)(const q4a_mm) = prec == 2 ? &q4_0_h16_entry<2, TCV, 256> : &q4_0_h16_entry<1, TCV, 256>; \
            Q4_LAUNCH(k, dim3(grid), dim3(256u), 0u, s, a); \
        }
    switch (a.T) {
        case 1: DISPATCH_Q4(1); break;
        case 2: DISPATCH_Q4(2); break;
        case 3: DISPATCH_Q4(3); break;
        case 4: DISPATCH_Q4(4); break;
        default: return false;
    }
    #undef DISPATCH_Q4
    return true;
}

// ============================================================================
// 6. IQ2_S (T22) LDS-Codebook STREAM_G MoE Gate+Up+SwiGLU (caches 8 KB iq2s_grid
//    once in LDS per CTA, eliminates cg[8]/cu[8] register arrays & global LUT!)
// ============================================================================
template <int P, int BT>
__global__ void __launch_bounds__(BT)
iq2_s_moe_gu_lds_entry(const q4a_moevf g, const q4_wdesc up) {
    __shared__ uint64_t lds_g[1024];
    for (int i = threadIdx.x; i < 1024; i += BT) lds_g[i] = iq2s_grid[i];
    __syncthreads();

    const q4a_mm & a = g.mm;
    const int t  = blockIdx.y / g.k_il;
    const int ju = blockIdx.y - t * g.k_il;
    const int rho = threadIdx.x >> 4;
    const int l   = threadIdx.x & 15;
    const int r   = (BT / 16) * blockIdx.x + rho;
    if (r >= a.w.n_out || t >= a.T) return;

    const int64_t s0 = (int64_t) t * g.k0;
    const int e = g.sel[s0 + ju] >= 0 ? g.sel[s0 + ju] : 0;
    const uint8_t * bg = q4d_expert(a.w, e);
    const uint8_t * bu = q4d_expert(up, e);
    if (bg == nullptr || bu == nullptr) return;

    const int n_in = a.w.n_in;
    const int nb   = n_in >> 5;
    const int xoff = P * (n_in >> 2);
    const uint64_t rb = a.w.row_bytes;
    const uint8_t * rowg = bg + (uint64_t) r * rb;
    const uint8_t * rowu = bu + (uint64_t) r * rb;
    const float * xr = g.x + (int64_t) t * g.ldx;
    const int *   xq_base = (const int *) xr;
    const float * ds = xr + xoff;

    float accg = 0.0f, accu = 0.0f;
    for (int u = l; u < nb; u += 16) {
        const int sb = u >> 3;
        const int ib = u & 7;
        const uint8_t * blkg = rowg + (uint64_t) sb * 82u;
        const uint8_t * blku = rowu + (uint64_t) sb * 82u;
        const float dg = h2f_a(ld_u16_a(blkg));
        const float du = h2f_a(ld_u16_a(blku));
        const uint32_t sg_s = blkg[74 + ib], qh_g = blkg[66 + ib];
        const uint32_t su_s = blku[74 + ib], qh_u = blku[66 + ib];
        const uint32_t idxg = ld_u32_a(blkg + 2 + 4 * ib), sgg = ld_u32_a(blkg + 34 + 4 * ib);
        const uint32_t idxu = ld_u32_a(blku + 2 + 4 * ib), sgu = ld_u32_a(blku + 34 + 4 * ib);

        const int * qv = xq_base + 8 * P * u;
        const float dx = ds[u];
        int32_t ig0 = 0, ig1 = 0, iu0 = 0, iu1 = 0;
        int32_t lg0 = 0, lg1 = 0, lu0 = 0, lu1 = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint64_t gg = lds_g[((idxg >> (8 * k)) & 0xffu) | ((qh_g << (8 - 2 * k)) & 0x300u)];
            const uint32_t s1 = (sgg >> (8 * k)) & 0xffu;
            const int32_t cg0 = (int32_t) q4f_signed4((uint32_t) gg, s1);
            const int32_t cg1 = (int32_t) q4f_signed4((uint32_t) (gg >> 32), s1 >> 4);
            const int32_t xh0 = qv[2 * k], xh1 = qv[2 * k + 1];
            if (k < 2) { ig0 = dot4_i8_a(cg0, xh0, ig0); ig0 = dot4_i8_a(cg1, xh1, ig0); }
            else       { ig1 = dot4_i8_a(cg0, xh0, ig1); ig1 = dot4_i8_a(cg1, xh1, ig1); }
            if constexpr (P == 2) {
                const int32_t xl0 = qv[8 + 2 * k], xl1 = qv[8 + 2 * k + 1];
                if (k < 2) { lg0 = dot4_i8_a(cg0, xl0, lg0); lg0 = dot4_i8_a(cg1, xl1, lg0); }
                else       { lg1 = dot4_i8_a(cg0, xl0, lg1); lg1 = dot4_i8_a(cg1, xl1, lg1); }
            }
            const uint64_t gu = lds_g[((idxu >> (8 * k)) & 0xffu) | ((qh_u << (8 - 2 * k)) & 0x300u)];
            const uint32_t s2 = (sgu >> (8 * k)) & 0xffu;
            const int32_t cu0 = (int32_t) q4f_signed4((uint32_t) gu, s2);
            const int32_t cu1 = (int32_t) q4f_signed4((uint32_t) (gu >> 32), s2 >> 4);
            if (k < 2) { iu0 = dot4_i8_a(cu0, xh0, iu0); iu0 = dot4_i8_a(cu1, xh1, iu0); }
            else       { iu1 = dot4_i8_a(cu0, xh0, iu1); iu1 = dot4_i8_a(cu1, xh1, iu1); }
            if constexpr (P == 2) {
                const int32_t xl0 = qv[8 + 2 * k], xl1 = qv[8 + 2 * k + 1];
                if (k < 2) { lu0 = dot4_i8_a(cu0, xl0, lu0); lu0 = dot4_i8_a(cu1, xl1, lu0); }
                else       { lu1 = dot4_i8_a(cu0, xl0, lu1); lu1 = dot4_i8_a(cu1, xl1, lu1); }
            }
        }
        if constexpr (P == 2) {
            ig0 = 254 * ig0 + lg0; ig1 = 254 * ig1 + lg1;
            iu0 = 254 * iu0 + lu0; iu1 = 254 * iu1 + lu1;
        }
        accg += (dg * 0.25f * dx) * ((0.5f + (float)(sg_s & 15u)) * (float)ig0 + (0.5f + (float)(sg_s >> 4)) * (float)ig1);
        accu += (du * 0.25f * dx) * ((0.5f + (float)(su_s & 15u)) * (float)iu0 + (0.5f + (float)(su_s >> 4)) * (float)iu1);
    }
    const float sg = h16_sum_a(accg);
    const float su = h16_sum_a(accu);
    if (l == 0) g.y[(s0 + ju) * g.ldy + r] = q4x_silu(sg) * su;
}


// ============================================================================
// 8. IQ2_S & IQ1_S Multi-Expert LDS Loop (loads 8 KB grid ONCE per 8 rows!)
// ============================================================================
template <int P, int BT>
__global__ void __launch_bounds__(BT)
iq2_s_moe_gu_loop_entry(const q4a_moevf g, const q4_wdesc up) {
    __shared__ uint64_t lds_g[1024];
    for (int i = threadIdx.x; i < 1024; i += BT) lds_g[i] = iq2s_grid[i];
    __syncthreads();

    const q4a_mm & a = g.mm;
    const int t   = blockIdx.y;
    const int rho = threadIdx.x >> 4;
    const int l   = threadIdx.x & 15;
    const int r   = (BT / 16) * blockIdx.x + rho;
    if (r >= a.w.n_out || t >= a.T) return;

    const int n_in = a.w.n_in;
    const int nb   = n_in >> 5;
    const int xoff = P * (n_in >> 2);
    const uint64_t rb = a.w.row_bytes;
    const int64_t s0  = (int64_t) t * g.k0;
    const float * xr  = g.x + (int64_t) t * g.ldx;
    const int *   xq_base = (const int *) xr;
    const float * ds  = xr + xoff;

    for (int ju = 0; ju < g.k_il; ++ju) {
        const int e = g.sel[s0 + ju] >= 0 ? g.sel[s0 + ju] : 0;
        const uint8_t * bg = q4d_expert(a.w, e);
        const uint8_t * bu = q4d_expert(up, e);
        if (bg == nullptr || bu == nullptr) continue;
        const uint8_t * rowg = bg + (uint64_t) r * rb;
        const uint8_t * rowu = bu + (uint64_t) r * rb;
        float accg = 0.0f, accu = 0.0f;
        for (int u = l; u < nb; u += 16) {
            const int sb = u >> 3;
            const int ib = u & 7;
            const uint8_t * blkg = rowg + (uint64_t) sb * 82u;
            const uint8_t * blku = rowu + (uint64_t) sb * 82u;
            const float dg = h2f_a(ld_u16_a(blkg));
            const float du = h2f_a(ld_u16_a(blku));
            const uint32_t sg_s = blkg[74 + ib], qh_g = blkg[66 + ib];
            const uint32_t su_s = blku[74 + ib], qh_u = blku[66 + ib];
            const uint32_t idxg = ld_u32_a(blkg + 2 + 4 * ib), sgg = ld_u32_a(blkg + 34 + 4 * ib);
            const uint32_t idxu = ld_u32_a(blku + 2 + 4 * ib), sgu = ld_u32_a(blku + 34 + 4 * ib);
            const int * qv = xq_base + 8 * P * u;
            const float dx = ds[u];
            int32_t ig0 = 0, ig1 = 0, iu0 = 0, iu1 = 0;
            int32_t lg0 = 0, lg1 = 0, lu0 = 0, lu1 = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint64_t gg = lds_g[((idxg >> (8 * k)) & 0xffu) | ((qh_g << (8 - 2 * k)) & 0x300u)];
                const uint32_t s1 = (sgg >> (8 * k)) & 0xffu;
                const int32_t cg0 = (int32_t) q4f_signed4((uint32_t) gg, s1);
                const int32_t cg1 = (int32_t) q4f_signed4((uint32_t) (gg >> 32), s1 >> 4);
                const int32_t xh0 = qv[2 * k], xh1 = qv[2 * k + 1];
                if (k < 2) { ig0 = dot4_i8_a(cg0, xh0, ig0); ig0 = dot4_i8_a(cg1, xh1, ig0); }
                else       { ig1 = dot4_i8_a(cg0, xh0, ig1); ig1 = dot4_i8_a(cg1, xh1, ig1); }
                if constexpr (P == 2) {
                    const int32_t xl0 = qv[8 + 2 * k], xl1 = qv[8 + 2 * k + 1];
                    if (k < 2) { lg0 = dot4_i8_a(cg0, xl0, lg0); lg0 = dot4_i8_a(cg1, xl1, lg0); }
                    else       { lg1 = dot4_i8_a(cg0, xl0, lg1); lg1 = dot4_i8_a(cg1, xl1, lg1); }
                }
                const uint64_t gu = lds_g[((idxu >> (8 * k)) & 0xffu) | ((qh_u << (8 - 2 * k)) & 0x300u)];
                const uint32_t s2 = (sgu >> (8 * k)) & 0xffu;
                const int32_t cu0 = (int32_t) q4f_signed4((uint32_t) gu, s2);
                const int32_t cu1 = (int32_t) q4f_signed4((uint32_t) (gu >> 32), s2 >> 4);
                if (k < 2) { iu0 = dot4_i8_a(cu0, xh0, iu0); iu0 = dot4_i8_a(cu1, xh1, iu0); }
                else       { iu1 = dot4_i8_a(cu0, xh0, iu1); iu1 = dot4_i8_a(cu1, xh1, iu1); }
                if constexpr (P == 2) {
                    const int32_t xl0 = qv[8 + 2 * k], xl1 = qv[8 + 2 * k + 1];
                    if (k < 2) { lu0 = dot4_i8_a(cu0, xl0, lu0); lu0 = dot4_i8_a(cu1, xl1, lu0); }
                    else       { lu1 = dot4_i8_a(cu0, xl0, lu1); lu1 = dot4_i8_a(cu1, xl1, lu1); }
                }
            }
            if constexpr (P == 2) {
                ig0 = 254 * ig0 + lg0; ig1 = 254 * ig1 + lg1;
                iu0 = 254 * iu0 + lu0; iu1 = 254 * iu1 + lu1;
            }
            accg += (dg * 0.25f * dx) * ((0.5f + (float)(sg_s & 15u)) * (float)ig0 + (0.5f + (float)(sg_s >> 4)) * (float)ig1);
            accu += (du * 0.25f * dx) * ((0.5f + (float)(su_s & 15u)) * (float)iu0 + (0.5f + (float)(su_s >> 4)) * (float)iu1);
        }
        const float sg = h16_sum_a(accg);
        const float su = h16_sum_a(accu);
        if (l == 0) g.y[(s0 + ju) * g.ldy + r] = q4x_silu(sg) * su;
    }
}

template <int P, int BT>
__global__ void __launch_bounds__(BT)
iq1_s_moe_gu_loop_entry(const q4a_moevf g, const q4_wdesc up) {
    __shared__ uint32_t lds_g[2048];
    for (int i = threadIdx.x; i < 2048; i += BT) lds_g[i] = iq1s_grid_gpu[i];
    __syncthreads();

    const q4a_mm & a = g.mm;
    const int t   = blockIdx.y;
    const int rho = threadIdx.x >> 4;
    const int l   = threadIdx.x & 15;
    const int r   = (BT / 16) * blockIdx.x + rho;
    if (r >= a.w.n_out || t >= a.T) return;

    const int n_in = a.w.n_in;
    const int nb   = n_in >> 5;
    const int xoff = P * (n_in >> 2);
    const uint64_t rb = a.w.row_bytes;
    const int64_t s0  = (int64_t) t * g.k0;
    const float * xr  = g.x + (int64_t) t * g.ldx;
    const int *   xq_base = (const int *) xr;
    const float * ds  = xr + xoff;

    for (int ju = 0; ju < g.k_il; ++ju) {
        const int e = g.sel[s0 + ju] >= 0 ? g.sel[s0 + ju] : 0;
        const uint8_t * bg = q4d_expert(a.w, e);
        const uint8_t * bu = q4d_expert(up, e);
        if (bg == nullptr || bu == nullptr) continue;
        const uint8_t * rowg = bg + (uint64_t) r * rb;
        const uint8_t * rowu = bu + (uint64_t) r * rb;
        float accg = 0.0f, accu = 0.0f;
        for (int u = l; u < nb; u += 16) {
            const int sb = u >> 3;
            const int ib = u & 7;
            const uint8_t * blkg = rowg + (uint64_t) sb * 50u;
            const uint8_t * blku = rowu + (uint64_t) sb * 50u;
            const float dg = q4f_h16(blkg);
            const float du = q4f_h16(blku);
            const uint32_t hg = q4q_ld16(blkg + 34 + 2 * ib);
            const uint32_t hu = q4q_ld16(blku + 34 + 2 * ib);
            const float scg = dg * (float) (int) (2u * ((hg >> 12) & 7u) + 1u) * 0.125f;
            const float scu = du * (float) (int) (2u * ((hu >> 12) & 7u) + 1u) * 0.125f;
            const bool negg = (hg & 0x8000u) != 0u;
            const bool negu = (hu & 0x8000u) != 0u;
            const uint32_t idxg = q4q_ld32h(blkg + 2 + 4 * ib);
            const uint32_t idxu = q4q_ld32h(blku + 2 + 4 * ib);
            const int * qv = xq_base + 8 * P * u;
            const float dx = ds[u];
            int32_t ig = 0, iu = 0, lg = 0, lu = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t gg = lds_g[((idxg >> (8 * k)) & 0xffu) | (((hg >> (3 * k)) & 7u) << 8)];
                const int32_t cg0 = (int32_t) q4f_iq1_codes((gg << 3) & 0x78787878u, negg);
                const int32_t cg1 = (int32_t) q4f_iq1_codes((gg >> 1) & 0x78787878u, negg);
                const int32_t xh0 = qv[2 * k], xh1 = qv[2 * k + 1];
                ig = dot4_i8_a(cg0, xh0, ig); ig = dot4_i8_a(cg1, xh1, ig);
                if constexpr (P == 2) {
                    const int32_t xl0 = qv[8 + 2 * k], xl1 = qv[8 + 2 * k + 1];
                    lg = dot4_i8_a(cg0, xl0, lg); lg = dot4_i8_a(cg1, xl1, lg);
                }
                const uint32_t gu = lds_g[((idxu >> (8 * k)) & 0xffu) | (((hu >> (3 * k)) & 7u) << 8)];
                const int32_t cu0 = (int32_t) q4f_iq1_codes((gu << 3) & 0x78787878u, negu);
                const int32_t cu1 = (int32_t) q4f_iq1_codes((gu >> 1) & 0x78787878u, negu);
                iu = dot4_i8_a(cu0, xh0, iu); iu = dot4_i8_a(cu1, xh1, iu);
                if constexpr (P == 2) {
                    const int32_t xl0 = qv[8 + 2 * k], xl1 = qv[8 + 2 * k + 1];
                    lu = dot4_i8_a(cu0, xl0, lu); lu = dot4_i8_a(cu1, xl1, lu);
                }
            }
            if constexpr (P == 2) {
                ig = 254 * ig + lg;
                iu = 254 * iu + lu;
            }
            accg += (scg * dx) * (float) ig;
            accu += (scu * dx) * (float) iu;
        }
        const float sg = h16_sum_a(accg);
        const float su = h16_sum_a(accu);
        if (l == 0) g.y[(s0 + ju) * g.ldy + r] = q4x_silu(sg) * su;
    }
}

// ============================================================================
// 9. Fused Shared-Expert Q4_0 gate + up + SwiGLU (LDS int8 quant, 1 launch!)
// ============================================================================
template <int BT>
__global__ void __launch_bounds__(BT)
agnes_shexp_gu_swiglu_q4_0_entry(const q4a_mm gate, const q4a_mm up, float * __restrict__ y) {
    __shared__ int32_t s_xq[640];
    __shared__ float   s_dx[80];
    __shared__ float   s_xs[80];
    const int tid  = threadIdx.x;
    const int t    = blockIdx.y;
    const int w32  = tid >> 5;
    const int lane = tid & 31;
    const int nb   = gate.w.n_in >> 5;
    const float * xr = gate.x + (int64_t) t * gate.ldx;

    for (int blk = w32; blk < nb; blk += 8) {
        const float v = xr[blk * 32 + lane];
        float am = fabsf(v);
        am = fmaxf(am, __shfl_xor(am, 16, 32));
        am = fmaxf(am, __shfl_xor(am, 8, 32));
        am = fmaxf(am, __shfl_xor(am, 4, 32));
        am = fmaxf(am, __shfl_xor(am, 2, 32));
        am = fmaxf(am, __shfl_xor(am, 1, 32));
        const float d  = am > 0.0f ? (am / 127.0f) : 0.0f;
        const float id = am > 0.0f ? (127.0f / am) : 0.0f;
        const int32_t q = max(-127, min(127, (int) rintf(v * id)));
        int32_t qs = q;
        qs += __shfl_xor(qs, 16, 32);
        qs += __shfl_xor(qs, 8, 32);
        qs += __shfl_xor(qs, 4, 32);
        qs += __shfl_xor(qs, 2, 32);
        qs += __shfl_xor(qs, 1, 32);
        const int32_t b0 = (q & 0xff) |
                           ((__shfl_down(q, 1, 32) & 0xff) << 8) |
                           ((__shfl_down(q, 2, 32) & 0xff) << 16) |
                           ((__shfl_down(q, 3, 32) & 0xff) << 24);
        if ((lane & 3) == 0) s_xq[blk * 8 + (lane >> 2)] = b0;
        if (lane == 0) { s_dx[blk] = d; s_xs[blk] = (float) (8 * qs); }
    }
    __syncthreads();

    const int r = (blockIdx.x * 16) + (tid >> 4);
    const int l = tid & 15;
    if (r >= gate.w.n_out) return;
    const uint8_t * rg = gate.w.data + (uint64_t) r * gate.w.row_bytes;
    const uint8_t * ru = up.w.data   + (uint64_t) r * up.w.row_bytes;
    float accg = 0.0f, accu = 0.0f;
    for (int b = l; b < nb; b += 16) {
        const uint8_t * bg = rg + (uint64_t) b * 18u;
        const uint8_t * bu = ru + (uint64_t) b * 18u;
        const float dg = h2f_a(ld_u16_a(bg));
        const float du = h2f_a(ld_u16_a(bu));
        const uint32_t g0 = ld_u32_a(bg + 2), g1 = ld_u32_a(bg + 6), g2 = ld_u32_a(bg + 10), g3 = ld_u32_a(bg + 14);
        const uint32_t u0 = ld_u32_a(bu + 2), u1 = ld_u32_a(bu + 6), u2 = ld_u32_a(bu + 10), u3 = ld_u32_a(bu + 14);
        const int32_t * xp = s_xq + b * 8;
        int32_t ig = 0, iu = 0;
        ig = dot4_iu8_a(g0 & 0x0f0f0f0fu, xp[0], ig); ig = dot4_iu8_a((g0 >> 4) & 0x0f0f0f0fu, xp[4], ig);
        ig = dot4_iu8_a(g1 & 0x0f0f0f0fu, xp[1], ig); ig = dot4_iu8_a((g1 >> 4) & 0x0f0f0f0fu, xp[5], ig);
        ig = dot4_iu8_a(g2 & 0x0f0f0f0fu, xp[2], ig); ig = dot4_iu8_a((g2 >> 4) & 0x0f0f0f0fu, xp[6], ig);
        ig = dot4_iu8_a(g3 & 0x0f0f0f0fu, xp[3], ig); ig = dot4_iu8_a((g3 >> 4) & 0x0f0f0f0fu, xp[7], ig);
        iu = dot4_iu8_a(u0 & 0x0f0f0f0fu, xp[0], iu); iu = dot4_iu8_a((u0 >> 4) & 0x0f0f0f0fu, xp[4], iu);
        iu = dot4_iu8_a(u1 & 0x0f0f0f0fu, xp[1], iu); iu = dot4_iu8_a((u1 >> 4) & 0x0f0f0f0fu, xp[5], iu);
        iu = dot4_iu8_a(u2 & 0x0f0f0f0fu, xp[2], iu); iu = dot4_iu8_a((u2 >> 4) & 0x0f0f0f0fu, xp[6], iu);
        iu = dot4_iu8_a(u3 & 0x0f0f0f0fu, xp[3], iu); iu = dot4_iu8_a((u3 >> 4) & 0x0f0f0f0fu, xp[7], iu);
        const float dx = s_dx[b], xs = s_xs[b];
        accg += (dg * dx) * ((float) ig - xs);
        accu += (du * dx) * ((float) iu - xs);
    }
    const float sg = h16_sum_a(accg);
    const float su = h16_sum_a(accu);
    if (l == 0) y[(int64_t) t * gate.w.n_out + r] = q4x_silu(sg) * su;
}

inline bool try_launch_shexp_gu_q4_0(q4g_stream_t s, const q4a_mm & gate, const q4a_mm & up, float * y) {
    if (!enabled() || gate.w.type != q4::T_Q4_0 || up.w.type != q4::T_Q4_0) return false;
    if (gate.w.n_in != up.w.n_in || gate.w.n_out != up.w.n_out || gate.x != up.x || gate.ldx != up.ldx) return false;
    if (gate.T < 1 || gate.T > 8 || gate.w.n_in <= 0 || (gate.w.n_in & 31) != 0 || gate.w.n_in > 2560) return false;
    if (gate.epi != q4_epi_none || up.epi != q4_epi_none || gate.cols != nullptr || up.cols != nullptr) return false;
    static const bool on = []() {
        const char * e = std::getenv("MAYA_AGNES_SHEXP_FUSE");
        return e == nullptr || *e == '\0' || std::atoi(e) != 0;
    }();
    if (!on) return false;
    const unsigned gx = (unsigned) ((gate.w.n_out + 15) / 16);
    auto * ks = &agnes_shexp_gu_swiglu_q4_0_entry<256>;
    Q4_LAUNCH(ks, dim3(gx, (unsigned) gate.T, 1u), dim3(256u), 0u, s, gate, up, y);
    return true;
}

inline bool try_launch_iq2_s_up(q4g_stream_t s, const q4a_moevf & g, const q4_wdesc & up, int prec) {
    if (!enabled() || g.mm.w.type != q4::T_IQ2_S || up.type != q4::T_IQ2_S) return false;
    if (g.mm.T < 1 || g.mm.T > 8 || g.k_il <= 0 || (g.mm.w.n_in & 255) != 0) return false;
    static const bool loop_on = []() {
        const char * e = std::getenv("MAYA_AGNES_IQ_LOOP");
        return e == nullptr || *e == '\0' || std::atoi(e) != 0;
    }();
    const unsigned gx = (unsigned)((g.mm.w.n_out + 7) / 8);
    if (loop_on) {
        void (*kl)(const q4a_moevf, const q4_wdesc) = prec == 2 ? &iq2_s_moe_gu_loop_entry<2, 128> : &iq2_s_moe_gu_loop_entry<1, 128>;
        Q4_LAUNCH(kl, dim3(gx, (unsigned) g.mm.T, 1u), dim3(128u), 0u, s, g, up);
    } else {
        const dim3 grid(gx, (unsigned)(g.mm.T * g.k_il), 1u);
        void (*k)(const q4a_moevf, const q4_wdesc) = prec == 2 ? &iq2_s_moe_gu_lds_entry<2, 128> : &iq2_s_moe_gu_lds_entry<1, 128>;
        Q4_LAUNCH(k, grid, dim3(128u), 0u, s, g, up);
    }
    return true;
}


// ============================================================================
// 7. IQ1_S (T19) LDS-Codebook STREAM_G MoE Gate+Up+SwiGLU (caches 8 KB
//    iq1s_grid_gpu once in LDS per CTA, eliminates global LUT reads!)
// ============================================================================
template <int P, int BT>
__global__ void __launch_bounds__(BT)
iq1_s_moe_gu_lds_entry(const q4a_moevf g, const q4_wdesc up) {
    __shared__ uint32_t lds_g[2048];
    for (int i = threadIdx.x; i < 2048; i += BT) lds_g[i] = iq1s_grid_gpu[i];
    __syncthreads();

    const q4a_mm & a = g.mm;
    const int t   = blockIdx.y / g.k_il;
    const int ju  = blockIdx.y - t * g.k_il;
    const int rho = threadIdx.x >> 4;
    const int l   = threadIdx.x & 15;
    const int r   = (BT / 16) * blockIdx.x + rho;
    if (r >= a.w.n_out || t >= a.T) return;

    const int64_t s0 = (int64_t) t * g.k0;
    const int e = g.sel[s0 + ju] >= 0 ? g.sel[s0 + ju] : 0;
    const uint8_t * bg = q4d_expert(a.w, e);
    const uint8_t * bu = q4d_expert(up, e);
    if (bg == nullptr || bu == nullptr) return;

    const int n_in = a.w.n_in;
    const int nb   = n_in >> 5;
    const int xoff = P * (n_in >> 2);
    const uint64_t rb = a.w.row_bytes;
    const uint8_t * rowg = bg + (uint64_t) r * rb;
    const uint8_t * rowu = bu + (uint64_t) r * rb;
    const float * xr = g.x + (int64_t) t * g.ldx;
    const int *   xq_base = (const int *) xr;
    const float * ds = xr + xoff;

    float accg = 0.0f, accu = 0.0f;
    for (int u = l; u < nb; u += 16) {
        const int sb = u >> 3;
        const int ib = u & 7;
        const uint8_t * blkg = rowg + (uint64_t) sb * 50u;
        const uint8_t * blku = rowu + (uint64_t) sb * 50u;
        const float dg = q4f_h16(blkg);
        const float du = q4f_h16(blku);
        const uint32_t hg = q4q_ld16(blkg + 34 + 2 * ib);
        const uint32_t hu = q4q_ld16(blku + 34 + 2 * ib);
        const float scg = dg * (float) (int) (2u * ((hg >> 12) & 7u) + 1u) * 0.125f;
        const float scu = du * (float) (int) (2u * ((hu >> 12) & 7u) + 1u) * 0.125f;
        const bool negg = (hg & 0x8000u) != 0u;
        const bool negu = (hu & 0x8000u) != 0u;
        const uint32_t idxg = q4q_ld32h(blkg + 2 + 4 * ib);
        const uint32_t idxu = q4q_ld32h(blku + 2 + 4 * ib);

        const int * qv = xq_base + 8 * P * u;
        const float dx = ds[u];
        int32_t ig = 0, iu = 0, lg = 0, lu = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t gg = lds_g[((idxg >> (8 * k)) & 0xffu) | (((hg >> (3 * k)) & 7u) << 8)];
            const int32_t cg0 = (int32_t) q4f_iq1_codes((gg << 3) & 0x78787878u, negg);
            const int32_t cg1 = (int32_t) q4f_iq1_codes((gg >> 1) & 0x78787878u, negg);
            const int32_t xh0 = qv[2 * k], xh1 = qv[2 * k + 1];
            ig = dot4_i8_a(cg0, xh0, ig); ig = dot4_i8_a(cg1, xh1, ig);
            if constexpr (P == 2) {
                const int32_t xl0 = qv[8 + 2 * k], xl1 = qv[8 + 2 * k + 1];
                lg = dot4_i8_a(cg0, xl0, lg); lg = dot4_i8_a(cg1, xl1, lg);
            }
            const uint32_t gu = lds_g[((idxu >> (8 * k)) & 0xffu) | (((hu >> (3 * k)) & 7u) << 8)];
            const int32_t cu0 = (int32_t) q4f_iq1_codes((gu << 3) & 0x78787878u, negu);
            const int32_t cu1 = (int32_t) q4f_iq1_codes((gu >> 1) & 0x78787878u, negu);
            iu = dot4_i8_a(cu0, xh0, iu); iu = dot4_i8_a(cu1, xh1, iu);
            if constexpr (P == 2) {
                const int32_t xl0 = qv[8 + 2 * k], xl1 = qv[8 + 2 * k + 1];
                lu = dot4_i8_a(cu0, xl0, lu); lu = dot4_i8_a(cu1, xl1, lu);
            }
        }
        if constexpr (P == 2) {
            ig = 254 * ig + lg;
            iu = 254 * iu + lu;
        }
        accg += (scg * dx) * (float) ig;
        accu += (scu * dx) * (float) iu;
    }
    const float sg = h16_sum_a(accg);
    const float su = h16_sum_a(accu);
    if (l == 0) g.y[(s0 + ju) * g.ldy + r] = q4x_silu(sg) * su;
}

inline bool try_launch_iq1_s_up(q4g_stream_t s, const q4a_moevf & g, const q4_wdesc & up, int prec) {
    if (!enabled() || g.mm.w.type != q4::T_IQ1_S || up.type != q4::T_IQ1_S) return false;
    if (g.mm.T < 1 || g.mm.T > 8 || g.k_il <= 0 || (g.mm.w.n_in & 255) != 0) return false;
    static const bool on = []() {
        const char * e = std::getenv("MAYA_AGNES_IQ1S_LDS");
        return e == nullptr || *e == '\0' || std::atoi(e) != 0;
    }();
    if (!on) return false;
    static const bool loop_on = []() {
        const char * e = std::getenv("MAYA_AGNES_IQ_LOOP");
        return e == nullptr || *e == '\0' || std::atoi(e) != 0;
    }();
    const unsigned gx = (unsigned)((g.mm.w.n_out + 7) / 8);
    if (loop_on) {
        void (*kl)(const q4a_moevf, const q4_wdesc) = prec == 2 ? &iq1_s_moe_gu_loop_entry<2, 128> : &iq1_s_moe_gu_loop_entry<1, 128>;
        Q4_LAUNCH(kl, dim3(gx, (unsigned) g.mm.T, 1u), dim3(128u), 0u, s, g, up);
    } else {
        const dim3 grid(gx, (unsigned)(g.mm.T * g.k_il), 1u);
        void (*k)(const q4a_moevf, const q4_wdesc) = prec == 2 ? &iq1_s_moe_gu_lds_entry<2, 128> : &iq1_s_moe_gu_lds_entry<1, 128>;
        Q4_LAUNCH(k, grid, dim3(128u), 0u, s, g, up);
    }
    return true;
}

}  // namespace q4_agnes
#endif
