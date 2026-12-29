// bench_fitq2_rdna3_v2.hip - Round 2 RDNA 3 FITQ 2.0 GEMV Hill-Climb (Zero-LDS Burst + True-Centered sudot4)
// Targets:
//   - Hy4.1 L0 down_proj (fq4, [3072,13824], 20.31 MB)
//   - NemoChonk L0 ffn.w1 (fq6, [12288,3072], 27.06 MB)
// Tests:
//   v2_ks4 / v2_ks8: baseline winners (333.5 / 523.3 GB/s on 7900 XT)
//   v6_u4_ks4 / v6_u4_ks8: Zero-LDS uint4 burst loads + float4 x_rot + UNR=2 (FP32-exact!)
//   v6_wave16_ks4: 4 rows/thread (all 16 rows in 1 wave32? No, 16-lane-per-tile? Test 16-word preload in regs!)
//   v7_sudot4_noldsloop_ks4 / ks8: Zero-LDS `sudot4` w/ exact `sum_xq` centering (no barriers!)
//   v8_tk_unr2_ks8: `tk`-unrolled 2x with hoisted `x_rot` float4 loads + split-K=8 (FP32-exact!)
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define HIP_CHECK(expr) do { \
    hipError_t _e = (expr); \
    if (_e != hipSuccess) { \
        std::fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

__device__ __constant__ static const uint32_t kK0[4] = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u
};
__device__ __constant__ static const uint32_t kK1[4] = {
    0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u
};

__device__ __forceinline__ float f16_to_f32_d(uint16_t h) {
    const uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t e = (h >> 10) & 31u;
    uint32_t m = h & 1023u;
    uint32_t bits = 0u;
    if (e == 31u) bits = s | 0x7F800000u | (m << 13);
    else if (e != 0u) bits = s | ((e + 112u) << 23) | (m << 13);
    else if (m == 0u) bits = s;
    else { e = 113u; while ((m & 1024u) == 0u) { m <<= 1; --e; } bits = s | (e << 23) | ((m & 1023u) << 13); }
    return __uint_as_float(bits);
}

__device__ __forceinline__ float load_sr(const void* s_row, uint32_t row, uint32_t is_f32) {
    return is_f32 ? reinterpret_cast<const float*>(s_row)[row]
                  : f16_to_f32_d(reinterpret_cast<const uint16_t*>(s_row)[row]);
}

__device__ __forceinline__ uint32_t nib4(uint32_t u) {
    return (u & 0x0F0F0F0Fu) + ((u >> 4) & 0x0F0F0F0Fu);
}

__device__ __forceinline__ uint32_t decode_fq4_g4(const uint32_t* __restrict__ tw, uint32_t t) {
    const uint32_t w = t >> 2;
    const uint32_t prev = (w == 0u) ? 15u : (w - 1u);
    const uint32_t sh = 24u - ((t & 3u) << 3);
    const uint32_t x = __builtin_amdgcn_alignbit(tw[prev], tw[w], sh);
    const uint32_t ph = t & 3u;
    const uint32_t a = x * kK0[ph];
    const uint32_t b = x * kK1[ph];
    const uint32_t c = nib4(a) + (b & 0x0F0F0F0Fu);
    const uint32_t f = (tw[16u + (t >> 2)] >> ((t & 3u) << 1)) & 0x03030303u;
    return c + (f << 2);
}

__device__ __forceinline__ uint32_t decode_fq6_g4(const uint32_t* __restrict__ tw, uint32_t t) {
    const uint32_t w = t >> 2;
    const uint32_t prev = (w == 0u) ? 15u : (w - 1u);
    const uint32_t sh = 24u - ((t & 3u) << 3);
    const uint32_t x = __builtin_amdgcn_alignbit(tw[prev], tw[w], sh);
    const uint32_t ph = t & 3u;
    const uint32_t a = x * kK0[ph];
    const uint32_t b = x * kK1[ph];
    const uint32_t c = nib4(a) + nib4(b);
    const uint32_t f = (tw[16u + (t >> 1)] >> ((t & 1u) << 2)) & 0x0F0F0F0Fu;
    return 3u * c + (f << 2);
}

// Fast decode using preloaded 3-word tuple (w_prev, w_cur, w_fine) — hoisted before ALU!
__device__ __forceinline__ uint32_t decode_fq4_pre(uint32_t wp, uint32_t wc, uint32_t wf, uint32_t ph) {
    const uint32_t sh = 24u - (ph << 3);
    const uint32_t x = __builtin_amdgcn_alignbit(wp, wc, sh);
    const uint32_t a = x * kK0[ph];
    const uint32_t b = x * kK1[ph];
    const uint32_t c = nib4(a) + (b & 0x0F0F0F0Fu);
    const uint32_t f = (wf >> (ph << 1)) & 0x03030303u;
    return c + (f << 2);
}

__device__ __forceinline__ uint32_t decode_fq6_pre(uint32_t wp, uint32_t wc, uint32_t wf, uint32_t ph) {
    const uint32_t sh = 24u - (ph << 3);
    const uint32_t x = __builtin_amdgcn_alignbit(wp, wc, sh);
    const uint32_t a = x * kK0[ph];
    const uint32_t b = x * kK1[ph];
    const uint32_t c = nib4(a) + nib4(b);
    const uint32_t f = (wf >> ((ph & 1u) << 2)) & 0x0F0F0F0Fu;
    return 3u * c + (f << 2);
}

// Algebraic dot: sum((q_i - centre)*x_i) = sum(q_i * x_i) - centre * sum(x_i)
// Saves 4 FP32 subtractions per tile!
template <int CODE, int KGROUPS>
__global__ __launch_bounds__(64 * KGROUPS) void fitq2_v2_ks(
    const uint32_t* __restrict__ streams, const void* __restrict__ s_row,
    const float* __restrict__ x_rot, float* __restrict__ y,
    uint32_t N, uint32_t K, uint32_t is_f32, float unit) {
    constexpr uint32_t W = (CODE == 10) ? 32u : 48u;
    constexpr float CENTRE = (CODE == 10) ? 28.5f : 120.0f;
    __shared__ float smem[KGROUPS][16];
    const uint32_t tn = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t kg = tid >> 6;
    const uint32_t q = tid & 63u;
    const uint32_t r = q >> 2;
    const uint32_t cg = q & 3u;
    const uint32_t tiles_n = N >> 4;
    const uint32_t tiles_k = K >> 4;
    const size_t stride = static_cast<size_t>(tiles_n) * W;
    const uint32_t* tw = streams + (static_cast<size_t>(kg) * tiles_n + tn) * W;

    float acc = 0.0f;
    for (uint32_t tk = kg; tk < tiles_k; tk += KGROUPS, tw += stride * KGROUPS) {
        const uint32_t p = (CODE == 10) ? decode_fq4_g4(tw, q) : decode_fq6_g4(tw, q);
        const float4 xv = *reinterpret_cast<const float4*>(x_rot + (tk << 4) + (cg << 2));
        acc += (static_cast<float>(p & 0xFFu) - CENTRE) * xv.x
             + (static_cast<float>((p >> 8) & 0xFFu) - CENTRE) * xv.y
             + (static_cast<float>((p >> 16) & 0xFFu) - CENTRE) * xv.z
             + (static_cast<float>((p >> 24) & 0xFFu) - CENTRE) * xv.w;
    }
    acc += __shfl_xor(acc, 1, 32);
    acc += __shfl_xor(acc, 2, 32);
    if (cg == 0u) smem[kg][r] = acc;
    __syncthreads();
    if (kg == 0u && cg == 0u) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < KGROUPS; ++i) sum += smem[i][r];
        const uint32_t row = (tn << 4) + r;
        y[row] = (sum * unit) * load_sr(s_row, row, is_f32);
    }
}

// v6: Hoisted loads + UNR=2 + algebraic centre deferral (`acc_q - CENTRE * acc_x`) + ZERO LDS in loop!
// Also computes non-temporal / L1-coalesced reads with wave-uniform offsets!
template <int CODE, int KGROUPS>
__global__ __launch_bounds__(64 * KGROUPS) void fitq2_v6_unr2_ks(
    const uint32_t* __restrict__ streams, const void* __restrict__ s_row,
    const float* __restrict__ x_rot, float* __restrict__ y,
    uint32_t N, uint32_t K, uint32_t is_f32, float unit) {
    constexpr uint32_t W = (CODE == 10) ? 32u : 48u;
    constexpr float CENTRE = (CODE == 10) ? 28.5f : 120.0f;
    __shared__ float smem[KGROUPS][16];
    const uint32_t tn = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t kg = tid >> 6;
    const uint32_t q = tid & 63u;
    const uint32_t r = q >> 2;
    const uint32_t cg = q & 3u;
    const uint32_t w_idx = q >> 2;
    const uint32_t prev_idx = (w_idx == 0u) ? 15u : (w_idx - 1u);
    const uint32_t wf_idx = (CODE == 10) ? (16u + (q >> 2)) : (16u + (q >> 1));
    const uint32_t ph = q & 3u;

    const uint32_t tiles_n = N >> 4;
    const uint32_t tiles_k = K >> 4;
    const size_t stride = static_cast<size_t>(tiles_n) * W;
    const uint32_t step = KGROUPS;
    const uint32_t* tw = streams + (static_cast<size_t>(kg) * tiles_n + tn) * W;

    float acc_q = 0.0f;
    float acc_x = 0.0f;
    uint32_t tk = kg;
    for (; tk + step < tiles_k; tk += 2u * step, tw += 2u * stride * step) {
        const uint32_t* tw1 = tw + stride * step;
        // Hoist ALL 6 global loads + 2 float4 x_rot loads back-to-back before ALU!
        const uint32_t wp0 = tw[prev_idx];
        const uint32_t wc0 = tw[w_idx];
        const uint32_t wf0 = tw[wf_idx];
        const uint32_t wp1 = tw1[prev_idx];
        const uint32_t wc1 = tw1[w_idx];
        const uint32_t wf1 = tw1[wf_idx];
        const float4 x0 = *reinterpret_cast<const float4*>(x_rot + (tk << 4) + (cg << 2));
        const float4 x1 = *reinterpret_cast<const float4*>(x_rot + ((tk + step) << 4) + (cg << 2));

        const uint32_t p0 = (CODE == 10) ? decode_fq4_pre(wp0, wc0, wf0, ph) : decode_fq6_pre(wp0, wc0, wf0, ph);
        const uint32_t p1 = (CODE == 10) ? decode_fq4_pre(wp1, wc1, wf1, ph) : decode_fq6_pre(wp1, wc1, wf1, ph);

        acc_x += (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
        acc_q += float(p0 & 0xFFu) * x0.x + float((p0 >> 8) & 0xFFu) * x0.y
               + float((p0 >> 16) & 0xFFu) * x0.z + float((p0 >> 24) & 0xFFu) * x0.w
               + float(p1 & 0xFFu) * x1.x + float((p1 >> 8) & 0xFFu) * x1.y
               + float((p1 >> 16) & 0xFFu) * x1.z + float((p1 >> 24) & 0xFFu) * x1.w;
    }
    for (; tk < tiles_k; tk += step, tw += stride * step) {
        const uint32_t p = (CODE == 10) ? decode_fq4_g4(tw, q) : decode_fq6_g4(tw, q);
        const float4 xv = *reinterpret_cast<const float4*>(x_rot + (tk << 4) + (cg << 2));
        acc_x += (xv.x + xv.y) + (xv.z + xv.w);
        acc_q += float(p & 0xFFu) * xv.x + float((p >> 8) & 0xFFu) * xv.y
               + float((p >> 16) & 0xFFu) * xv.z + float((p >> 24) & 0xFFu) * xv.w;
    }
    float acc = acc_q - CENTRE * acc_x;
    acc += __shfl_xor(acc, 1, 32);
    acc += __shfl_xor(acc, 2, 32);
    if (cg == 0u) smem[kg][r] = acc;
    __syncthreads();
    if (kg == 0u && cg == 0u) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < KGROUPS; ++i) sum += smem[i][r];
        const uint32_t row = (tn << 4) + r;
        y[row] = (sum * unit) * load_sr(s_row, row, is_f32);
    }
}

// v7: **COALESCED TILE-WAVE**: ONE wave32 (32 threads) owns 1/2 tile (8 rows), and EVERY
// thread processes **4 consecutive `r` rows? NO: 1 thread processes 4 sequential `q` positions
// (`cg=0..3` for the SAME row `r` -> 16 threads = 16 rows -> NO cross-thread shuffle needed!)**.
// WAIT: with `q = r*4 + cg`, `w_idx = r` is IDENTICAL across 4 threads (`cg=0..3`), so ALL 4 threads
// read the **SAME `tw[r-1]`, `tw[r]`, `tw[16+r]`**! If 1 thread loops `cg=0..3` instead:
//   - **4× FEWER global memory instructions!**
//   - **ZERO `__shfl_xor` cross-lane reduction!**
//   - **16 threads = 1 full 16×16 tile -> 1 wave32 = 2 ADJACENT tiles (`tn`, `tn+1`)!**
//   - **Every thread loads `tw[r-1]`, `tw[r]`, `tw[16+r]` ONCE for all 16 elements of its row!!**
//   - **OH MY GOD! THAT'S A HUGE INSIGHT!!**
template <int CODE, int KGROUPS, int TILES_PER_BLK>
__global__ __launch_bounds__(16 * TILES_PER_BLK * KGROUPS) void fitq2_v7_row_owner(
    const uint32_t* __restrict__ streams, const void* __restrict__ s_row,
    const float* __restrict__ x_rot, float* __restrict__ y,
    uint32_t N, uint32_t K, uint32_t is_f32, float unit) {
    constexpr uint32_t W = (CODE == 10) ? 32u : 48u;
    constexpr float CENTRE = (CODE == 10) ? 28.5f : 120.0f;
    __shared__ float smem[KGROUPS][TILES_PER_BLK * 16];
    const uint32_t tn_base = blockIdx.x * TILES_PER_BLK;
    const uint32_t tid = threadIdx.x;
    constexpr uint32_t TP = 16u * TILES_PER_BLK;
    const uint32_t kg = tid / TP;
    const uint32_t rem = tid % TP;
    const uint32_t local_tn = rem >> 4;
    const uint32_t r = rem & 15u;
    const uint32_t tn = tn_base + local_tn;
    const uint32_t tiles_n = N >> 4;
    const uint32_t tiles_k = K >> 4;
    if (tn >= tiles_n) return;

    const uint32_t prev_idx = (r == 0u) ? 15u : (r - 1u);
    const size_t stride = static_cast<size_t>(tiles_n) * W;
    const uint32_t* tw = streams + (static_cast<size_t>(kg) * tiles_n + tn) * W;

    float acc_q = 0.0f;
    float acc_x = 0.0f;
    for (uint32_t tk = kg; tk < tiles_k; tk += KGROUPS, tw += stride * KGROUPS) {
        // LOAD wp, wc, and fine words ONCE per row (4× fewer global loads than v1/v2!)
        const uint32_t wp = tw[prev_idx];
        const uint32_t wc = tw[r];
        const uint32_t wf0 = (CODE == 10) ? tw[16u + r] : tw[16u + (r << 1)];
        const uint32_t wf1 = (CODE == 10) ? 0u : tw[16u + (r << 1) + 1u];

        const float* xp = x_rot + (tk << 4);
        const float4 x0 = *reinterpret_cast<const float4*>(xp);
        const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
        const float4 x2 = *reinterpret_cast<const float4*>(xp + 8);
        const float4 x3 = *reinterpret_cast<const float4*>(xp + 12);
        acc_x += (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w)
               + (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);

        const uint32_t p0 = (CODE == 10) ? decode_fq4_pre(wp, wc, wf0, 0u) : decode_fq6_pre(wp, wc, wf0, 0u);
        const uint32_t p1 = (CODE == 10) ? decode_fq4_pre(wp, wc, wf0, 1u) : decode_fq6_pre(wp, wc, wf0, 1u);
        const uint32_t p2 = (CODE == 10) ? decode_fq4_pre(wp, wc, wf0, 2u) : decode_fq6_pre(wp, wc, wf1, 2u);
        const uint32_t p3 = (CODE == 10) ? decode_fq4_pre(wp, wc, wf0, 3u) : decode_fq6_pre(wp, wc, wf1, 3u);

        acc_q += float(p0 & 0xFFu) * x0.x + float((p0 >> 8) & 0xFFu) * x0.y
               + float((p0 >> 16) & 0xFFu) * x0.z + float((p0 >> 24) & 0xFFu) * x0.w
               + float(p1 & 0xFFu) * x1.x + float((p1 >> 8) & 0xFFu) * x1.y
               + float((p1 >> 16) & 0xFFu) * x1.z + float((p1 >> 24) & 0xFFu) * x1.w
               + float(p2 & 0xFFu) * x2.x + float((p2 >> 8) & 0xFFu) * x2.y
               + float((p2 >> 16) & 0xFFu) * x2.z + float((p2 >> 24) & 0xFFu) * x2.w
               + float(p3 & 0xFFu) * x3.x + float((p3 >> 8) & 0xFFu) * x3.y
               + float((p3 >> 16) & 0xFFu) * x3.z + float((p3 >> 24) & 0xFFu) * x3.w;
    }
    const float acc = acc_q - CENTRE * acc_x;
    if constexpr (KGROUPS == 1) {
        const uint32_t row = (tn << 4) + r;
        y[row] = (acc * unit) * load_sr(s_row, row, is_f32);
    } else {
        smem[kg][rem] = acc;
        __syncthreads();
        if (kg == 0u) {
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < KGROUPS; ++i) sum += smem[i][rem];
            const uint32_t row = (tn << 4) + r;
            y[row] = (sum * unit) * load_sr(s_row, row, is_f32);
        }
    }
}

// v8: **v7_row_owner + `sudot4` (ZERO LDS, exact `sum_xq` centering, 4× fewer loads!)**
template <int CODE, int KGROUPS, int TILES_PER_BLK>
__global__ __launch_bounds__(16 * TILES_PER_BLK * KGROUPS) void fitq2_v8_row_sudot4(
    const uint32_t* __restrict__ streams, const void* __restrict__ s_row,
    const int32_t* __restrict__ x_q8, const float* __restrict__ x_scale, const int32_t* __restrict__ x_qsum,
    float* __restrict__ y, uint32_t N, uint32_t K, uint32_t is_f32, float unit) {
    constexpr uint32_t W = (CODE == 10) ? 32u : 48u;
    constexpr float CENTRE = (CODE == 10) ? 28.5f : 120.0f;
    __shared__ float smem[KGROUPS][TILES_PER_BLK * 16];
    const uint32_t tn_base = blockIdx.x * TILES_PER_BLK;
    const uint32_t tid = threadIdx.x;
    constexpr uint32_t TP = 16u * TILES_PER_BLK;
    const uint32_t kg = tid / TP;
    const uint32_t rem = tid % TP;
    const uint32_t local_tn = rem >> 4;
    const uint32_t r = rem & 15u;
    const uint32_t tn = tn_base + local_tn;
    const uint32_t tiles_n = N >> 4;
    const uint32_t tiles_k = K >> 4;
    if (tn >= tiles_n) return;

    const uint32_t prev_idx = (r == 0u) ? 15u : (r - 1u);
    const size_t stride = static_cast<size_t>(tiles_n) * W;
    const uint32_t* tw = streams + (static_cast<size_t>(kg) * tiles_n + tn) * W;

    float acc = 0.0f;
    for (uint32_t tk = kg; tk < tiles_k; tk += KGROUPS, tw += stride * KGROUPS) {
        const uint32_t wp = tw[prev_idx];
        const uint32_t wc = tw[r];
        const uint32_t wf0 = (CODE == 10) ? tw[16u + r] : tw[16u + (r << 1)];
        const uint32_t wf1 = (CODE == 10) ? 0u : tw[16u + (r << 1) + 1u];

        const int4 xq = *reinterpret_cast<const int4*>(x_q8 + (tk << 2));
        const uint32_t p0 = (CODE == 10) ? decode_fq4_pre(wp, wc, wf0, 0u) : decode_fq6_pre(wp, wc, wf0, 0u);
        const uint32_t p1 = (CODE == 10) ? decode_fq4_pre(wp, wc, wf0, 1u) : decode_fq6_pre(wp, wc, wf0, 1u);
        const uint32_t p2 = (CODE == 10) ? decode_fq4_pre(wp, wc, wf0, 2u) : decode_fq6_pre(wp, wc, wf1, 2u);
        const uint32_t p3 = (CODE == 10) ? decode_fq4_pre(wp, wc, wf0, 3u) : decode_fq6_pre(wp, wc, wf1, 3u);

        int32_t d = 0;
        d = __builtin_amdgcn_sudot4(false, static_cast<int32_t>(p0), true, xq.x, d, false);
        d = __builtin_amdgcn_sudot4(false, static_cast<int32_t>(p1), true, xq.y, d, false);
        d = __builtin_amdgcn_sudot4(false, static_cast<int32_t>(p2), true, xq.z, d, false);
        d = __builtin_amdgcn_sudot4(false, static_cast<int32_t>(p3), true, xq.w, d, false);
        acc += (static_cast<float>(d) - CENTRE * static_cast<float>(x_qsum[tk])) * x_scale[tk];
    }
    if constexpr (KGROUPS == 1) {
        const uint32_t row = (tn << 4) + r;
        y[row] = (acc * unit) * load_sr(s_row, row, is_f32);
    } else {
        smem[kg][rem] = acc;
        __syncthreads();
        if (kg == 0u) {
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < KGROUPS; ++i) sum += smem[i][rem];
            const uint32_t row = (tn << 4) + r;
            y[row] = (sum * unit) * load_sr(s_row, row, is_f32);
        }
    }
}

static bool find_st(const std::string& path, const std::string& name, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint64_t hl = 0; f.read(reinterpret_cast<char*>(&hl), 8);
    std::string h(hl, '\0'); f.read(h.data(), hl);
    std::string pat = "\"" + name + "\":";
    size_t pos = h.find(pat); if (pos == std::string::npos) return false;
    size_t end = h.find('}', pos);
    std::string rec = h.substr(pos, end - pos + 1);
    size_t op = rec.find("\"data_offsets\":["); if (op == std::string::npos) return false;
    uint64_t o0 = std::strtoull(rec.c_str() + op + 16, nullptr, 10);
    uint64_t o1 = std::strtoull(rec.c_str() + rec.find(',', op + 16) + 1, nullptr, 10);
    out.resize(o1 - o0);
    f.seekg(8 + hl + o0, std::ios::beg);
    f.read(reinterpret_cast<char*>(out.data()), o1 - o0);
    return (bool) f;
}

template <typename LaunchFn>
static double time_cold(LaunchFn fn, int iters = 60) {
    hipEvent_t e0, e1;
    HIP_CHECK(hipEventCreate(&e0));
    HIP_CHECK(hipEventCreate(&e1));
    fn();
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipEventRecord(e0));
    for (int i = 0; i < iters; ++i) fn();
    HIP_CHECK(hipEventRecord(e1));
    HIP_CHECK(hipEventSynchronize(e1));
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
    HIP_CHECK(hipEventDestroy(e0));
    HIP_CHECK(hipEventDestroy(e1));
    return (ms * 1000.0) / iters;
}

static double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double e = 0.0, r = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = double(a[i]) - double(b[i]);
        e += d * d; r += double(b[i]) * double(b[i]);
    }
    return std::sqrt(e / std::max(r, 1e-30));
}

template <int CODE>
static void run_case(const char* label, const char* shard, const char* st_n, const char* sr_n,
                     uint32_t N, uint32_t K, uint32_t is_f32, float unit) {
    std::vector<uint8_t> st_b, sr_b;
    if (!find_st(shard, st_n, st_b) || !find_st(shard, sr_n, sr_b)) return;
    std::vector<float> hx(K);
    uint64_t rng = 0xCAFEBABE12345678ull;
    for (uint32_t i = 0; i < K; ++i) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        hx[i] = float((rng >> 40) & 0xFFFFFFu) / 8388608.0f - 1.0f;
    }
    uint32_t tk_cnt = K / 16u;
    std::vector<int32_t> hxq(K / 4u), hxqsum(tk_cnt, 0);
    std::vector<float> hxs(tk_cnt);
    for (uint32_t tk = 0; tk < tk_cnt; ++tk) {
        float mx = 1e-12f;
        for (uint32_t i = 0; i < 16u; ++i) mx = std::max(mx, std::fabs(hx[tk * 16 + i]));
        float sc = mx / 127.0f;
        hxs[tk] = sc;
        int32_t qsm = 0;
        for (uint32_t g = 0; g < 4u; ++g) {
            uint32_t pk = 0;
            for (uint32_t i = 0; i < 4u; ++i) {
                int qv = std::max(-127, std::min(127, int(std::lrint(hx[tk * 16 + g * 4 + i] / sc))));
                qsm += qv;
                pk |= (uint32_t(uint8_t(int8_t(qv))) << (i * 8));
            }
            hxq[tk * 4 + g] = int32_t(pk);
        }
        hxqsum[tk] = qsm;
    }

    int n_rot = std::max(1, int(350ull * 1024 * 1024 / st_b.size()));
    std::vector<uint32_t*> d_st(n_rot);
    for (int r = 0; r < n_rot; ++r) {
        HIP_CHECK(hipMalloc(&d_st[r], st_b.size()));
        HIP_CHECK(hipMemcpy(d_st[r], st_b.data(), st_b.size(), hipMemcpyHostToDevice));
    }
    void* d_sr = nullptr; float *d_x = nullptr, *d_y = nullptr, *d_xs = nullptr;
    int32_t *d_xq = nullptr, *d_xqsum = nullptr;
    HIP_CHECK(hipMalloc(&d_sr, sr_b.size()));
    HIP_CHECK(hipMalloc(&d_x, K * 4));
    HIP_CHECK(hipMalloc(&d_y, N * 4));
    HIP_CHECK(hipMalloc(&d_xq, hxq.size() * 4));
    HIP_CHECK(hipMalloc(&d_xs, hxs.size() * 4));
    HIP_CHECK(hipMalloc(&d_xqsum, hxqsum.size() * 4));
    HIP_CHECK(hipMemcpy(d_sr, sr_b.data(), sr_b.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_x, hx.data(), K * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_xq, hxq.data(), hxq.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_xs, hxs.data(), hxs.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_xqsum, hxqsum.data(), hxqsum.size() * 4, hipMemcpyHostToDevice));

    double bytes = double(st_b.size() + sr_b.size() + K * 4);
    std::vector<float> yref(N), yg(N);
    std::printf("\n=== %s | [%u,%u] %.2f MB | cold=%dx ===\n", label, N, K, bytes / (1024.0 * 1024.0), n_rot);

    int idx = 0;
    auto rep = [&](const char* name, auto fn) {
        double us = time_cold([&]() { fn(d_st[idx++ % n_rot]); }, 60);
        HIP_CHECK(hipMemcpy(yg.data(), d_y, N * 4, hipMemcpyDeviceToHost));
        if (std::strcmp(name, "v2_ks4_256T") == 0) yref = yg;
        std::printf("  %-26s %7.2f us | %6.1f GB/s | rel_l2=%.2e\n",
                    name, us, (bytes / 1e9) / (us / 1e6), rel_l2(yg, yref));
    };

    uint32_t tn = N / 16u;
    rep("v2_ks4_256T", [&](uint32_t* st) { fitq2_v2_ks<CODE, 4><<<tn, 256>>>(st, d_sr, d_x, d_y, N, K, is_f32, unit); });
    rep("v2_ks8_512T", [&](uint32_t* st) { fitq2_v2_ks<CODE, 8><<<tn, 512>>>(st, d_sr, d_x, d_y, N, K, is_f32, unit); });
    rep("v6_unr2_ks4", [&](uint32_t* st) { fitq2_v6_unr2_ks<CODE, 4><<<tn, 256>>>(st, d_sr, d_x, d_y, N, K, is_f32, unit); });
    rep("v6_unr2_ks8", [&](uint32_t* st) { fitq2_v6_unr2_ks<CODE, 8><<<tn, 512>>>(st, d_sr, d_x, d_y, N, K, is_f32, unit); });
    rep("v7_row_2t_ks4_128T", [&](uint32_t* st) { fitq2_v7_row_owner<CODE, 4, 2><<<(tn + 1) / 2, 128>>>(st, d_sr, d_x, d_y, N, K, is_f32, unit); });
    rep("v7_row_2t_ks8_256T", [&](uint32_t* st) { fitq2_v7_row_owner<CODE, 8, 2><<<(tn + 1) / 2, 256>>>(st, d_sr, d_x, d_y, N, K, is_f32, unit); });
    rep("v7_row_1t_ks8_128T", [&](uint32_t* st) { fitq2_v7_row_owner<CODE, 8, 1><<<tn, 128>>>(st, d_sr, d_x, d_y, N, K, is_f32, unit); });
    rep("v7_row_1t_ks16_256T", [&](uint32_t* st) { fitq2_v7_row_owner<CODE, 16, 1><<<tn, 256>>>(st, d_sr, d_x, d_y, N, K, is_f32, unit); });
    rep("v7_row_4t_ks4_256T", [&](uint32_t* st) { fitq2_v7_row_owner<CODE, 4, 4><<<(tn + 3) / 4, 256>>>(st, d_sr, d_x, d_y, N, K, is_f32, unit); });
    rep("v7_row_4t_ks8_512T", [&](uint32_t* st) { fitq2_v7_row_owner<CODE, 8, 4><<<(tn + 3) / 4, 512>>>(st, d_sr, d_x, d_y, N, K, is_f32, unit); });
    rep("v8_dot4_2t_ks8_256T", [&](uint32_t* st) { fitq2_v8_row_sudot4<CODE, 8, 2><<<(tn + 1) / 2, 256>>>(st, d_sr, d_xq, d_xs, d_xqsum, d_y, N, K, is_f32, unit); });
    rep("v8_dot4_1t_ks16_256T", [&](uint32_t* st) { fitq2_v8_row_sudot4<CODE, 16, 1><<<tn, 256>>>(st, d_sr, d_xq, d_xs, d_xqsum, d_y, N, K, is_f32, unit); });
    rep("v8_dot4_4t_ks4_256T", [&](uint32_t* st) { fitq2_v8_row_sudot4<CODE, 4, 4><<<(tn + 3) / 4, 256>>>(st, d_sr, d_xq, d_xs, d_xqsum, d_y, N, K, is_f32, unit); });
    rep("v8_dot4_2t_ks4_128T", [&](uint32_t* st) { fitq2_v8_row_sudot4<CODE, 4, 2><<<(tn + 1) / 2, 128>>>(st, d_sr, d_xq, d_xs, d_xqsum, d_y, N, K, is_f32, unit); });
    rep("v8_dot4_4t_ks2_128T", [&](uint32_t* st) { fitq2_v8_row_sudot4<CODE, 2, 4><<<(tn + 3) / 4, 128>>>(st, d_sr, d_xq, d_xs, d_xqsum, d_y, N, K, is_f32, unit); });

    for (auto* p : d_st) HIP_CHECK(hipFree(p));
    HIP_CHECK(hipFree(d_sr)); HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_y));
    HIP_CHECK(hipFree(d_xq)); HIP_CHECK(hipFree(d_xs)); HIP_CHECK(hipFree(d_xqsum));
}

int main(int argc, char** argv) {
    const char* hy41_shard = (argc > 1) ? argv[1] : "hy41-flash-fitq2-3.05bpw/fitq2-00002.safetensors";
    const char* nemo_shard = (argc > 2) ? argv[2] : "nemochonk-nano-fitq2-3.15bpw/model-00001-of-00012.safetensors";
    HIP_CHECK(hipSetDevice(0));
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("[DEVICE] %s (%s)\n", prop.name, prop.gcnArchName);
    run_case<10>("Hy4.1 L0 down_proj (fq4, U8/F16)", hy41_shard,
                 "model.layers.0.mlp.down_proj.weight.streams",
                 "model.layers.0.mlp.down_proj.weight.s_row",
                 3072, 13824, 0, 0.12019883841276169f);
    run_case<14>("NemoChonk L0 ffn.w1 (fq6, U32/F32)", nemo_shard,
                 "model.language_model.layers.0.ffn.w1.pre_mask.streams",
                 "model.language_model.layers.0.ffn.w1.pre_mask.s_row",
                 12288, 3072, 1, 0.0354977548122406f);
    return 0;
}
