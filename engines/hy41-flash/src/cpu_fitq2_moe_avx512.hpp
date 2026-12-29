#pragma once
// Ultra-fast Zen 5 AVX-512 VNNI + VPSHRDV (zero-stack!) CPU FITQ 2.0 MoE executor
// for Hy4.1-flash-FITQ2-3.05bpw.
// Specializes fq2p5 (10325), fq3 (2030), and fq3p5 (10235) with:
//   - Zero-stack _mm512_permutex2var_epi32 + _mm512_shrdv_epi32 (1-cycle funnel shift!)
//   - _mm512_mullo_epi32 trellis hash + _mm512_dpbusd_epi32 (64 u8*i8 MACs/cycle!)
//   - T>=2 unique-expert batching (reads each unique expert matrix ONCE across verify tokens!)
#include "fitq2_format.hpp"
#include "models/qwen4/fitq_weights.hpp"
#include <hip/hip_bf16.h>
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

namespace hy4_cpu_fitq2 {

static constexpr uint32_t kK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
static constexpr uint32_t kK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
static constexpr float kInvSqrt128 = 0.08838834764831845f;

inline float bf16_to_f32(__hip_bfloat16 b) noexcept {
    uint16_t raw;
    std::memcpy(&raw, &b, 2);
    uint32_t u = static_cast<uint32_t>(raw) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline __hip_bfloat16 f32_to_bf16(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    uint16_t raw = static_cast<uint16_t>(u >> 16);
    __hip_bfloat16 b;
    std::memcpy(&b, &raw, 2);
    return b;
}

inline void fwht128_sign_f32(const float* in, const uint32_t* signs, float* out, uint32_t K, bool rotate) noexcept {
    for (uint32_t base = 0; base < K; base += 128u) {
        alignas(64) float v[128];
        if (signs != nullptr) {
            for (uint32_t i = 0; i < 128u; ++i) {
                const uint32_t k = base + i;
                const uint32_t bit = (signs[k >> 5] >> (k & 31u)) & 1u;
                v[i] = bit ? -in[k] : in[k];
            }
        } else {
            std::memcpy(v, in + base, 128u * sizeof(float));
        }
        if (rotate) {
            for (uint32_t step = 1; step < 128u; step <<= 1) {
                for (uint32_t i = 0; i < 128u; i += (step << 1)) {
                    for (uint32_t j = 0; j < step; ++j) {
                        const float a = v[i + j];
                        const float b = v[i + j + step];
                        v[i + j] = a + b;
                        v[i + j + step] = a - b;
                    }
                }
            }
            const __m512 vs = _mm512_set1_ps(kInvSqrt128);
            for (uint32_t i = 0; i < 128u; i += 16u) {
                _mm512_storeu_ps(out + base + i, _mm512_mul_ps(_mm512_load_ps(v + i), vs));
            }
        } else {
            std::memcpy(out + base, v, 128u * sizeof(float));
        }
    }
}

inline void quant_row_i8_global(const float* __restrict__ x, uint32_t K, int8_t* __restrict__ xq, float& scale_out, float& sum_f32_out) noexcept {
    float amax = 0.0f;
    for (uint32_t i = 0; i < K; ++i) amax = std::max(amax, std::fabs(x[i]));
    if (amax == 0.0f) {
        scale_out = 0.0f;
        sum_f32_out = 0.0f;
        std::memset(xq, 0, K);
        return;
    }
    const float inv = 127.0f / amax;
    scale_out = amax / 127.0f;
    int32_t s = 0;
    for (uint32_t i = 0; i < K; ++i) {
        int32_t v = static_cast<int32_t>(std::lrintf(x[i] * inv));
        v = std::max(-127, std::min(127, v));
        xq[i] = static_cast<int8_t>(v);
        s += v;
    }
    sum_f32_out = static_cast<float>(s) * scale_out;
}

// Compile-time permutation & shift tables for VPSHRDV funnel shift (ZERO stack, ZERO scalar loads!)
struct FunnelTables {
    struct Group {
        std::array<int32_t, 16> idx_prev;
        std::array<int32_t, 16> idx_cur;
        std::array<int32_t, 16> shift;
    };
    std::array<Group, 4> g;
    constexpr FunnelTables(uint32_t kCW, uint32_t kKS) : g{} {
        for (uint32_t gi = 0; gi < 4u; ++gi) {
            for (uint32_t i = 0; i < 16u; ++i) {
                const uint32_t t = gi * 16u + i;
                const uint32_t end = kKS * (t + 1u);
                const uint32_t w = (end - 1u) >> 5;
                g[gi].idx_cur[i] = static_cast<int32_t>(w);
                g[gi].idx_prev[i] = static_cast<int32_t>(w ? (w - 1u) : (kCW - 1u));
                g[gi].shift[i] = static_cast<int32_t>(32u * (w + 1u) - end);
            }
        }
    }
};

static constexpr FunnelTables kFT_fq2p5(20u, 10u);
static constexpr FunnelTables kFT_fq3(16u, 8u);
static constexpr FunnelTables kFT_fq3p5(12u, 6u);

template <int kCodeId>
__attribute__((always_inline)) inline void decode_4rows_vnni(
    uint32_t g,
    __m512i v_w0,
    __m512i v_w1,
    const uint32_t* fine_plane,
    __m512i vx_bcast,
    __m512i vk0,
    __m512i vk1,
    __m512i vmask_nib,
    __m512i kLMaskV,
    __m512i& acc) noexcept {
    constexpr auto& FT = (kCodeId == 10325) ? kFT_fq2p5 : (kCodeId == 2030 ? kFT_fq3 : kFT_fq3p5);
    const __m512i ip = _mm512_loadu_si512(FT.g[g].idx_prev.data());
    const __m512i ic = _mm512_loadu_si512(FT.g[g].idx_cur.data());
    const __m512i sh = _mm512_loadu_si512(FT.g[g].shift.data());

    __m512i v_prev, v_cur;
    if constexpr (kCodeId == 10325) {
        // 20 words across v_w0 (0..15) and v_w1 (16..19)
        v_prev = _mm512_permutex2var_epi32(v_w0, ip, v_w1);
        v_cur  = _mm512_permutex2var_epi32(v_w0, ic, v_w1);
    } else {
        // fq3 (16 words) and fq3p5 (12 words) fit in 1 single ZMM!
        v_prev = _mm512_permutexvar_epi32(ip, v_w0);
        v_cur  = _mm512_permutexvar_epi32(ic, v_w0);
    }
    const __m512i vx = _mm512_and_si512(_mm512_shrdv_epi32(v_cur, v_prev, sh), kLMaskV);
    const __m512i va = _mm512_mullo_epi32(vx, vk0);
    __m512i q = _mm512_add_epi8(
        _mm512_and_si512(va, vmask_nib),
        _mm512_and_si512(_mm512_srli_epi16(va, 4), vmask_nib));
    if constexpr (kCodeId == 10325) {
        const __m512i vb = _mm512_mullo_epi32(vx, vk1);
        q = _mm512_add_epi8(q, _mm512_and_si512(vb, vmask_nib));
    } else if constexpr (kCodeId == 2030) {
        const __m512i vw0 = _mm512_set1_epi32(static_cast<int>(fine_plane[g * 2u]));
        const __m512i vw1 = _mm512_set1_epi32(static_cast<int>(fine_plane[g * 2u + 1u]));
        const __m512i fw = _mm512_mask_blend_epi32(0xFF00, vw0, vw1);
        const __m512i sh_lo = _mm512_set_epi32(7,6,5,4,3,2,1,0, 7,6,5,4,3,2,1,0);
        const __m512i fbit = _mm512_and_si512(_mm512_srlv_epi32(fw, sh_lo), _mm512_set1_epi32(0x01010101));
        q = _mm512_add_epi8(q, _mm512_slli_epi16(fbit, 3));
    } else {
        const uint32_t w0 = fine_plane[g * 4u];
        const uint32_t w1 = fine_plane[g * 4u + 1u];
        const uint32_t w2 = fine_plane[g * 4u + 2u];
        const uint32_t w3 = fine_plane[g * 4u + 3u];
        const __m512i fw = _mm512_set_epi32(w3,w3,w3,w3, w2,w2,w2,w2, w1,w1,w1,w1, w0,w0,w0,w0);
        const __m512i sh2 = _mm512_set_epi32(6,4,2,0, 6,4,2,0, 6,4,2,0, 6,4,2,0);
        const __m512i fbit = _mm512_and_si512(_mm512_srlv_epi32(fw, sh2), _mm512_set1_epi32(0x03030303));
        q = _mm512_add_epi8(q, _mm512_slli_epi16(fbit, 2));
    }
    acc = _mm512_dpbusd_epi32(acc, q, vx_bcast);
}

// Multi-row tile GEMV: decodes EACH tile ONCE for up to M rows sharing the same expert!
template <int kCodeId, int kM>
__attribute__((always_inline)) inline void gemv_tile_multirow(
    const uint32_t* __restrict__ tw,
    const __m512i* vx_rows,   // [kM]
    __m512i vk0, __m512i vk1, __m512i vmask_nib, __m512i kLMaskV,
    __m512i* acc_rows) noexcept {  // [kM * 4]
    constexpr uint32_t kCW = (kCodeId == 10325) ? 20u : (kCodeId == 2030 ? 16u : 12u);
    __m512i v_w0, v_w1;
    if constexpr (kCodeId == 10325) {
        v_w0 = _mm512_loadu_si512(tw);
        v_w1 = _mm512_maskz_loadu_epi32(0x000Fu, tw + 16u);
    } else if constexpr (kCodeId == 2030) {
        v_w0 = _mm512_loadu_si512(tw);
        v_w1 = _mm512_setzero_si512();
    } else {
        v_w0 = _mm512_maskz_loadu_epi32(0x0FFFu, tw);
        v_w1 = _mm512_setzero_si512();
    }
    const uint32_t* fine_plane = tw + kCW;

    if constexpr (kM == 1) {
        decode_4rows_vnni<kCodeId>(0u, v_w0, v_w1, fine_plane, vx_rows[0], vk0, vk1, vmask_nib, kLMaskV, acc_rows[0]);
        decode_4rows_vnni<kCodeId>(1u, v_w0, v_w1, fine_plane, vx_rows[0], vk0, vk1, vmask_nib, kLMaskV, acc_rows[1]);
        decode_4rows_vnni<kCodeId>(2u, v_w0, v_w1, fine_plane, vx_rows[0], vk0, vk1, vmask_nib, kLMaskV, acc_rows[2]);
        decode_4rows_vnni<kCodeId>(3u, v_w0, v_w1, fine_plane, vx_rows[0], vk0, vk1, vmask_nib, kLMaskV, acc_rows[3]);
    } else {
        // Compute q ONCE per 4-row group, then multiply-add across all kM rows!
        constexpr auto& FT = (kCodeId == 10325) ? kFT_fq2p5 : (kCodeId == 2030 ? kFT_fq3 : kFT_fq3p5);
        for (uint32_t g = 0u; g < 4u; ++g) {
            const __m512i ip = _mm512_loadu_si512(FT.g[g].idx_prev.data());
            const __m512i ic = _mm512_loadu_si512(FT.g[g].idx_cur.data());
            const __m512i sh = _mm512_loadu_si512(FT.g[g].shift.data());
            __m512i v_prev, v_cur;
            if constexpr (kCodeId == 10325) {
                v_prev = _mm512_permutex2var_epi32(v_w0, ip, v_w1);
                v_cur  = _mm512_permutex2var_epi32(v_w0, ic, v_w1);
            } else {
                v_prev = _mm512_permutexvar_epi32(ip, v_w0);
                v_cur  = _mm512_permutexvar_epi32(ic, v_w0);
            }
            const __m512i vx = _mm512_and_si512(_mm512_shrdv_epi32(v_cur, v_prev, sh), kLMaskV);
            const __m512i va = _mm512_mullo_epi32(vx, vk0);
            __m512i q = _mm512_add_epi8(
                _mm512_and_si512(va, vmask_nib),
                _mm512_and_si512(_mm512_srli_epi16(va, 4), vmask_nib));
            if constexpr (kCodeId == 10325) {
                const __m512i vb = _mm512_mullo_epi32(vx, vk1);
                q = _mm512_add_epi8(q, _mm512_and_si512(vb, vmask_nib));
            } else if constexpr (kCodeId == 2030) {
                const __m512i vw0 = _mm512_set1_epi32(static_cast<int>(fine_plane[g * 2u]));
                const __m512i vw1 = _mm512_set1_epi32(static_cast<int>(fine_plane[g * 2u + 1u]));
                const __m512i fw = _mm512_mask_blend_epi32(0xFF00, vw0, vw1);
                const __m512i sh_lo = _mm512_set_epi32(7,6,5,4,3,2,1,0, 7,6,5,4,3,2,1,0);
                const __m512i fbit = _mm512_and_si512(_mm512_srlv_epi32(fw, sh_lo), _mm512_set1_epi32(0x01010101));
                q = _mm512_add_epi8(q, _mm512_slli_epi16(fbit, 3));
            } else {
                const uint32_t w0 = fine_plane[g * 4u];
                const uint32_t w1 = fine_plane[g * 4u + 1u];
                const uint32_t w2 = fine_plane[g * 4u + 2u];
                const uint32_t w3 = fine_plane[g * 4u + 3u];
                const __m512i fw = _mm512_set_epi32(w3,w3,w3,w3, w2,w2,w2,w2, w1,w1,w1,w1, w0,w0,w0,w0);
                const __m512i sh2 = _mm512_set_epi32(6,4,2,0, 6,4,2,0, 6,4,2,0, 6,4,2,0);
                const __m512i fbit = _mm512_and_si512(_mm512_srlv_epi32(fw, sh2), _mm512_set1_epi32(0x03030303));
                q = _mm512_add_epi8(q, _mm512_slli_epi16(fbit, 2));
            }
            for (int m = 0; m < kM; ++m) {
                acc_rows[m * 4 + g] = _mm512_dpbusd_epi32(acc_rows[m * 4 + g], q, vx_rows[m]);
            }
        }
    }
}

__attribute__((always_inline)) inline void hsum16_i32(
    __m512i a0, __m512i a1, __m512i a2, __m512i a3, int32_t* __restrict__ out16) noexcept {
    alignas(64) int32_t t[64];
    _mm512_store_si512(t + 0, a0);
    _mm512_store_si512(t + 16, a1);
    _mm512_store_si512(t + 32, a2);
    _mm512_store_si512(t + 48, a3);
    for (int r = 0; r < 16; ++r) {
        out16[r] = t[r * 4] + t[r * 4 + 1] + t[r * 4 + 2] + t[r * 4 + 3];
    }
}

// Single-row fast path (kM=1)
inline void gemv_expert_mat_vnni(
    uint32_t code_id, const uint32_t* __restrict__ streams, const uint16_t* __restrict__ srow_f16,
    float unit, float centre, uint32_t N, uint32_t K,
    const int8_t* __restrict__ xq, float x_scale, float x_sum_f32, float* __restrict__ y_out) noexcept {
    const uint32_t tiles_n = N >> 4;
    const uint32_t tiles_k = K >> 4;
    const uint32_t W = (code_id == 10325u) ? 20u : (code_id == 2030u ? 24u : 28u);
    const size_t strip_stride = static_cast<size_t>(tiles_n) * W;

    const __m512i vk0 = _mm512_set_epi32(
        kK0[3],kK0[2],kK0[1],kK0[0], kK0[3],kK0[2],kK0[1],kK0[0],
        kK0[3],kK0[2],kK0[1],kK0[0], kK0[3],kK0[2],kK0[1],kK0[0]);
    const __m512i vk1 = _mm512_set_epi32(
        kK1[3],kK1[2],kK1[1],kK1[0], kK1[3],kK1[2],kK1[1],kK1[0],
        kK1[3],kK1[2],kK1[1],kK1[0], kK1[3],kK1[2],kK1[1],kK1[0]);
    const __m512i vmask_nib = _mm512_set1_epi8(0x0F);
    const __m512i kLMaskV = _mm512_set1_epi32(code_id == 10235u ? 0x00FFFFFF : static_cast<int>(0xFFFFFFFFu));

    alignas(64) __m512i vx_tiles[128];
    for (uint32_t tk = 0; tk < tiles_k; ++tk) {
        vx_tiles[tk] = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xq + (tk << 4))));
    }

    alignas(64) __m512i acc_all[192 * 4];
    std::memset(acc_all, 0, static_cast<size_t>(tiles_n) * 4u * sizeof(__m512i));

    if (code_id == 10325u) {
        for (uint32_t tk = 0; tk < tiles_k; ++tk) {
            const __m512i vxb = vx_tiles[tk];
            const uint32_t* strip = streams + static_cast<size_t>(tk) * strip_stride;
            for (uint32_t tn = 0; tn < tiles_n; ++tn) {
                const uint32_t* tw = strip + static_cast<size_t>(tn) * 20u;
                if (tn + 4u < tiles_n) _mm_prefetch(reinterpret_cast<const char*>(tw + 80u), _MM_HINT_T0);
                gemv_tile_multirow<10325, 1>(tw, &vxb, vk0, vk1, vmask_nib, kLMaskV, acc_all + tn * 4);
            }
        }
    } else if (code_id == 2030u) {
        for (uint32_t tk = 0; tk < tiles_k; ++tk) {
            const __m512i vxb = vx_tiles[tk];
            const uint32_t* strip = streams + static_cast<size_t>(tk) * strip_stride;
            for (uint32_t tn = 0; tn < tiles_n; ++tn) {
                const uint32_t* tw = strip + static_cast<size_t>(tn) * 24u;
                if (tn + 4u < tiles_n) _mm_prefetch(reinterpret_cast<const char*>(tw + 96u), _MM_HINT_T0);
                gemv_tile_multirow<2030, 1>(tw, &vxb, vk0, vk1, vmask_nib, kLMaskV, acc_all + tn * 4);
            }
        }
    } else {
        for (uint32_t tk = 0; tk < tiles_k; ++tk) {
            const __m512i vxb = vx_tiles[tk];
            const uint32_t* strip = streams + static_cast<size_t>(tk) * strip_stride;
            for (uint32_t tn = 0; tn < tiles_n; ++tn) {
                const uint32_t* tw = strip + static_cast<size_t>(tn) * 28u;
                if (tn + 4u < tiles_n) _mm_prefetch(reinterpret_cast<const char*>(tw + 112u), _MM_HINT_T0);
                gemv_tile_multirow<10235, 1>(tw, &vxb, vk0, vk1, vmask_nib, kLMaskV, acc_all + tn * 4);
            }
        }
    }

    const float c_bias = centre * x_sum_f32;
    alignas(64) int32_t row16[16];
    for (uint32_t tn = 0; tn < tiles_n; ++tn) {
        hsum16_i32(acc_all[tn*4+0], acc_all[tn*4+1], acc_all[tn*4+2], acc_all[tn*4+3], row16);
        const uint32_t rbase = tn << 4;
        for (uint32_t r = 0; r < 16u; ++r) {
            const float dot = static_cast<float>(row16[r]) * x_scale - c_bias;
            y_out[rbase + r] = dot * unit * ink::fitq2::f16_to_f32(srow_f16[rbase + r]);
        }
    }
}

// Batched multi-row GEMV (2..4 rows sharing ONE expert -> decodes weights ONCE!)
template <int kM>
inline void gemv_expert_mat_vnni_batch(
    uint32_t code_id, const uint32_t* __restrict__ streams, const uint16_t* __restrict__ srow_f16,
    float unit, float centre, uint32_t N, uint32_t K,
    const int8_t* const* xq_ptrs, const float* x_scales, const float* x_sums, float* const* y_ptrs) noexcept {
    const uint32_t tiles_n = N >> 4;
    const uint32_t tiles_k = K >> 4;
    const uint32_t W = (code_id == 10325u) ? 20u : (code_id == 2030u ? 24u : 28u);
    const size_t strip_stride = static_cast<size_t>(tiles_n) * W;

    const __m512i vk0 = _mm512_set_epi32(
        kK0[3],kK0[2],kK0[1],kK0[0], kK0[3],kK0[2],kK0[1],kK0[0],
        kK0[3],kK0[2],kK0[1],kK0[0], kK0[3],kK0[2],kK0[1],kK0[0]);
    const __m512i vk1 = _mm512_set_epi32(
        kK1[3],kK1[2],kK1[1],kK1[0], kK1[3],kK1[2],kK1[1],kK1[0],
        kK1[3],kK1[2],kK1[1],kK1[0], kK1[3],kK1[2],kK1[1],kK1[0]);
    const __m512i vmask_nib = _mm512_set1_epi8(0x0F);
    const __m512i kLMaskV = _mm512_set1_epi32(code_id == 10235u ? 0x00FFFFFF : static_cast<int>(0xFFFFFFFFu));

    alignas(64) __m512i acc_all[192 * 4 * kM];
    std::memset(acc_all, 0, static_cast<size_t>(tiles_n) * 4u * kM * sizeof(__m512i));

    __m512i vx_rows[kM];
    for (uint32_t tk = 0; tk < tiles_k; ++tk) {
        for (int m = 0; m < kM; ++m) {
            vx_rows[m] = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xq_ptrs[m] + (tk << 4))));
        }
        const uint32_t* strip = streams + static_cast<size_t>(tk) * strip_stride;
        if (code_id == 10325u) {
            for (uint32_t tn = 0; tn < tiles_n; ++tn) {
                const uint32_t* tw = strip + static_cast<size_t>(tn) * 20u;
                if (tn + 4u < tiles_n) _mm_prefetch(reinterpret_cast<const char*>(tw + 80u), _MM_HINT_T0);
                gemv_tile_multirow<10325, kM>(tw, vx_rows, vk0, vk1, vmask_nib, kLMaskV, acc_all + tn * (4 * kM));
            }
        } else if (code_id == 2030u) {
            for (uint32_t tn = 0; tn < tiles_n; ++tn) {
                const uint32_t* tw = strip + static_cast<size_t>(tn) * 24u;
                if (tn + 4u < tiles_n) _mm_prefetch(reinterpret_cast<const char*>(tw + 96u), _MM_HINT_T0);
                gemv_tile_multirow<2030, kM>(tw, vx_rows, vk0, vk1, vmask_nib, kLMaskV, acc_all + tn * (4 * kM));
            }
        } else {
            for (uint32_t tn = 0; tn < tiles_n; ++tn) {
                const uint32_t* tw = strip + static_cast<size_t>(tn) * 28u;
                if (tn + 4u < tiles_n) _mm_prefetch(reinterpret_cast<const char*>(tw + 112u), _MM_HINT_T0);
                gemv_tile_multirow<10235, kM>(tw, vx_rows, vk0, vk1, vmask_nib, kLMaskV, acc_all + tn * (4 * kM));
            }
        }
    }

    alignas(64) int32_t row16[16];
    for (uint32_t tn = 0; tn < tiles_n; ++tn) {
        const uint32_t rbase = tn << 4;
        for (int m = 0; m < kM; ++m) {
            const float c_bias = centre * x_sums[m];
            const __m512i* ap = acc_all + tn * (4 * kM) + m * 4;
            hsum16_i32(ap[0], ap[1], ap[2], ap[3], row16);
            for (uint32_t r = 0; r < 16u; ++r) {
                const float dot = static_cast<float>(row16[r]) * x_scales[m] - c_bias;
                y_ptrs[m][rbase + r] = dot * unit * ink::fitq2::f16_to_f32(srow_f16[rbase + r]);
            }
        }
    }
}

inline float clamped_swiglu_cpu(float gate, float up, float limit) noexcept {
    if (limit > 0.0f) {
        gate = std::min(gate, limit);
        up = std::min(std::max(up, -limit), limit);
    }
    return (gate / (1.0f + std::exp(-gate))) * up;
}

class MoePool {
public:
    explicit MoePool(int n_threads = 6) : n_(std::max(1, n_threads)) {
        workers_.reserve(static_cast<size_t>(n_ - 1));
        for (int i = 1; i < n_; ++i) workers_.emplace_back([this, i] { loop(i); });
    }
    ~MoePool() {
        stop_.store(true, std::memory_order_release);
        gen_.fetch_add(1u, std::memory_order_release);
        for (auto& w : workers_) w.join();
    }
    template <typename Fn>
    void parallel_for(int count, Fn&& fn) {
        if (count <= 1 || n_ <= 1) {
            for (int i = 0; i < count; ++i) fn(i);
            return;
        }
        std::function<void(int)> job = [&](int tid) {
            for (int i = tid; i < count; i += n_) fn(i);
        };
        job_ = &job;
        done_.store(0, std::memory_order_release);
        gen_.fetch_add(1u, std::memory_order_release);
        job(0);
        while (done_.load(std::memory_order_acquire) < n_ - 1) __builtin_ia32_pause();
        job_ = nullptr;
    }
private:
    void loop(int tid) {
        uint64_t seen = 0u;
        while (true) {
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == seen) { __builtin_ia32_pause(); continue; }
            seen = g;
            if (stop_.load(std::memory_order_acquire)) return;
            (*job_)(tid);
            done_.fetch_add(1, std::memory_order_release);
        }
    }
    int n_ = 1;
    std::vector<std::thread> workers_;
    std::atomic<uint64_t> gen_{0u};
    std::atomic<int> done_{0};
    std::atomic<bool> stop_{false};
    std::function<void(int)>* job_ = nullptr;
};

// Groups identical expert IDs across T verify tokens so each unique expert matrix is read ONCE!
inline void run_latent_moe_cpu_vnni(
    MoePool& pool,
    const __hip_bfloat16* x_bf16,
    const int32_t* ids,
    const float* weights,
    const ink::Qwen4FitqExpertDesc* descs,
    const uint32_t* gu_streams,
    const uint16_t* gu_srow,
    const uint32_t* gu_isigns,
    const uint32_t* dn_streams,
    const uint16_t* dn_srow,
    const uint32_t* dn_isigns,
    __hip_bfloat16* out_bf16,
    uint32_t T,
    uint32_t K_top,
    uint32_t D,
    uint32_t inter,
    uint32_t gu_rot_in,
    uint32_t dn_rot_in,
    float swiglu_limit) {
    const uint32_t slots = T * K_top;
    std::vector<float> x_in(static_cast<size_t>(T) * D), x_rot(static_cast<size_t>(T) * D), slot_out(static_cast<size_t>(slots) * D);
    std::vector<int8_t> x_q(static_cast<size_t>(T) * D);
    std::vector<float> x_scale(T), x_sum(T);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t d = 0; d < D; ++d) x_in[t * D + d] = bf16_to_f32(x_bf16[t * D + d]);
        fwht128_sign_f32(x_in.data() + t * D, gu_isigns, x_rot.data() + t * D, D, gu_rot_in == 128u);
        quant_row_i8_global(x_rot.data() + t * D, D, x_q.data() + t * D, x_scale[t], x_sum[t]);
    }

    // Group slots by expert ID (fast linear bucket for small T<=16, K=16 -> <=256 slots)
    struct Group {
        int32_t eid;
        int n;
        int32_t slots[4];
    };
    std::vector<Group> groups;
    if (T == 1u) {
        groups.reserve(slots);
        for (uint32_t s = 0; s < slots; ++s) groups.push_back(Group{ids[s], 1, {static_cast<int32_t>(s), 0, 0, 0}});
    } else {
        groups.reserve(slots);
        for (uint32_t s = 0; s < slots; ++s) {
            const int32_t eid = ids[s];
            bool placed = false;
            for (auto& g : groups) {
                if (g.eid == eid && g.n < 4) {
                    g.slots[g.n++] = static_cast<int32_t>(s);
                    placed = true;
                    break;
                }
            }
            if (!placed) groups.push_back(Group{eid, 1, {static_cast<int32_t>(s), 0, 0, 0}});
        }
    }

    pool.parallel_for(static_cast<int>(groups.size()), [&](int gi) {
        const Group& gr = groups[gi];
        const auto& d = descs[gr.eid];
        const uint32_t* dsign = (dn_isigns != nullptr) ? (dn_isigns + d.dn_isigns_off) : nullptr;
        thread_local std::vector<float> gu_y[4], act, act_rot[4], dn_y[4];
        thread_local std::vector<int8_t> act_q[4];
        for (int m = 0; m < gr.n; ++m) {
            gu_y[m].resize(static_cast<size_t>(2u * inter));
            act_rot[m].resize(inter);
            act_q[m].resize(inter);
            dn_y[m].resize(D);
        }
        act.resize(inter);

        if (gr.n == 1) {
            const uint32_t s = static_cast<uint32_t>(gr.slots[0]);
            const uint32_t t = s / K_top;
            gemv_expert_mat_vnni(
                d.gu_code_id, gu_streams + d.gu_streams_off, gu_srow + d.gu_srow_off,
                d.gu_unit, d.gu_centre, 2u * inter, D, x_q.data() + t * D, x_scale[t], x_sum[t], gu_y[0].data());
            for (uint32_t i = 0; i < inter; ++i) act[i] = clamped_swiglu_cpu(gu_y[0][i], gu_y[0][inter + i], swiglu_limit);
            fwht128_sign_f32(act.data(), dsign, act_rot[0].data(), inter, dn_rot_in == 128u);
            float a_scale = 0.0f, a_sum = 0.0f;
            quant_row_i8_global(act_rot[0].data(), inter, act_q[0].data(), a_scale, a_sum);
            gemv_expert_mat_vnni(
                d.dn_code_id, dn_streams + d.dn_streams_off, dn_srow + d.dn_srow_off,
                d.dn_unit, d.dn_centre, D, inter, act_q[0].data(), a_scale, a_sum, dn_y[0].data());
            std::memcpy(slot_out.data() + static_cast<size_t>(s) * D, dn_y[0].data(), static_cast<size_t>(D) * sizeof(float));
        } else {
            const int8_t* gxq[4]; float gxs[4], gxm[4]; float* gy[4];
            for (int m = 0; m < gr.n; ++m) {
                const uint32_t t = static_cast<uint32_t>(gr.slots[m]) / K_top;
                gxq[m] = x_q.data() + t * D; gxs[m] = x_scale[t]; gxm[m] = x_sum[t]; gy[m] = gu_y[m].data();
            }
            if (gr.n == 2) gemv_expert_mat_vnni_batch<2>(d.gu_code_id, gu_streams + d.gu_streams_off, gu_srow + d.gu_srow_off, d.gu_unit, d.gu_centre, 2u * inter, D, gxq, gxs, gxm, gy);
            else if (gr.n == 3) gemv_expert_mat_vnni_batch<3>(d.gu_code_id, gu_streams + d.gu_streams_off, gu_srow + d.gu_srow_off, d.gu_unit, d.gu_centre, 2u * inter, D, gxq, gxs, gxm, gy);
            else gemv_expert_mat_vnni_batch<4>(d.gu_code_id, gu_streams + d.gu_streams_off, gu_srow + d.gu_srow_off, d.gu_unit, d.gu_centre, 2u * inter, D, gxq, gxs, gxm, gy);

            const int8_t* dxq[4]; float dxs[4], dxm[4]; float* dy[4];
            for (int m = 0; m < gr.n; ++m) {
                for (uint32_t i = 0; i < inter; ++i) act[i] = clamped_swiglu_cpu(gu_y[m][i], gu_y[m][inter + i], swiglu_limit);
                fwht128_sign_f32(act.data(), dsign, act_rot[m].data(), inter, dn_rot_in == 128u);
                quant_row_i8_global(act_rot[m].data(), inter, act_q[m].data(), dxs[m], dxm[m]);
                dxq[m] = act_q[m].data(); dy[m] = dn_y[m].data();
            }
            if (gr.n == 2) gemv_expert_mat_vnni_batch<2>(d.dn_code_id, dn_streams + d.dn_streams_off, dn_srow + d.dn_srow_off, d.dn_unit, d.dn_centre, D, inter, dxq, dxs, dxm, dy);
            else if (gr.n == 3) gemv_expert_mat_vnni_batch<3>(d.dn_code_id, dn_streams + d.dn_streams_off, dn_srow + d.dn_srow_off, d.dn_unit, d.dn_centre, D, inter, dxq, dxs, dxm, dy);
            else gemv_expert_mat_vnni_batch<4>(d.dn_code_id, dn_streams + d.dn_streams_off, dn_srow + d.dn_srow_off, d.dn_unit, d.dn_centre, D, inter, dxq, dxs, dxm, dy);

            for (int m = 0; m < gr.n; ++m) {
                const uint32_t s = static_cast<uint32_t>(gr.slots[m]);
                std::memcpy(slot_out.data() + static_cast<size_t>(s) * D, dn_y[m].data(), static_cast<size_t>(D) * sizeof(float));
            }
        }
    });

    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t r = 0; r < D; ++r) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < K_top; ++k) {
                const uint32_t s = t * K_top + k;
                acc += weights[s] * slot_out[static_cast<size_t>(s) * D + r];
            }
            out_bf16[static_cast<size_t>(t) * D + r] = f32_to_bf16(acc);
        }
    }
}

}  // namespace hy4_cpu_fitq2
