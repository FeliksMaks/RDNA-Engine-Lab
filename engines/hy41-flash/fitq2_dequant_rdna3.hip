// FITQ 2.0 RDNA 3 (gfx1100 / gfx1101) HIP Dequant + GEMV Kernel Skeleton
//
// Standalone pure-device `.hsaco` module matching `fitq2_format.zig` bit-for-bit.
// Compile syntax/codegen check (NO GPU execution):
//   /opt/rocm/bin/hipcc --genco --offload-arch=gfx1100 \
//     --rocm-device-lib-path=/opt/rocm/amdgcn/bitcode \
//     -O3 -std=c++17 fitq2_dequant_rdna3.hip -o fitq2_dequant_gfx1100.hsaco
//
// Supports:
//   - All 15 FITQ 2.0 trellis codes (`fq0p5`..`fq6`) + `plain8`
//   - Input-major `[K/16, N/16, W]` layout (flat U32/U8 stream bytes)
//   - Both F16 `s_row` (published `Hy4.1-flash-FITQ2-3.05bpw`) and F32 `s_row` (TensorFold `fitq2_golden`)
//   - Wave32 FWHT block-128 activation rotation with LSB-first `sign_in` bits
//   - INT4 Engram per-row-scale (`head_dim = 96` or any even width) lookup decode

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace fitq2_rdna3 {

static constexpr uint32_t kTileDim = 16u;
static constexpr uint32_t kTileElems = 256u;
static constexpr float kInvSqrt128 = 0.08838834764831845f;

enum Fam : uint32_t {
    kFamV16Lin  = 0u,
    kFamV16Tern = 1u,
    kFamU4V8    = 2u,
    kFamQ2V8    = 3u,
    kFamQ2      = 4u,
    kFamQ3      = 5u,
    kFamQ4      = 6u,
};

struct CodeSpec {
    uint32_t code_id;
    uint32_t V;
    uint32_t L;
    uint32_t kS;
    uint32_t f_bits;
    uint32_t fam;
    uint32_t sc;
    uint32_t delta;
    uint32_t W_c;
    uint32_t W;
    float centre;
    uint32_t unit_bits;
};

__device__ __constant__ static const uint32_t kFitq2K0[4] = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u
};
__device__ __constant__ static const uint32_t kFitq2K1[4] = {
    0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u
};

// Order matches `fitq2_format.zig` `Code` enum (0..14).
__device__ __constant__ static const CodeSpec kCodeSpecs[15] = {
    { 20050u, 16u, 32u,  8u, 0u, kFamV16Lin,  1u, 0u,  4u,  4u,   1.5f, 0x3F40BFF2u }, // fq0p5
    { 20075u, 16u, 32u, 12u, 0u, kFamV16Tern, 1u, 0u,  6u,  6u,   1.0f, 0x3FA43882u }, // fq0p75
    { 20100u,  8u, 32u,  8u, 0u, kFamU4V8,    1u, 0u,  8u,  8u,   7.5f, 0x3E56958Au }, // fq1
    { 20125u,  8u, 32u, 10u, 0u, kFamQ2V8,    1u, 0u, 10u, 10u,  15.0f, 0x3E18AD25u }, // fq1p25
    { 20150u,  8u, 32u, 12u, 0u, kFamQ2V8,    1u, 0u, 12u, 12u,  15.0f, 0x3E19EED5u }, // fq1p5
    { 20175u,  4u, 32u,  7u, 0u, kFamQ2,      1u, 0u, 14u, 14u,  15.0f, 0x3E24ED9Bu }, // fq1p75
    {  2020u,  4u, 32u,  8u, 0u, kFamQ3,      1u, 0u, 16u, 16u,  22.5f, 0x3E004030u }, // fq2
    { 10325u,  4u, 32u, 10u, 0u, kFamQ3,      1u, 0u, 20u, 20u,  22.5f, 0x3E05617Au }, // fq2p5
    {  2030u,  4u, 32u,  8u, 1u, kFamQ2,      1u, 8u, 16u, 24u,  19.0f, 0x3E18A01Cu }, // fq3
    { 10235u,  4u, 24u,  6u, 2u, kFamQ2,      1u, 4u, 12u, 28u,  21.0f, 0x3E14F4B8u }, // fq3p5
    {     4u,  4u, 32u,  8u, 2u, kFamQ3,      1u, 4u, 16u, 32u,  28.5f, 0x3DF62ACFu }, // fq4
    { 10345u,  4u, 32u, 10u, 2u, kFamQ3,      1u, 4u, 20u, 36u,  28.5f, 0x3DFCE181u }, // fq4p5
    {  1035u,  4u, 32u,  8u, 3u, kFamQ3,      4u, 7u, 16u, 40u, 114.5f, 0x3D073D59u }, // fq5
    { 10355u,  4u, 24u,  6u, 4u, kFamQ3,      3u, 4u, 12u, 44u,  97.5f, 0x3D1DDC2Bu }, // fq5p5
    {  1046u,  4u, 32u,  8u, 4u, kFamQ4,      3u, 4u, 16u, 48u, 120.0f, 0x3D116618u }, // fq6
};

__device__ __forceinline__ float f16_to_f32_bits(uint16_t h) {
    const uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t e = (h >> 10) & 31u;
    uint32_t m = h & 1023u;
    uint32_t bits = 0u;
    if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13);
    } else if (e != 0u) {
        bits = s | ((e + 112u) << 23) | (m << 13);
    } else if (m == 0u) {
        bits = s;
    } else {
        e = 113u;
        while ((m & 1024u) == 0u) {
            m <<= 1;
            --e;
        }
        bits = s | (e << 23) | ((m & 1023u) << 13);
    }
    return __uint_as_float(bits);
}

__device__ __forceinline__ float load_row_scale(const void* s_row, uint32_t row, uint32_t is_f32) {
    if (is_f32 != 0u) {
        return reinterpret_cast<const float*>(s_row)[row];
    }
    return f16_to_f32_bits(reinterpret_cast<const uint16_t*>(s_row)[row]);
}

__device__ __forceinline__ float bf16_to_f32_bits(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    const uint32_t bits = __float_as_uint(x);
    const uint32_t lsb = (bits >> 16) & 1u;
    return static_cast<uint16_t>((bits + 0x7FFFu + lsb) >> 16);
}

__device__ __forceinline__ uint32_t nib_sum4(uint32_t u) {
    return (u & 0x0F0F0F0Fu) + ((u >> 4) & 0x0F0F0F0Fu);
}

__device__ __forceinline__ uint32_t coarse_state(const CodeSpec& sp, const uint32_t* tw, uint32_t t) {
    const uint32_t end = sp.kS * (t + 1u);
    const uint32_t w = (end - 1u) >> 5;
    const uint32_t prev = (w == 0u) ? (sp.W_c - 1u) : (w - 1u);
    const uint32_t sh = ((w + 1u) << 5) - end;
    uint32_t x = __builtin_amdgcn_alignbit(tw[prev], tw[w], sh);
    if (sp.L < 32u) {
        x &= (0xFFFFFFFFu >> (32u - sp.L));
    }
    return x;
}

__device__ __forceinline__ uint32_t fine_word4(const CodeSpec& sp, const uint32_t* wf, uint32_t t) {
    if (sp.f_bits == 0u) return 0u;
    if (sp.f_bits == 1u) return (wf[t >> 3] >> (t & 7u)) & 0x01010101u;
    if (sp.f_bits == 2u) return (wf[t >> 2] >> ((t & 3u) << 1)) & 0x03030303u;
    if (sp.f_bits == 4u) return (wf[t >> 1] >> ((t & 1u) << 2)) & 0x0F0F0F0Fu;
    // f_bits == 3: 3 u32 words per 8 steps
    const uint32_t g = t >> 3;
    const uint32_t ph = t & 7u;
    const uint32_t w0 = wf[3u * g];
    const uint32_t w1 = wf[3u * g + 1u];
    if (ph < 6u) {
        const uint32_t src = (ph < 2u) ? w0 : ((ph < 4u) ? w1 : wf[3u * g + 2u]);
        return (src >> ((ph & 1u) ? 3u : 0u)) & 0x07070707u;
    }
    const uint32_t w2 = wf[3u * g + 2u];
    if (ph == 6u) {
        return ((w0 >> 6) & 0x03030303u) | ((w1 >> 4) & 0x04040404u);
    }
    return ((w1 >> 7) & 0x01010101u) | ((w2 >> 5) & 0x06060606u);
}

// Decodes one 4-element group inside a 16x16 tile (`q_idx` in [0, 64), covering 4 consecutive input cols).
// Matches `fitq2_format.zig` `decodeTile()` byte-for-byte.
__device__ __forceinline__ uint32_t decode_tile_group4(const CodeSpec& sp, const uint32_t* tw, uint32_t q_idx) {
    const uint32_t elem0 = q_idx << 2;
    const uint32_t t = elem0 / sp.V;
    const uint32_t grp = (elem0 % sp.V) >> 2;
    const uint32_t x = coarse_state(sp, tw, t);
    const uint32_t a = x * kFitq2K0[t & 3u];
    const uint32_t b = x * kFitq2K1[t & 3u];

    if (sp.fam == kFamV16Lin) {
        return sp.sc * ((a >> (grp << 1)) & 0x03030303u);
    }
    if (sp.fam == kFamV16Tern) {
        const uint32_t src = a - ((a >> 1) & 0x55555555u);
        return sp.sc * ((src >> (grp << 1)) & 0x03030303u);
    }
    if (sp.fam == kFamU4V8) {
        return sp.sc * ((a >> (grp << 2)) & 0x0F0F0F0Fu);
    }
    if (sp.fam == kFamQ2V8) {
        const uint32_t src = (grp == 0u) ? a : b;
        return sp.sc * nib_sum4(src);
    }

    uint32_t c = nib_sum4(a);
    if (sp.fam == kFamQ3) {
        c += (b & 0x0F0F0F0Fu);
    } else if (sp.fam == kFamQ4) {
        c += nib_sum4(b);
    }
    const uint32_t f = fine_word4(sp, tw + sp.W_c, t);
    return sp.sc * c + sp.delta * f;
}

__device__ __forceinline__ bool read_sign_bit(const uint32_t* sign_bits, uint32_t idx) {
    return (sign_bits != nullptr) && (((sign_bits[idx >> 5] >> (idx & 31u)) & 1u) != 0u);
}

// In-register wave32 FWHT for one 128-element block (4 values per lane).
__device__ __forceinline__ void fwht_wave32_4x(float& v0, float& v1, float& v2, float& v3) {
    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;
    v0 = a0 + a2;
    v2 = a0 - a2;
    v1 = a1 + a3;
    v3 = a1 - a3;
    const uint32_t lane = threadIdx.x & 31u;
#pragma unroll
    for (uint32_t d = 1u; d <= 16u; d <<= 1u) {
        const float o0 = __shfl_xor(v0, static_cast<int>(d), 32);
        const float o1 = __shfl_xor(v1, static_cast<int>(d), 32);
        const float o2 = __shfl_xor(v2, static_cast<int>(d), 32);
        const float o3 = __shfl_xor(v3, static_cast<int>(d), 32);
        const bool hi = ((lane & d) != 0u);
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
}

} // namespace fitq2_rdna3

// ---------------------------------------------------------------------------
// Exported C ABI kernels for TensorFold HIP module loader (`code_object.zig`)
// ---------------------------------------------------------------------------

// Rotate BF16/F32 activations by sign_in + block-128 FWHT into FP32 scratch.
// Grid: (K / 128, M, 1), Block: (32, 1, 1) (one wave32 per 128-channel block).
extern "C" __global__ __launch_bounds__(32) void fitq2_rotate_act_b128_f32(
    const float* __restrict__ x,
    const uint32_t* __restrict__ sign_bits,
    float* __restrict__ x_rot,
    uint32_t M,
    uint32_t K,
    uint32_t x_is_bf16) {
    const uint32_t blk = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (m >= M) return;
    const uint32_t base = (blk << 7) + (lane << 2);
    if (base >= K) return;

    float v[4];
    if (x_is_bf16 != 0u) {
        const uint16_t* row = reinterpret_cast<const uint16_t*>(x) + static_cast<size_t>(m) * K + base;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) v[i] = fitq2_rdna3::bf16_to_f32_bits(row[i]);
    } else {
        const float* row = x + static_cast<size_t>(m) * K + base;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) v[i] = row[i];
    }
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (fitq2_rdna3::read_sign_bit(sign_bits, base + i)) v[i] = -v[i];
    }
    fitq2_rdna3::fwht_wave32_4x(v[0], v[1], v[2], v[3]);
    float* out = x_rot + static_cast<size_t>(m) * K + base;
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) out[i] = v[i] * fitq2_rdna3::kInvSqrt128;
}

// Dequantizes an input-major FITQ 2.0 matrix (`code_idx` in [0, 14]) to rotated-basis FP32 `[N, K]`.
// Grid: (N / 16, K / 16, 1), Block: (64, 1, 1) (1 thread per 4-element group in a 16x16 tile).
extern "C" __global__ __launch_bounds__(64) void fitq2_dequant_matrix_f32(
    const uint32_t* __restrict__ streams,
    const void* __restrict__ s_row,
    float* __restrict__ out_nk,
    uint32_t N,
    uint32_t K,
    uint32_t code_idx,
    uint32_t s_row_is_f32,
    float unit_override) {
    if (code_idx >= 15u) return;
    const uint32_t tn = blockIdx.x;
    const uint32_t tk = blockIdx.y;
    const uint32_t q_idx = threadIdx.x;
    const fitq2_rdna3::CodeSpec sp = fitq2_rdna3::kCodeSpecs[code_idx];
    const float unit = (unit_override > 0.0f) ? unit_override : __uint_as_float(sp.unit_bits);

    const uint32_t tiles_n = N >> 4;
    const size_t tile_off = (static_cast<size_t>(tk) * tiles_n + tn) * sp.W;
    const uint32_t packed = fitq2_rdna3::decode_tile_group4(sp, streams + tile_off, q_idx);

    const uint32_t r = q_idx >> 2;
    const uint32_t c0 = (q_idx & 3u) << 2;
    const uint32_t row = (tn << 4) + r;
    const float sr = fitq2_rdna3::load_row_scale(s_row, row, s_row_is_f32);
    float* dst = out_nk + static_cast<size_t>(row) * K + (tk << 4) + c0;
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const float qv = static_cast<float>((packed >> (i << 3)) & 0xFFu);
        dst[i] = ((qv - sp.centre) * unit) * sr;
    }
}

// Fused FITQ 2.0 dequant + GEMV (single-token decode): y[n] = sum_k x_rot[k] * W_rot[n, k].
// Grid: (N / 16, 1, 1), Block: (64, 1, 1) — 4 threads cooperate per output row across each 16-wide K tile.
extern "C" __global__ __launch_bounds__(64) void fitq2_gemv_f32(
    const uint32_t* __restrict__ streams,
    const void* __restrict__ s_row,
    const float* __restrict__ x_rot,
    float* __restrict__ y_out,
    uint32_t N,
    uint32_t K,
    uint32_t code_idx,
    uint32_t s_row_is_f32,
    float unit_override,
    uint32_t out_is_bf16) {
    if (code_idx >= 15u) return;
    const uint32_t tn = blockIdx.x;
    const uint32_t q_idx = threadIdx.x;
    const uint32_t r = q_idx >> 2;          // [0, 16)
    const uint32_t cg = q_idx & 3u;         // [0, 4) -> 4 cols each
    const uint32_t tiles_n = N >> 4;
    const uint32_t tiles_k = K >> 4;

    const fitq2_rdna3::CodeSpec sp = fitq2_rdna3::kCodeSpecs[code_idx];
    const float unit = (unit_override > 0.0f) ? unit_override : __uint_as_float(sp.unit_bits);
    const size_t stride = static_cast<size_t>(tiles_n) * sp.W;
    const uint32_t* tw = streams + static_cast<size_t>(tn) * sp.W;

    float acc = 0.0f;
    for (uint32_t tk = 0u; tk < tiles_k; ++tk, tw += stride) {
        const uint32_t packed = fitq2_rdna3::decode_tile_group4(sp, tw, q_idx);
        const float* x_blk = x_rot + (tk << 4) + (cg << 2);
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const float qv = static_cast<float>((packed >> (i << 3)) & 0xFFu);
            acc += (qv - sp.centre) * x_blk[i];
        }
    }

    // Reduce the 4 threads sharing output row `r` inside wave32 (xor 1, xor 2).
    acc += __shfl_xor(acc, 1, 32);
    acc += __shfl_xor(acc, 2, 32);

    if (cg == 0u) {
        const uint32_t row = (tn << 4) + r;
        const float sr = fitq2_rdna3::load_row_scale(s_row, row, s_row_is_f32);
        const float val = (acc * unit) * sr;
        if (out_is_bf16 != 0u) {
            reinterpret_cast<uint16_t*>(y_out)[row] = fitq2_rdna3::f32_to_bf16_rn(val);
        } else {
            y_out[row] = val;
        }
    }
}

// INT4 Engram lookup decode: `out[i, d] = (nibble(qweight[row_ids[i], d]) - 8) * f16_scale[row_ids[i]]`.
// Grid: (num_ids, 1, 1), Block: (head_dim / 2, 1, 1) (1 thread per byte / 2 elements).
extern "C" __global__ void fitq2_engram_int4_lookup_f32(
    const uint8_t* __restrict__ qweight,
    const uint16_t* __restrict__ scales_f16,
    const int64_t* __restrict__ row_ids,
    float* __restrict__ out,
    uint32_t num_ids,
    uint32_t head_dim) {
    const uint32_t idx = blockIdx.x;
    const uint32_t b = threadIdx.x;
    const uint32_t row_bytes = head_dim >> 1;
    if (idx >= num_ids || b >= row_bytes) return;
    const int64_t row = row_ids[idx];
    const float scale = fitq2_rdna3::f16_to_f32_bits(scales_f16[row]);
    const uint8_t byte = qweight[static_cast<size_t>(row) * row_bytes + b];
    const float v0 = (static_cast<float>(byte & 0x0Fu) - 8.0f) * scale;
    const float v1 = (static_cast<float>((byte >> 4) & 0x0Fu) - 8.0f) * scale;
    float* dst = out + static_cast<size_t>(idx) * head_dim + (b << 1);
    dst[0] = v0;
    dst[1] = v1;
}

// ---------------------------------------------------------------------------
// RDNA 3 Fast Row-Owner FITQ 2.0 GEMV Kernels (gfx1100: 617-697 GB/s, gfx1101: 434-559 GB/s)
// Key win: 1 thread owns all 4 groups (cg=0..3) of row `r` inside a 16x16 tile ->
//   4x fewer global loads, zero __shfl_xor, algebraic `- CENTRE * acc_x`, zero LDS in loop.
// ---------------------------------------------------------------------------
namespace fitq2_rdna3 {

__device__ __forceinline__ uint32_t decode_fq4_pre(uint32_t wp, uint32_t wc, uint32_t wf, uint32_t ph) {
    const uint32_t x = __builtin_amdgcn_alignbit(wp, wc, 24u - (ph << 3));
    const uint32_t c = nib_sum4(x * kFitq2K0[ph]) + ((x * kFitq2K1[ph]) & 0x0F0F0F0Fu);
    const uint32_t f = (wf >> (ph << 1)) & 0x03030303u;
    return c + (f << 2);
}

__device__ __forceinline__ uint32_t decode_fq6_pre(uint32_t wp, uint32_t wc, uint32_t wf, uint32_t ph) {
    const uint32_t x = __builtin_amdgcn_alignbit(wp, wc, 24u - (ph << 3));
    const uint32_t c = nib_sum4(x * kFitq2K0[ph]) + nib_sum4(x * kFitq2K1[ph]);
    const uint32_t f = (wf >> ((ph & 1u) << 2)) & 0x0F0F0F0Fu;
    return 3u * c + (f << 2);
}

// Unified zero-branch per-step decoder covering ALL 6 Hy4.1/NemoChonk FITQ 2.0 codes
template <int CODE> struct FastCodeTrait;
template <> struct FastCodeTrait<7>  { static constexpr uint32_t W = 20u; static constexpr float C = 22.5f;  }; // fq2p5
template <> struct FastCodeTrait<8>  { static constexpr uint32_t W = 24u; static constexpr float C = 19.0f;  }; // fq3
template <> struct FastCodeTrait<9>  { static constexpr uint32_t W = 28u; static constexpr float C = 21.0f;  }; // fq3p5
template <> struct FastCodeTrait<10> { static constexpr uint32_t W = 32u; static constexpr float C = 28.5f;  }; // fq4
template <> struct FastCodeTrait<12> { static constexpr uint32_t W = 40u; static constexpr float C = 114.5f; }; // fq5
template <> struct FastCodeTrait<14> { static constexpr uint32_t W = 48u; static constexpr float C = 120.0f; }; // fq6

template <int CODE>
__device__ __forceinline__ uint32_t decode_step_fast(const uint32_t* __restrict__ tw, uint32_t t) {
    if constexpr (CODE == 7) {
        const uint32_t end = 10u * (t + 1u);
        const uint32_t w = (end - 1u) >> 5;
        const uint32_t prev = (w == 0u) ? 19u : (w - 1u);
        const uint32_t x = __builtin_amdgcn_alignbit(tw[prev], tw[w], ((w + 1u) << 5) - end);
        const uint32_t ph = t & 3u;
        return nib_sum4(x * kFitq2K0[ph]) + ((x * kFitq2K1[ph]) & 0x0F0F0F0Fu);
    } else if constexpr (CODE == 8) {
        const uint32_t w = t >> 2;
        const uint32_t prev = (w == 0u) ? 15u : (w - 1u);
        const uint32_t x = __builtin_amdgcn_alignbit(tw[prev], tw[w], 24u - ((t & 3u) << 3));
        return nib_sum4(x * kFitq2K0[t & 3u]) + (((tw[16u + (t >> 3)] >> (t & 7u)) & 0x01010101u) << 3);
    } else if constexpr (CODE == 9) {
        const uint32_t end = 6u * (t + 1u);
        const uint32_t w = (end - 1u) >> 5;
        const uint32_t prev = (w == 0u) ? 11u : (w - 1u);
        const uint32_t x = __builtin_amdgcn_alignbit(tw[prev], tw[w], ((w + 1u) << 5) - end) & 0x00FFFFFFu;
        return nib_sum4(x * kFitq2K0[t & 3u]) + (((tw[12u + (t >> 2)] >> ((t & 3u) << 1)) & 0x03030303u) << 2);
    } else if constexpr (CODE == 10) {
        const uint32_t w = t >> 2;
        const uint32_t prev = (w == 0u) ? 15u : (w - 1u);
        const uint32_t ph = t & 3u;
        const uint32_t x = __builtin_amdgcn_alignbit(tw[prev], tw[w], 24u - (ph << 3));
        return nib_sum4(x * kFitq2K0[ph]) + ((x * kFitq2K1[ph]) & 0x0F0F0F0Fu)
             + (((tw[16u + w] >> (ph << 1)) & 0x03030303u) << 2);
    } else if constexpr (CODE == 12) {
        const uint32_t w = t >> 2;
        const uint32_t prev = (w == 0u) ? 15u : (w - 1u);
        const uint32_t ph4 = t & 3u;
        const uint32_t x = __builtin_amdgcn_alignbit(tw[prev], tw[w], 24u - (ph4 << 3));
        const uint32_t c = nib_sum4(x * kFitq2K0[ph4]) + ((x * kFitq2K1[ph4]) & 0x0F0F0F0Fu);
        const uint32_t g = t >> 3, ph = t & 7u;
        const uint32_t* wf = tw + 16u;
        const uint32_t w0 = wf[3u * g], w1 = wf[3u * g + 1u];
        uint32_t f;
        if (ph < 6u) {
            const uint32_t src = (ph < 2u) ? w0 : ((ph < 4u) ? w1 : wf[3u * g + 2u]);
            f = (src >> ((ph & 1u) ? 3u : 0u)) & 0x07070707u;
        } else {
            const uint32_t w2 = wf[3u * g + 2u];
            f = (ph == 6u) ? (((w0 >> 6) & 0x03030303u) | ((w1 >> 4) & 0x04040404u))
                           : (((w1 >> 7) & 0x01010101u) | ((w2 >> 5) & 0x06060606u));
        }
        return (c << 2) + 7u * f;
    } else {
        const uint32_t w = t >> 2;
        const uint32_t prev = (w == 0u) ? 15u : (w - 1u);
        const uint32_t ph4 = t & 3u;
        const uint32_t x = __builtin_amdgcn_alignbit(tw[prev], tw[w], 24u - (ph4 << 3));
        return 3u * (nib_sum4(x * kFitq2K0[ph4]) + nib_sum4(x * kFitq2K1[ph4]))
             + (((tw[16u + (t >> 1)] >> ((t & 1u) << 2)) & 0x0F0F0F0Fu) << 2);
    }
}

template <int CODE, int KG>
__device__ __forceinline__ void moe_grouped_sudot4_impl(
    const uint32_t* const* __restrict__ st_ptrs, const uint16_t* const* __restrict__ sr_ptrs,
    const int* __restrict__ exp_ids, const int32_t* __restrict__ xq8, const float* __restrict__ xs,
    const int32_t* __restrict__ xqsum, float* __restrict__ y_out, uint32_t N, uint32_t K, float unit) {
    constexpr uint32_t W = FastCodeTrait<CODE>::W;
    constexpr float C = FastCodeTrait<CODE>::C;
    __shared__ float sm[KG][16];
    const uint32_t e_slot = blockIdx.z;
    const int e_id = exp_ids[e_slot];
    const uint32_t* st = st_ptrs[e_id];
    const uint16_t* sr = sr_ptrs[e_id];
    float* y = y_out + static_cast<size_t>(e_slot) * N;
    const uint32_t tn = blockIdx.x, kg = threadIdx.x >> 4, r = threadIdx.x & 15u;
    const uint32_t tiles_n = N >> 4, tiles_k = K >> 4;
    const size_t stride = static_cast<size_t>(tiles_n) * W;
    const uint32_t* tw = st + (static_cast<size_t>(kg) * tiles_n + tn) * W;
    const uint32_t t0 = r << 2;
    float acc = 0.0f;
    for (uint32_t tk = kg; tk < tiles_k; tk += KG, tw += stride * KG) {
        const int4 xq = *reinterpret_cast<const int4*>(xq8 + (tk << 2));
        int32_t d = 0;
        d = __builtin_amdgcn_sudot4(false, static_cast<int32_t>(decode_step_fast<CODE>(tw, t0)),      true, xq.x, d, false);
        d = __builtin_amdgcn_sudot4(false, static_cast<int32_t>(decode_step_fast<CODE>(tw, t0 + 1u)), true, xq.y, d, false);
        d = __builtin_amdgcn_sudot4(false, static_cast<int32_t>(decode_step_fast<CODE>(tw, t0 + 2u)), true, xq.z, d, false);
        d = __builtin_amdgcn_sudot4(false, static_cast<int32_t>(decode_step_fast<CODE>(tw, t0 + 3u)), true, xq.w, d, false);
        acc += (static_cast<float>(d) - C * static_cast<float>(xqsum[tk])) * xs[tk];
    }
    sm[kg][r] = acc;
    __syncthreads();
    if (kg == 0u) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < KG; ++i) s += sm[i][r];
        const uint32_t row = (tn << 4) + r;
        y[row] = (s * unit) * f16_to_f32_bits(sr[row]);
    }
}

template <int CODE, int KG>
__device__ __forceinline__ void dense_row_f32_fast_impl(
    const uint32_t* __restrict__ streams, const void* __restrict__ s_row,
    const float* __restrict__ x_rot, float* __restrict__ y_out,
    uint32_t N, uint32_t K, uint32_t is_f32, float unit, uint32_t out_is_bf16) {
    constexpr uint32_t W = FastCodeTrait<CODE>::W;
    constexpr float C = FastCodeTrait<CODE>::C;
    __shared__ float sm[KG][16];
    const uint32_t tn = blockIdx.x, kg = threadIdx.x >> 4, r = threadIdx.x & 15u;
    const uint32_t tiles_n = N >> 4, tiles_k = K >> 4;
    const size_t stride = static_cast<size_t>(tiles_n) * W;
    const uint32_t* tw = streams + (static_cast<size_t>(kg) * tiles_n + tn) * W;
    const uint32_t t0 = r << 2;
    float aq = 0.0f, ax = 0.0f;
    for (uint32_t tk = kg; tk < tiles_k; tk += KG, tw += stride * KG) {
        const float* xp = x_rot + (tk << 4);
        const float4 x0 = *reinterpret_cast<const float4*>(xp);
        const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
        const float4 x2 = *reinterpret_cast<const float4*>(xp + 8);
        const float4 x3 = *reinterpret_cast<const float4*>(xp + 12);
        ax += (x0.x+x0.y+x0.z+x0.w)+(x1.x+x1.y+x1.z+x1.w)+(x2.x+x2.y+x2.z+x2.w)+(x3.x+x3.y+x3.z+x3.w);
        const uint32_t p0 = decode_step_fast<CODE>(tw, t0);
        const uint32_t p1 = decode_step_fast<CODE>(tw, t0 + 1u);
        const uint32_t p2 = decode_step_fast<CODE>(tw, t0 + 2u);
        const uint32_t p3 = decode_step_fast<CODE>(tw, t0 + 3u);
        aq += float(p0&255)*x0.x+float((p0>>8)&255)*x0.y+float((p0>>16)&255)*x0.z+float(p0>>24)*x0.w
            + float(p1&255)*x1.x+float((p1>>8)&255)*x1.y+float((p1>>16)&255)*x1.z+float(p1>>24)*x1.w
            + float(p2&255)*x2.x+float((p2>>8)&255)*x2.y+float((p2>>16)&255)*x2.z+float(p2>>24)*x2.w
            + float(p3&255)*x3.x+float((p3>>8)&255)*x3.y+float((p3>>16)&255)*x3.z+float(p3>>24)*x3.w;
    }
    sm[kg][r] = aq - C * ax;
    __syncthreads();
    if (kg == 0u) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < KG; ++i) s += sm[i][r];
        const uint32_t row = (tn << 4) + r;
        const float val = (s * unit) * load_row_scale(s_row, row, is_f32);
        if (out_is_bf16 != 0u) reinterpret_cast<uint16_t*>(y_out)[row] = f32_to_bf16_rn(val);
        else y_out[row] = val;
    }
}

template <int CODE, int KGROUPS, int TILES_PER_BLK>
__device__ __forceinline__ void row_owner_f32_impl(
    const uint32_t* __restrict__ streams, const void* __restrict__ s_row,
    const float* __restrict__ x_rot, float* __restrict__ y_out,
    uint32_t N, uint32_t K, uint32_t is_f32, float unit, uint32_t out_is_bf16) {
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

    float acc_q = 0.0f, acc_x = 0.0f;
    for (uint32_t tk = kg; tk < tiles_k; tk += KGROUPS, tw += stride * KGROUPS) {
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
    smem[kg][rem] = acc_q - CENTRE * acc_x;
    __syncthreads();
    if (kg == 0u) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < KGROUPS; ++i) sum += smem[i][rem];
        const uint32_t row = (tn << 4) + r;
        const float val = (sum * unit) * load_row_scale(s_row, row, is_f32);
        if (out_is_bf16 != 0u) reinterpret_cast<uint16_t*>(y_out)[row] = f32_to_bf16_rn(val);
        else y_out[row] = val;
    }
}

template <int CODE, int KGROUPS, int TILES_PER_BLK>
__device__ __forceinline__ void row_owner_sudot4_impl(
    const uint32_t* __restrict__ streams, const void* __restrict__ s_row,
    const int32_t* __restrict__ x_q8, const float* __restrict__ x_scale, const int32_t* __restrict__ x_qsum,
    float* __restrict__ y_out, uint32_t N, uint32_t K, uint32_t is_f32, float unit, uint32_t out_is_bf16) {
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
    smem[kg][rem] = acc;
    __syncthreads();
    if (kg == 0u) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < KGROUPS; ++i) sum += smem[i][rem];
        const uint32_t row = (tn << 4) + r;
        const float val = (sum * unit) * load_row_scale(s_row, row, is_f32);
        if (out_is_bf16 != 0u) reinterpret_cast<uint16_t*>(y_out)[row] = f32_to_bf16_rn(val);
        else y_out[row] = val;
    }
}

} // namespace fitq2_rdna3

// Grid: (N / 16, 1, 1), Block: (256, 1, 1) — best for wide-K fq4 (617.5 GB/s gfx1100, 434.2 GB/s gfx1101)
extern "C" __global__ __launch_bounds__(256) void fitq2_gemv_fq4_row_f32(
    const uint32_t* __restrict__ streams, const void* __restrict__ s_row,
    const float* __restrict__ x_rot, float* __restrict__ y_out,
    uint32_t N, uint32_t K, uint32_t s_row_is_f32, float unit_override, uint32_t out_is_bf16) {
    const float unit = (unit_override > 0.0f) ? unit_override : __uint_as_float(fitq2_rdna3::kCodeSpecs[10].unit_bits);
    fitq2_rdna3::row_owner_f32_impl<10, 16, 1>(streams, s_row, x_rot, y_out, N, K, s_row_is_f32, unit, out_is_bf16);
}

// Grid: (N / 64, 1, 1), Block: (256, 1, 1) — best for tall-N fq6 (684.9 GB/s gfx1100, 533.4 GB/s gfx1101)
extern "C" __global__ __launch_bounds__(256) void fitq2_gemv_fq6_row_f32(
    const uint32_t* __restrict__ streams, const void* __restrict__ s_row,
    const float* __restrict__ x_rot, float* __restrict__ y_out,
    uint32_t N, uint32_t K, uint32_t s_row_is_f32, float unit_override, uint32_t out_is_bf16) {
    const float unit = (unit_override > 0.0f) ? unit_override : __uint_as_float(fitq2_rdna3::kCodeSpecs[14].unit_bits);
    fitq2_rdna3::row_owner_f32_impl<14, 4, 4>(streams, s_row, x_rot, y_out, N, K, s_row_is_f32, unit, out_is_bf16);
}

// Grid: (N / 16, 1, 1), Block: (256, 1, 1) — int8 sudot4 fq4 (657.4 GB/s gfx1100, 532.7 GB/s gfx1101)
extern "C" __global__ __launch_bounds__(256) void fitq2_gemv_fq4_row_sudot4(
    const uint32_t* __restrict__ streams, const void* __restrict__ s_row,
    const int32_t* __restrict__ x_q8, const float* __restrict__ x_scale, const int32_t* __restrict__ x_qsum,
    float* __restrict__ y_out, uint32_t N, uint32_t K, uint32_t s_row_is_f32, float unit_override, uint32_t out_is_bf16) {
    const float unit = (unit_override > 0.0f) ? unit_override : __uint_as_float(fitq2_rdna3::kCodeSpecs[10].unit_bits);
    fitq2_rdna3::row_owner_sudot4_impl<10, 16, 1>(streams, s_row, x_q8, x_scale, x_qsum, y_out, N, K, s_row_is_f32, unit, out_is_bf16);
}

// Grid: (N / 64, 1, 1), Block: (256, 1, 1) — int8 sudot4 fq6 (697.2 GB/s gfx1100, 559.0 GB/s gfx1101)
extern "C" __global__ __launch_bounds__(256) void fitq2_gemv_fq6_row_sudot4(
    const uint32_t* __restrict__ streams, const void* __restrict__ s_row,
    const int32_t* __restrict__ x_q8, const float* __restrict__ x_scale, const int32_t* __restrict__ x_qsum,
    float* __restrict__ y_out, uint32_t N, uint32_t K, uint32_t s_row_is_f32, float unit_override, uint32_t out_is_bf16) {
    const float unit = (unit_override > 0.0f) ? unit_override : __uint_as_float(fitq2_rdna3::kCodeSpecs[14].unit_bits);
    fitq2_rdna3::row_owner_sudot4_impl<14, 4, 4>(streams, s_row, x_q8, x_scale, x_qsum, y_out, N, K, s_row_is_f32, unit, out_is_bf16);
}

// Grid: (N / 16, 1, 1), Block: (256, 1, 1) — Hy4.1 fq5 self_attn FP32-exact (540.0 GB/s gfx1100)
extern "C" __global__ __launch_bounds__(256) void fitq2_gemv_fq5_row_f32(
    const uint32_t* __restrict__ streams, const void* __restrict__ s_row,
    const float* __restrict__ x_rot, float* __restrict__ y_out,
    uint32_t N, uint32_t K, uint32_t s_row_is_f32, float unit_override, uint32_t out_is_bf16) {
    const float unit = (unit_override > 0.0f) ? unit_override : __uint_as_float(fitq2_rdna3::kCodeSpecs[12].unit_bits);
    fitq2_rdna3::dense_row_f32_fast_impl<12, 16>(streams, s_row, x_rot, y_out, N, K, s_row_is_f32, unit, out_is_bf16);
}

// Grouped k-expert MoE kernels: Grid: (N / 16, 1, num_active_experts), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void fitq2_moe_grouped_fq2p5_sudot4(
    const uint32_t* const* __restrict__ st_ptrs, const uint16_t* const* __restrict__ sr_ptrs,
    const int* __restrict__ exp_ids, const int32_t* __restrict__ xq8, const float* __restrict__ xs,
    const int32_t* __restrict__ xqsum, float* __restrict__ y_out, uint32_t N, uint32_t K, float unit_override) {
    const float unit = (unit_override > 0.0f) ? unit_override : __uint_as_float(fitq2_rdna3::kCodeSpecs[7].unit_bits);
    fitq2_rdna3::moe_grouped_sudot4_impl<7, 16>(st_ptrs, sr_ptrs, exp_ids, xq8, xs, xqsum, y_out, N, K, unit);
}

extern "C" __global__ __launch_bounds__(256) void fitq2_moe_grouped_fq3_sudot4(
    const uint32_t* const* __restrict__ st_ptrs, const uint16_t* const* __restrict__ sr_ptrs,
    const int* __restrict__ exp_ids, const int32_t* __restrict__ xq8, const float* __restrict__ xs,
    const int32_t* __restrict__ xqsum, float* __restrict__ y_out, uint32_t N, uint32_t K, float unit_override) {
    const float unit = (unit_override > 0.0f) ? unit_override : __uint_as_float(fitq2_rdna3::kCodeSpecs[8].unit_bits);
    fitq2_rdna3::moe_grouped_sudot4_impl<8, 16>(st_ptrs, sr_ptrs, exp_ids, xq8, xs, xqsum, y_out, N, K, unit);
}

extern "C" __global__ __launch_bounds__(256) void fitq2_moe_grouped_fq3p5_sudot4(
    const uint32_t* const* __restrict__ st_ptrs, const uint16_t* const* __restrict__ sr_ptrs,
    const int* __restrict__ exp_ids, const int32_t* __restrict__ xq8, const float* __restrict__ xs,
    const int32_t* __restrict__ xqsum, float* __restrict__ y_out, uint32_t N, uint32_t K, float unit_override) {
    const float unit = (unit_override > 0.0f) ? unit_override : __uint_as_float(fitq2_rdna3::kCodeSpecs[9].unit_bits);
    fitq2_rdna3::moe_grouped_sudot4_impl<9, 16>(st_ptrs, sr_ptrs, exp_ids, xq8, xs, xqsum, y_out, N, K, unit);
}
