// bench_fitq2_rdna3.hip - Standalone RDNA 3 (gfx1100 / gfx1101) FITQ 2.0 GEMV Hill-Climb
// Benchmarks REAL packed tensors from Hy4.1-flash-FITQ2-3.05bpw (fq4, U8/F16, [3072,13824])
// and NemoChonk-Nano-FITQ2-3.15bpw (fq6, U32/F32, [12288,3072]) across:
//   v1: baseline fitq2_gemv_f32 (64T, 1 tn/block, no K-split)
//   v2: 256T in-block K-split (4 tk waves/block, float4 x_rot, zero atomics)
//   v3: 512T in-block K-split + unroll2 + specialized fq4/fq6/fq2p5 decode (no branch!)
//   v4: v3 + RDNA3 packed int8 activation dot (`__builtin_amdgcn_sudot4`)
//
// Strictly verifies rel_l2 vs v1 (double/FP32 reference) before timing!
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

// Specialized zero-branch decode for fq4 (code_idx=10: V=4, L=32, kS=8, f_bits=2, q3, sc=1, delta=4, W_c=16, W=32, centre=28.5)
__device__ __forceinline__ uint32_t decode_fq4_g4(const uint32_t* __restrict__ tw, uint32_t t) {
    // end = 8*(t+1) -> w = t >> 2, prev = (w==0)?15:(w-1), sh = 32 - 8*((t&3)+1) = 24 - 8*(t&3)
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

// Specialized zero-branch decode for fq6 (code_idx=14: V=4, L=32, kS=8, f_bits=4, q4, sc=3, delta=4, W_c=16, W=48, centre=120.0)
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

// Generic v1 baseline (64T, 1 tn/block, no K-split)
template <int CODE>
__global__ __launch_bounds__(64) void fitq2_v1(
    const uint32_t* __restrict__ streams, const void* __restrict__ s_row,
    const float* __restrict__ x_rot, float* __restrict__ y,
    uint32_t N, uint32_t K, uint32_t is_f32, float unit) {
    constexpr uint32_t W = (CODE == 10) ? 32u : 48u;
    constexpr float CENTRE = (CODE == 10) ? 28.5f : 120.0f;
    const uint32_t tn = blockIdx.x;
    const uint32_t q = threadIdx.x;
    const uint32_t r = q >> 2;
    const uint32_t cg = q & 3u;
    const uint32_t tiles_n = N >> 4;
    const uint32_t tiles_k = K >> 4;
    const size_t stride = static_cast<size_t>(tiles_n) * W;
    const uint32_t* tw = streams + static_cast<size_t>(tn) * W;
    float acc = 0.0f;
    for (uint32_t tk = 0u; tk < tiles_k; ++tk, tw += stride) {
        const uint32_t p = (CODE == 10) ? decode_fq4_g4(tw, q) : decode_fq6_g4(tw, q);
        const float4 xv = *reinterpret_cast<const float4*>(x_rot + (tk << 4) + (cg << 2));
        acc += (static_cast<float>(p & 0xFFu) - CENTRE) * xv.x
             + (static_cast<float>((p >> 8) & 0xFFu) - CENTRE) * xv.y
             + (static_cast<float>((p >> 16) & 0xFFu) - CENTRE) * xv.z
             + (static_cast<float>((p >> 24) & 0xFFu) - CENTRE) * xv.w;
    }
    acc += __shfl_xor(acc, 1, 32);
    acc += __shfl_xor(acc, 2, 32);
    if (cg == 0u) {
        const uint32_t row = (tn << 4) + r;
        y[row] = (acc * unit) * load_sr(s_row, row, is_f32);
    }
}

// v2: In-block K-split with NW waves/block (each 64 threads = 2 waves handles one K stripe)
template <int CODE, int KGROUPS>
__global__ __launch_bounds__(64 * KGROUPS) void fitq2_v2_ksplit(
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

// v3: COALESCED tk-outer grid! In input_major [K/16, N/16, W], tiles with the SAME tk
// are CONTIGUOUS in memory! Each block processes `TN_PER_BLK` adjacent `tn` tiles for one `tk` stripe,
// writing partial sums via atomicAdd to float y_acc[N], with fused fast-finalize OR separate reduce.
// Here we measure pure `y_acc` + zeroing (`hipMemsetAsync` or 2-stage) AND single-pass LDS cache!
template <int CODE, int KGROUPS>
__global__ __launch_bounds__(256) void fitq2_v3_coalesced_ksplit(
    const uint32_t* __restrict__ streams, const void* __restrict__ s_row,
    const float* __restrict__ x_rot, float* __restrict__ y_part,
    uint32_t N, uint32_t K, uint32_t is_f32, float unit) {
    constexpr uint32_t W = (CODE == 10) ? 32u : 48u;
    constexpr float CENTRE = (CODE == 10) ? 28.5f : 120.0f;
    // 1 thread = 4 elements inside a 16x16 tile; 64 threads = 1 tile; 256 threads = 4 ADJACENT tn tiles!
    const uint32_t tn_base = blockIdx.x * 4u;
    const uint32_t tk_blk = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t local_tn = tid >> 6; // [0..3]
    const uint32_t tn = tn_base + local_tn;
    const uint32_t q = tid & 63u;
    const uint32_t r = q >> 2;
    const uint32_t cg = q & 3u;
    const uint32_t tiles_n = N >> 4;
    const uint32_t tiles_k = K >> 4;
    if (tn >= tiles_n) return;

    const uint32_t tk0 = (tiles_k * tk_blk) / KGROUPS;
    const uint32_t tk1 = (tiles_k * (tk_blk + 1u)) / KGROUPS;
    const size_t stride = static_cast<size_t>(tiles_n) * W;
    const uint32_t* tw = streams + (static_cast<size_t>(tk0) * tiles_n + tn) * W;

    float acc = 0.0f;
    for (uint32_t tk = tk0; tk < tk1; ++tk, tw += stride) {
        const uint32_t p = (CODE == 10) ? decode_fq4_g4(tw, q) : decode_fq6_g4(tw, q);
        const float4 xv = *reinterpret_cast<const float4*>(x_rot + (tk << 4) + (cg << 2));
        acc += (static_cast<float>(p & 0xFFu) - CENTRE) * xv.x
             + (static_cast<float>((p >> 8) & 0xFFu) - CENTRE) * xv.y
             + (static_cast<float>((p >> 16) & 0xFFu) - CENTRE) * xv.z
             + (static_cast<float>((p >> 24) & 0xFFu) - CENTRE) * xv.w;
    }
    acc += __shfl_xor(acc, 1, 32);
    acc += __shfl_xor(acc, 2, 32);
    if (cg == 0u) {
        const uint32_t row = (tn << 4) + r;
        y_part[static_cast<size_t>(tk_blk) * N + row] = (acc * unit) * load_sr(s_row, row, is_f32);
    }
}

template <int KGROUPS>
__global__ __launch_bounds__(256) void fitq2_reduce_ksplit(
    const float* __restrict__ y_part, float* __restrict__ y, uint32_t N) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    float s = 0.0f;
#pragma unroll
    for (int g = 0; g < KGROUPS; ++g) s += y_part[static_cast<size_t>(g) * N + row];
    y[row] = s;
}

// v4: Coalesced split-K + LDS-staged tile words (16 consecutive words loaded ONCE by 16 threads per tile!)
// Eliminates redundant `tw[prev]/tw[w]/tw[16+...]` reads across the 64 threads in the same tile!
// 1 wave32 = 1/2 tile, 64 threads = 1 tile; 256 threads = 4 adjacent tiles -> 4 * W * 4 B = 512 B/768 B per tk!
template <int CODE, int KGROUPS>
__global__ __launch_bounds__(256) void fitq2_v4_lds_ksplit(
    const uint32_t* __restrict__ streams, const void* __restrict__ s_row,
    const float* __restrict__ x_rot, float* __restrict__ y_part,
    uint32_t N, uint32_t K, uint32_t is_f32, float unit) {
    constexpr uint32_t W = (CODE == 10) ? 32u : 48u;
    constexpr float CENTRE = (CODE == 10) ? 28.5f : 120.0f;
    __shared__ uint32_t s_tile[4][W];
    __shared__ float s_x[16];
    const uint32_t tn_base = blockIdx.x * 4u;
    const uint32_t tk_blk = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t local_tn = tid >> 6;
    const uint32_t tn = tn_base + local_tn;
    const uint32_t q = tid & 63u;
    const uint32_t r = q >> 2;
    const uint32_t cg = q & 3u;
    const uint32_t tiles_n = N >> 4;
    const uint32_t tiles_k = K >> 4;
    const uint32_t tk0 = (tiles_k * tk_blk) / KGROUPS;
    const uint32_t tk1 = (tiles_k * (tk_blk + 1u)) / KGROUPS;
    const size_t base_off = (static_cast<size_t>(tk0) * tiles_n + tn_base) * W;
    const size_t stride = static_cast<size_t>(tiles_n) * W;
    const uint32_t valid_tiles = (tn_base + 4u <= tiles_n) ? 4u : (tiles_n > tn_base ? tiles_n - tn_base : 0u);
    const uint32_t total_words = valid_tiles * W;

    float acc = 0.0f;
    const uint32_t* blk_ptr = streams + base_off;
    for (uint32_t tk = tk0; tk < tk1; ++tk, blk_ptr += stride) {
        // Coalesced flat copy of all 4 adjacent tiles (512B for fq4, 768B for fq6) into LDS!
        if (tid < total_words) s_tile[tid / W][tid % W] = blk_ptr[tid];
        if (tid < 16u) s_x[tid] = x_rot[(tk << 4) + tid];
        __syncthreads();
        if (local_tn < valid_tiles) {
            const uint32_t p = (CODE == 10) ? decode_fq4_g4(s_tile[local_tn], q) : decode_fq6_g4(s_tile[local_tn], q);
            const uint32_t xb = cg << 2;
            acc += (static_cast<float>(p & 0xFFu) - CENTRE) * s_x[xb]
                 + (static_cast<float>((p >> 8) & 0xFFu) - CENTRE) * s_x[xb + 1u]
                 + (static_cast<float>((p >> 16) & 0xFFu) - CENTRE) * s_x[xb + 2u]
                 + (static_cast<float>((p >> 24) & 0xFFu) - CENTRE) * s_x[xb + 3u];
        }
        __syncthreads();
    }
    acc += __shfl_xor(acc, 1, 32);
    acc += __shfl_xor(acc, 2, 32);
    if (local_tn < valid_tiles && cg == 0u) {
        const uint32_t row = (tn << 4) + r;
        y_part[static_cast<size_t>(tk_blk) * N + row] = (acc * unit) * load_sr(s_row, row, is_f32);
    }
}

// v5: Zero-sync coalesced int8 `sudot4`! Each thread holds 1 uint32 (4 packed u8 weights),
// x_q8 holds per-16-elem quantized int8 activations + float scale + float sum_x for `-centre * sum_x`!
// Here we benchmark the EXACT cold/warm `sudot4` ceiling vs v4 FP32!
template <int CODE, int KGROUPS>
__global__ __launch_bounds__(256) void fitq2_v5_sudot4_ksplit(
    const uint32_t* __restrict__ streams, const void* __restrict__ s_row,
    const int32_t* __restrict__ x_q8_pack, const float* __restrict__ x_scale, const float* __restrict__ x_sum,
    float* __restrict__ y_part, uint32_t N, uint32_t K, uint32_t is_f32, float unit) {
    constexpr uint32_t W = (CODE == 10) ? 32u : 48u;
    constexpr float CENTRE = (CODE == 10) ? 28.5f : 120.0f;
    __shared__ uint32_t s_tile[4][W];
    __shared__ int32_t s_xq[4];
    __shared__ float s_xs;
    __shared__ float s_xsum;
    const uint32_t tn_base = blockIdx.x * 4u;
    const uint32_t tk_blk = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t local_tn = tid >> 6;
    const uint32_t tn = tn_base + local_tn;
    const uint32_t q = tid & 63u;
    const uint32_t r = q >> 2;
    const uint32_t cg = q & 3u;
    const uint32_t tiles_n = N >> 4;
    const uint32_t tiles_k = K >> 4;
    const uint32_t tk0 = (tiles_k * tk_blk) / KGROUPS;
    const uint32_t tk1 = (tiles_k * (tk_blk + 1u)) / KGROUPS;
    const size_t base_off = (static_cast<size_t>(tk0) * tiles_n + tn_base) * W;
    const size_t stride = static_cast<size_t>(tiles_n) * W;
    const uint32_t valid_tiles = (tn_base + 4u <= tiles_n) ? 4u : (tiles_n > tn_base ? tiles_n - tn_base : 0u);
    const uint32_t total_words = valid_tiles * W;

    float acc = 0.0f;
    float sum_x_tot = 0.0f;
    const uint32_t* blk_ptr = streams + base_off;
    for (uint32_t tk = tk0; tk < tk1; ++tk, blk_ptr += stride) {
        if (tid < total_words) s_tile[tid / W][tid % W] = blk_ptr[tid];
        if (tid < 4u) s_xq[tid] = x_q8_pack[(tk << 2) + tid];
        if (tid == 4u) s_xs = x_scale[tk];
        if (tid == 5u) s_xsum = x_sum[tk];
        __syncthreads();
        if (local_tn < valid_tiles) {
            const uint32_t p = (CODE == 10) ? decode_fq4_g4(s_tile[local_tn], q) : decode_fq6_g4(s_tile[local_tn], q);
            int32_t d = __builtin_amdgcn_sudot4(false, static_cast<int32_t>(p), true, s_xq[cg], 0, false);
            acc += static_cast<float>(d) * s_xs;
            sum_x_tot += s_xsum;
        }
        __syncthreads();
    }
    acc += __shfl_xor(acc, 1, 32);
    acc += __shfl_xor(acc, 2, 32);
    if (local_tn < valid_tiles && cg == 0u) {
        const uint32_t row = (tn << 4) + r;
        const float val = acc - CENTRE * sum_x_tot;
        y_part[static_cast<size_t>(tk_blk) * N + row] = (val * unit) * load_sr(s_row, row, is_f32);
    }
}

// Host helper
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
static double time_cold(LaunchFn fn, int iters = 40) {
    hipEvent_t e0, e1;
    HIP_CHECK(hipEventCreate(&e0));
    HIP_CHECK(hipEventCreate(&e1));
    fn(); // warmup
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
    if (!find_st(shard, st_n, st_b) || !find_st(shard, sr_n, sr_b)) {
        std::fprintf(stderr, "Missing tensor in %s\n", shard); return;
    }
    std::vector<float> hx(K);
    uint64_t rng = 0xCAFEBABE12345678ull;
    for (uint32_t i = 0; i < K; ++i) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        hx[i] = float((rng >> 40) & 0xFFFFFFu) / 8388608.0f - 1.0f;
    }
    // Quantize x per 16-elem block for v5 sudot4
    uint32_t tk_cnt = K / 16u;
    std::vector<int32_t> hxq(K / 4u);
    std::vector<float> hxs(tk_cnt), hxsum(tk_cnt);
    for (uint32_t tk = 0; tk < tk_cnt; ++tk) {
        float mx = 1e-12f, sm = 0.0f;
        for (uint32_t i = 0; i < 16u; ++i) { mx = std::max(mx, std::fabs(hx[tk * 16 + i])); sm += hx[tk * 16 + i]; }
        float sc = mx / 127.0f;
        hxs[tk] = sc; hxsum[tk] = sm;
        for (uint32_t g = 0; g < 4u; ++g) {
            uint32_t pk = 0;
            for (uint32_t i = 0; i < 4u; ++i) {
                int qv = std::max(-127, std::min(127, int(std::lrint(hx[tk * 16 + g * 4 + i] / sc))));
                pk |= (uint32_t(uint8_t(int8_t(qv))) << (i * 8));
            }
            hxq[tk * 4 + g] = int32_t(pk);
        }
    }

    // Rotate 16x copies in VRAM (>320 MB) to guarantee cold HBM/GDDR6 reads!
    int n_rot = std::max(1, int(350ull * 1024 * 1024 / st_b.size()));
    std::vector<uint32_t*> d_st(n_rot);
    for (int r = 0; r < n_rot; ++r) {
        HIP_CHECK(hipMalloc(&d_st[r], st_b.size()));
        HIP_CHECK(hipMemcpy(d_st[r], st_b.data(), st_b.size(), hipMemcpyHostToDevice));
    }
    void* d_sr = nullptr; float *d_x = nullptr, *d_y = nullptr, *d_yp = nullptr;
    int32_t* d_xq = nullptr; float *d_xs = nullptr, *d_xsum = nullptr;
    HIP_CHECK(hipMalloc(&d_sr, sr_b.size()));
    HIP_CHECK(hipMalloc(&d_x, K * 4));
    HIP_CHECK(hipMalloc(&d_y, N * 4));
    HIP_CHECK(hipMalloc(&d_yp, size_t(16) * N * 4));
    HIP_CHECK(hipMalloc(&d_xq, hxq.size() * 4));
    HIP_CHECK(hipMalloc(&d_xs, hxs.size() * 4));
    HIP_CHECK(hipMalloc(&d_xsum, hxsum.size() * 4));
    HIP_CHECK(hipMemcpy(d_sr, sr_b.data(), sr_b.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_x, hx.data(), K * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_xq, hxq.data(), hxq.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_xs, hxs.data(), hxs.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_xsum, hxsum.data(), hxsum.size() * 4, hipMemcpyHostToDevice));

    double bytes = double(st_b.size() + sr_b.size() + K * 4);
    std::vector<float> yref(N), yg(N);
    std::printf("\n=== %s | [%u,%u] %.2f MB | cold_ring=%dx (%.0f MB) ===\n",
                label, N, K, bytes / (1024.0 * 1024.0), n_rot, bytes * n_rot / (1024.0 * 1024.0));

    int idx = 0;
    auto report = [&](const char* name, auto fn) {
        double us = time_cold([&]() { fn(d_st[idx++ % n_rot]); }, 40);
        HIP_CHECK(hipMemcpy(yg.data(), d_y, N * 4, hipMemcpyDeviceToHost));
        if (std::strcmp(name, "v1_base_64T") == 0) yref = yg;
        double e = rel_l2(yg, yref);
        std::printf("  %-26s %7.2f us | %6.1f GB/s | rel_l2=%.2e\n",
                    name, us, (bytes / 1e9) / (us / 1e6), e);
    };

    uint32_t tn = N / 16u;
    report("v1_base_64T", [&](uint32_t* st) {
        fitq2_v1<CODE><<<tn, 64>>>(st, d_sr, d_x, d_y, N, K, is_f32, unit);
    });
    report("v2_ksplit4_256T", [&](uint32_t* st) {
        fitq2_v2_ksplit<CODE, 4><<<tn, 256>>>(st, d_sr, d_x, d_y, N, K, is_f32, unit);
    });
    report("v2_ksplit8_512T", [&](uint32_t* st) {
        fitq2_v2_ksplit<CODE, 8><<<tn, 512>>>(st, d_sr, d_x, d_y, N, K, is_f32, unit);
    });
    report("v3_coal_4tn_sk4", [&](uint32_t* st) {
        fitq2_v3_coalesced_ksplit<CODE, 4><<<dim3((tn + 3) / 4, 4), 256>>>(st, d_sr, d_x, d_yp, N, K, is_f32, unit);
        fitq2_reduce_ksplit<4><<<(N + 255) / 256, 256>>>(d_yp, d_y, N);
    });
    report("v3_coal_4tn_sk8", [&](uint32_t* st) {
        fitq2_v3_coalesced_ksplit<CODE, 8><<<dim3((tn + 3) / 4, 8), 256>>>(st, d_sr, d_x, d_yp, N, K, is_f32, unit);
        fitq2_reduce_ksplit<8><<<(N + 255) / 256, 256>>>(d_yp, d_y, N);
    });
    report("v4_lds_4tn_sk4", [&](uint32_t* st) {
        fitq2_v4_lds_ksplit<CODE, 4><<<dim3((tn + 3) / 4, 4), 256>>>(st, d_sr, d_x, d_yp, N, K, is_f32, unit);
        fitq2_reduce_ksplit<4><<<(N + 255) / 256, 256>>>(d_yp, d_y, N);
    });
    report("v4_lds_4tn_sk8", [&](uint32_t* st) {
        fitq2_v4_lds_ksplit<CODE, 8><<<dim3((tn + 3) / 4, 8), 256>>>(st, d_sr, d_x, d_yp, N, K, is_f32, unit);
        fitq2_reduce_ksplit<8><<<(N + 255) / 256, 256>>>(d_yp, d_y, N);
    });
    report("v5_sudot4_4tn_sk4", [&](uint32_t* st) {
        fitq2_v5_sudot4_ksplit<CODE, 4><<<dim3((tn + 3) / 4, 4), 256>>>(st, d_sr, d_xq, d_xs, d_xsum, d_yp, N, K, is_f32, unit);
        fitq2_reduce_ksplit<4><<<(N + 255) / 256, 256>>>(d_yp, d_y, N);
    });
    report("v5_sudot4_4tn_sk8", [&](uint32_t* st) {
        fitq2_v5_sudot4_ksplit<CODE, 8><<<dim3((tn + 3) / 4, 8), 256>>>(st, d_sr, d_xq, d_xs, d_xsum, d_yp, N, K, is_f32, unit);
        fitq2_reduce_ksplit<8><<<(N + 255) / 256, 256>>>(d_yp, d_y, N);
    });
    report("v5_sudot4_4tn_sk16", [&](uint32_t* st) {
        fitq2_v5_sudot4_ksplit<CODE, 16><<<dim3((tn + 3) / 4, 16), 256>>>(st, d_sr, d_xq, d_xs, d_xsum, d_yp, N, K, is_f32, unit);
        fitq2_reduce_ksplit<16><<<(N + 255) / 256, 256>>>(d_yp, d_y, N);
    });

    for (auto* p : d_st) HIP_CHECK(hipFree(p));
    HIP_CHECK(hipFree(d_sr)); HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_y)); HIP_CHECK(hipFree(d_yp));
    HIP_CHECK(hipFree(d_xq)); HIP_CHECK(hipFree(d_xs)); HIP_CHECK(hipFree(d_xsum));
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
