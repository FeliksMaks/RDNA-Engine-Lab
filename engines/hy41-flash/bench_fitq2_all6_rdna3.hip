// bench_fitq2_all6_rdna3.hip - Complete 6-code RDNA 3 (gfx1100/gfx1101) FITQ 2.0 Benchmark
// Covers ALL 6 packed codes used in Hy4.1-flash-FITQ2-3.05bpw:
//   - fq2p5 (code 7):  routed experts gate_up_proj [3072, 1536]  (20,992 tensors)
//   - fq3   (code 8):  routed experts down_proj    [1536, 1536]  (17,920 tensors)
//   - fq3p5 (code 9):  routed experts down_proj    [1536, 1536]  ( 3,072 tensors)
//   - fq4   (code 10): dense / shared / dfly       [3072,13824]  (   253 tensors)
//   - fq5   (code 12): self_attn projections       [3072, 8192]  (   252 tensors)
//   - fq6   (code 14): lm_head / NemoChonk         [12288,3072]
//
// Compares generic `v1` (64T) vs specialized `row_owner` (FP32-exact) vs `row_owner_sudot4` (int8)!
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

template <int CODE> struct Trait;
template <> struct Trait<7>  { static constexpr uint32_t W_c=20, W=20; static constexpr float C=22.5f; };  // fq2p5
template <> struct Trait<8>  { static constexpr uint32_t W_c=16, W=24; static constexpr float C=19.0f; };  // fq3
template <> struct Trait<9>  { static constexpr uint32_t W_c=12, W=28; static constexpr float C=21.0f; };  // fq3p5
template <> struct Trait<10> { static constexpr uint32_t W_c=16, W=32; static constexpr float C=28.5f; };  // fq4
template <> struct Trait<12> { static constexpr uint32_t W_c=16, W=40; static constexpr float C=114.5f; }; // fq5
template <> struct Trait<14> { static constexpr uint32_t W_c=16, W=48; static constexpr float C=120.0f; }; // fq6

// Exact zero-branch per-step decoder for all 6 Hy4.1 codes (`t` in [0, 64))
template <int CODE>
__device__ __forceinline__ uint32_t decode_step(const uint32_t* __restrict__ tw, uint32_t t) {
    if constexpr (CODE == 7) {
        // fq2p5: V=4, L=32, kS=10, f_bits=0, q3, sc=1, delta=0, W_c=20, W=20
        const uint32_t end = 10u * (t + 1u);
        const uint32_t w = (end - 1u) >> 5;
        const uint32_t prev = (w == 0u) ? 19u : (w - 1u);
        const uint32_t sh = ((w + 1u) << 5) - end;
        const uint32_t x = __builtin_amdgcn_alignbit(tw[prev], tw[w], sh);
        const uint32_t ph = t & 3u;
        return nib4(x * kK0[ph]) + ((x * kK1[ph]) & 0x0F0F0F0Fu);
    } else if constexpr (CODE == 8) {
        // fq3: V=4, L=32, kS=8, f_bits=1, q2, sc=1, delta=8, W_c=16, W=24
        const uint32_t w = t >> 2;
        const uint32_t prev = (w == 0u) ? 15u : (w - 1u);
        const uint32_t x = __builtin_amdgcn_alignbit(tw[prev], tw[w], 24u - ((t & 3u) << 3));
        const uint32_t c = nib4(x * kK0[t & 3u]);
        const uint32_t f = (tw[16u + (t >> 3)] >> (t & 7u)) & 0x01010101u;
        return c + (f << 3);
    } else if constexpr (CODE == 9) {
        // fq3p5: V=4, L=24, kS=6, f_bits=2, q2, sc=1, delta=4, W_c=12, W=28
        const uint32_t end = 6u * (t + 1u);
        const uint32_t w = (end - 1u) >> 5;
        const uint32_t prev = (w == 0u) ? 11u : (w - 1u);
        const uint32_t sh = ((w + 1u) << 5) - end;
        const uint32_t x = __builtin_amdgcn_alignbit(tw[prev], tw[w], sh) & 0x00FFFFFFu;
        const uint32_t c = nib4(x * kK0[t & 3u]);
        const uint32_t f = (tw[12u + (t >> 2)] >> ((t & 3u) << 1)) & 0x03030303u;
        return c + (f << 2);
    } else if constexpr (CODE == 10) {
        const uint32_t w = t >> 2;
        const uint32_t prev = (w == 0u) ? 15u : (w - 1u);
        const uint32_t x = __builtin_amdgcn_alignbit(tw[prev], tw[w], 24u - ((t & 3u) << 3));
        const uint32_t ph = t & 3u;
        const uint32_t c = nib4(x * kK0[ph]) + ((x * kK1[ph]) & 0x0F0F0F0Fu);
        const uint32_t f = (tw[16u + (t >> 2)] >> (ph << 1)) & 0x03030303u;
        return c + (f << 2);
    } else if constexpr (CODE == 12) {
        // fq5: V=4, L=32, kS=8, f_bits=3, q3, sc=4, delta=7, W_c=16, W=40
        const uint32_t w = t >> 2;
        const uint32_t prev = (w == 0u) ? 15u : (w - 1u);
        const uint32_t ph4 = t & 3u;
        const uint32_t x = __builtin_amdgcn_alignbit(tw[prev], tw[w], 24u - (ph4 << 3));
        const uint32_t c = nib4(x * kK0[ph4]) + ((x * kK1[ph4]) & 0x0F0F0F0Fu);
        const uint32_t g = t >> 3;
        const uint32_t ph = t & 7u;
        const uint32_t* wf = tw + 16u;
        const uint32_t w0 = wf[3u * g];
        const uint32_t w1 = wf[3u * g + 1u];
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
        const uint32_t c = nib4(x * kK0[ph4]) + nib4(x * kK1[ph4]);
        const uint32_t f = (tw[16u + (t >> 1)] >> ((t & 1u) << 2)) & 0x0F0F0F0Fu;
        return 3u * c + (f << 2);
    }
}

// Generic baseline v1 (64T, 1 tn/block, no K-split)
template <int CODE>
__global__ __launch_bounds__(64) void fitq2_v1(
    const uint32_t* __restrict__ streams, const void* __restrict__ s_row,
    const float* __restrict__ x_rot, float* __restrict__ y,
    uint32_t N, uint32_t K, uint32_t is_f32, float unit) {
    constexpr uint32_t W = Trait<CODE>::W;
    constexpr float CENTRE = Trait<CODE>::C;
    const uint32_t tn = blockIdx.x, q = threadIdx.x, r = q >> 2, cg = q & 3u;
    const uint32_t tiles_n = N >> 4, tiles_k = K >> 4;
    const size_t stride = static_cast<size_t>(tiles_n) * W;
    const uint32_t* tw = streams + static_cast<size_t>(tn) * W;
    float acc = 0.0f;
    for (uint32_t tk = 0u; tk < tiles_k; ++tk, tw += stride) {
        const uint32_t p = decode_step<CODE>(tw, q);
        const float4 xv = *reinterpret_cast<const float4*>(x_rot + (tk << 4) + (cg << 2));
        acc += (float(p & 0xFFu) - CENTRE) * xv.x + (float((p >> 8) & 0xFFu) - CENTRE) * xv.y
             + (float((p >> 16) & 0xFFu) - CENTRE) * xv.z + (float((p >> 24) & 0xFFu) - CENTRE) * xv.w;
    }
    acc += __shfl_xor(acc, 1, 32);
    acc += __shfl_xor(acc, 2, 32);
    if (cg == 0u) {
        const uint32_t row = (tn << 4) + r;
        y[row] = (acc * unit) * load_sr(s_row, row, is_f32);
    }
}

// Fast `row_owner` FP32-exact kernel (1 thread owns cg=0..3 of row `r`, zero shuffle, zero LDS in loop)
template <int CODE, int KGROUPS, int TILES_PER_BLK>
__global__ __launch_bounds__(16 * TILES_PER_BLK * KGROUPS) void fitq2_row_f32(
    const uint32_t* __restrict__ streams, const void* __restrict__ s_row,
    const float* __restrict__ x_rot, float* __restrict__ y,
    uint32_t N, uint32_t K, uint32_t is_f32, float unit) {
    constexpr uint32_t W = Trait<CODE>::W;
    constexpr float CENTRE = Trait<CODE>::C;
    __shared__ float smem[KGROUPS][TILES_PER_BLK * 16];
    const uint32_t tn_base = blockIdx.x * TILES_PER_BLK;
    const uint32_t tid = threadIdx.x;
    constexpr uint32_t TP = 16u * TILES_PER_BLK;
    const uint32_t kg = tid / TP, rem = tid % TP;
    const uint32_t local_tn = rem >> 4, r = rem & 15u, tn = tn_base + local_tn;
    const uint32_t tiles_n = N >> 4, tiles_k = K >> 4;
    if (tn >= tiles_n) return;

    const size_t stride = static_cast<size_t>(tiles_n) * W;
    const uint32_t* tw = streams + (static_cast<size_t>(kg) * tiles_n + tn) * W;
    const uint32_t t0 = r << 2;

    float acc_q = 0.0f, acc_x = 0.0f;
    for (uint32_t tk = kg; tk < tiles_k; tk += KGROUPS, tw += stride * KGROUPS) {
        const float* xp = x_rot + (tk << 4);
        const float4 x0 = *reinterpret_cast<const float4*>(xp);
        const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
        const float4 x2 = *reinterpret_cast<const float4*>(xp + 8);
        const float4 x3 = *reinterpret_cast<const float4*>(xp + 12);
        acc_x += (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w)
               + (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
        const uint32_t p0 = decode_step<CODE>(tw, t0);
        const uint32_t p1 = decode_step<CODE>(tw, t0 + 1u);
        const uint32_t p2 = decode_step<CODE>(tw, t0 + 2u);
        const uint32_t p3 = decode_step<CODE>(tw, t0 + 3u);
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
        y[row] = (sum * unit) * load_sr(s_row, row, is_f32);
    }
}

// Fast `row_owner_sudot4` kernel (int8 `sudot4` + exact `x_qsum` centering)
template <int CODE, int KGROUPS, int TILES_PER_BLK>
__global__ __launch_bounds__(16 * TILES_PER_BLK * KGROUPS) void fitq2_row_sudot4(
    const uint32_t* __restrict__ streams, const void* __restrict__ s_row,
    const int32_t* __restrict__ x_q8, const float* __restrict__ x_scale, const int32_t* __restrict__ x_qsum,
    float* __restrict__ y, uint32_t N, uint32_t K, uint32_t is_f32, float unit) {
    constexpr uint32_t W = Trait<CODE>::W;
    constexpr float CENTRE = Trait<CODE>::C;
    __shared__ float smem[KGROUPS][TILES_PER_BLK * 16];
    const uint32_t tn_base = blockIdx.x * TILES_PER_BLK;
    const uint32_t tid = threadIdx.x;
    constexpr uint32_t TP = 16u * TILES_PER_BLK;
    const uint32_t kg = tid / TP, rem = tid % TP;
    const uint32_t local_tn = rem >> 4, r = rem & 15u, tn = tn_base + local_tn;
    const uint32_t tiles_n = N >> 4, tiles_k = K >> 4;
    if (tn >= tiles_n) return;

    const size_t stride = static_cast<size_t>(tiles_n) * W;
    const uint32_t* tw = streams + (static_cast<size_t>(kg) * tiles_n + tn) * W;
    const uint32_t t0 = r << 2;

    float acc = 0.0f;
    for (uint32_t tk = kg; tk < tiles_k; tk += KGROUPS, tw += stride * KGROUPS) {
        const int4 xq = *reinterpret_cast<const int4*>(x_q8 + (tk << 2));
        const uint32_t p0 = decode_step<CODE>(tw, t0);
        const uint32_t p1 = decode_step<CODE>(tw, t0 + 1u);
        const uint32_t p2 = decode_step<CODE>(tw, t0 + 2u);
        const uint32_t p3 = decode_step<CODE>(tw, t0 + 3u);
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
        y[row] = (sum * unit) * load_sr(s_row, row, is_f32);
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

template <typename Fn>
static double time_cold(Fn fn, int iters = 60) {
    hipEvent_t e0, e1;
    HIP_CHECK(hipEventCreate(&e0)); HIP_CHECK(hipEventCreate(&e1));
    fn(); HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipEventRecord(e0));
    for (int i = 0; i < iters; ++i) fn();
    HIP_CHECK(hipEventRecord(e1)); HIP_CHECK(hipEventSynchronize(e1));
    float ms = 0.0f; HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
    HIP_CHECK(hipEventDestroy(e0)); HIP_CHECK(hipEventDestroy(e1));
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
static void run_code(const char* label, const char* shard, const char* base,
                     uint32_t N, uint32_t K, uint32_t is_f32, float unit) {
    std::string st_n = std::string(base) + ".streams";
    std::string sr_n = std::string(base) + ".s_row";
    std::vector<uint8_t> st_b, sr_b;
    if (!find_st(shard, st_n, st_b) || !find_st(shard, sr_n, sr_b)) {
        std::fprintf(stderr, "Missing %s in %s\n", st_n.c_str(), shard); return;
    }
    std::vector<float> hx(K);
    uint64_t rng = 0xDEADBEEF12345678ull + CODE;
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
        float sc = mx / 127.0f; hxs[tk] = sc; int32_t sm = 0;
        for (uint32_t g = 0; g < 4u; ++g) {
            uint32_t pk = 0;
            for (uint32_t i = 0; i < 4u; ++i) {
                int qv = std::max(-127, std::min(127, int(std::lrint(hx[tk * 16 + g * 4 + i] / sc))));
                sm += qv; pk |= (uint32_t(uint8_t(int8_t(qv))) << (i * 8));
            }
            hxq[tk * 4 + g] = int32_t(pk);
        }
        hxqsum[tk] = sm;
    }

    int n_rot = std::max(1, std::min(128, int(300ull * 1024 * 1024 / st_b.size())));
    std::vector<uint32_t*> d_st(n_rot);
    for (int r = 0; r < n_rot; ++r) {
        HIP_CHECK(hipMalloc(&d_st[r], st_b.size()));
        HIP_CHECK(hipMemcpy(d_st[r], st_b.data(), st_b.size(), hipMemcpyHostToDevice));
    }
    void* d_sr = nullptr; float *d_x = nullptr, *d_y = nullptr, *d_xs = nullptr;
    int32_t *d_xq = nullptr, *d_xqsum = nullptr;
    HIP_CHECK(hipMalloc(&d_sr, sr_b.size()));
    HIP_CHECK(hipMalloc(&d_x, K * 4)); HIP_CHECK(hipMalloc(&d_y, N * 4));
    HIP_CHECK(hipMalloc(&d_xq, hxq.size() * 4)); HIP_CHECK(hipMalloc(&d_xs, hxs.size() * 4));
    HIP_CHECK(hipMalloc(&d_xqsum, hxqsum.size() * 4));
    HIP_CHECK(hipMemcpy(d_sr, sr_b.data(), sr_b.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_x, hx.data(), K * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_xq, hxq.data(), hxq.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_xs, hxs.data(), hxs.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_xqsum, hxqsum.data(), hxqsum.size() * 4, hipMemcpyHostToDevice));

    double bytes = double(st_b.size() + sr_b.size() + K * 4);
    std::vector<float> yref(N), yg(N);
    std::printf("\n=== %s [%u,%u] %.2f MB (cold=%dx) ===\n", label, N, K, bytes / (1024.0 * 1024.0), n_rot);
    int idx = 0;
    uint32_t tn = N / 16u;
    auto rep = [&](const char* name, auto fn) {
        double us = time_cold([&]() { fn(d_st[idx++ % n_rot]); }, 60);
        HIP_CHECK(hipMemcpy(yg.data(), d_y, N * 4, hipMemcpyDeviceToHost));
        if (std::strcmp(name, "v1_base_64T") == 0) yref = yg;
        std::printf("  %-22s %6.2f us | %6.1f GB/s | rel_l2=%.2e\n",
                    name, us, (bytes / 1e9) / (us / 1e6), rel_l2(yg, yref));
    };
    rep("v1_base_64T",     [&](uint32_t* s) { fitq2_v1<CODE><<<tn, 64>>>(s, d_sr, d_x, d_y, N, K, is_f32, unit); });
    rep("row_f32_2t_ks4",  [&](uint32_t* s) { fitq2_row_f32<CODE, 4, 2><<<(tn + 1) / 2, 128>>>(s, d_sr, d_x, d_y, N, K, is_f32, unit); });
    rep("row_f32_1t_ks8",  [&](uint32_t* s) { fitq2_row_f32<CODE, 8, 1><<<tn, 128>>>(s, d_sr, d_x, d_y, N, K, is_f32, unit); });
    rep("row_f32_1t_ks16", [&](uint32_t* s) { fitq2_row_f32<CODE, 16, 1><<<tn, 256>>>(s, d_sr, d_x, d_y, N, K, is_f32, unit); });
    rep("row_f32_4t_ks4",  [&](uint32_t* s) { fitq2_row_f32<CODE, 4, 4><<<(tn + 3) / 4, 256>>>(s, d_sr, d_x, d_y, N, K, is_f32, unit); });
    rep("dot4_1t_ks8",     [&](uint32_t* s) { fitq2_row_sudot4<CODE, 8, 1><<<tn, 128>>>(s, d_sr, d_xq, d_xs, d_xqsum, d_y, N, K, is_f32, unit); });
    rep("dot4_1t_ks16",    [&](uint32_t* s) { fitq2_row_sudot4<CODE, 16, 1><<<tn, 256>>>(s, d_sr, d_xq, d_xs, d_xqsum, d_y, N, K, is_f32, unit); });
    rep("dot4_4t_ks4",     [&](uint32_t* s) { fitq2_row_sudot4<CODE, 4, 4><<<(tn + 3) / 4, 256>>>(s, d_sr, d_xq, d_xs, d_xqsum, d_y, N, K, is_f32, unit); });

    for (auto* p : d_st) HIP_CHECK(hipFree(p));
    HIP_CHECK(hipFree(d_sr)); HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_y));
    HIP_CHECK(hipFree(d_xq)); HIP_CHECK(hipFree(d_xs)); HIP_CHECK(hipFree(d_xqsum));
}

int main(int argc, char** argv) {
    const char* hy = (argc > 1) ? argv[1] : "hy41-flash-fitq2-3.05bpw";
    const char* nc = (argc > 2) ? argv[2] : "nemochonk-nano-fitq2-3.15bpw";
    std::string s2 = std::string(hy) + "/fitq2-00002.safetensors";
    std::string s5 = std::string(hy) + "/fitq2-00005.safetensors";
    std::string s6 = std::string(hy) + "/fitq2-00006.safetensors";
    std::string nc1 = std::string(nc) + "/model-00001-of-00012.safetensors";

    HIP_CHECK(hipSetDevice(0));
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("[DEVICE] %s (%s)\n", prop.name, prop.gcnArchName);

    run_code<7> ("Hy4.1 fq2p5 exp gate_up", s5.c_str(), "model.layers.1.mlp.experts.0.gate_up_proj.weight", 3072, 1536, 0, 0.13025465607643127f);
    run_code<8> ("Hy4.1 fq3   exp down",    s6.c_str(), "model.layers.2.mlp.experts.0.down_proj.weight",    1536, 1536, 0, 0.14904826879501343f);
    run_code<9> ("Hy4.1 fq3p5 exp down",    s5.c_str(), "model.layers.1.mlp.experts.0.down_proj.weight",    1536, 1536, 0, 0.14546477794647217f);
    run_code<10>("Hy4.1 fq4   L0 down",     s2.c_str(), "model.layers.0.mlp.down_proj.weight",              3072, 13824, 0, 0.12019883841276169f);
    run_code<12>("Hy4.1 fq5   L0 o_proj",   s2.c_str(), "model.layers.0.self_attn.o_proj.weight",           3072, 8192, 0, 0.033017490059137344f);
    run_code<14>("Nemo  fq6   L0 ffn.w1",   nc1.c_str(),"model.language_model.layers.0.ffn.w1.pre_mask",    12288, 3072, 1, 0.0354977548122406f);
    return 0;
}
