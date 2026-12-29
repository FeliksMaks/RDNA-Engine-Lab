// bench_fitq2_moe_grouped.hip - Batched k=8 MoE Launch for Hy4.1-flash FITQ 2.0 (gfx1100/gfx1101)
// Compares 8 sequential per-expert launches vs 1 fused `grid.z = k` grouped launch on REAL
// Hy4.1 `fq2p5` (`gate_up`, [3072,1536]), `fq3` (`down`, [1536,1536]), and `fq3p5` (`down`, [1536,1536]).
// Uses 128 MB+ cold ring of distinct experts so every timing reflects true GDDR6 reads!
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

__device__ __forceinline__ uint32_t nib4(uint32_t u) {
    return (u & 0x0F0F0F0Fu) + ((u >> 4) & 0x0F0F0F0Fu);
}

template <int CODE> struct Tr;
template <> struct Tr<7> { static constexpr uint32_t W=20; static constexpr float C=22.5f; };
template <> struct Tr<8> { static constexpr uint32_t W=24; static constexpr float C=19.0f; };
template <> struct Tr<9> { static constexpr uint32_t W=28; static constexpr float C=21.0f; };

template <int CODE>
__device__ __forceinline__ uint32_t dec(const uint32_t* __restrict__ tw, uint32_t t) {
    if constexpr (CODE == 7) {
        const uint32_t end = 10u * (t + 1u);
        const uint32_t w = (end - 1u) >> 5;
        const uint32_t prev = (w == 0u) ? 19u : (w - 1u);
        const uint32_t x = __builtin_amdgcn_alignbit(tw[prev], tw[w], ((w + 1u) << 5) - end);
        const uint32_t ph = t & 3u;
        return nib4(x * kK0[ph]) + ((x * kK1[ph]) & 0x0F0F0F0Fu);
    } else if constexpr (CODE == 8) {
        const uint32_t w = t >> 2;
        const uint32_t prev = (w == 0u) ? 15u : (w - 1u);
        const uint32_t x = __builtin_amdgcn_alignbit(tw[prev], tw[w], 24u - ((t & 3u) << 3));
        return nib4(x * kK0[t & 3u]) + (((tw[16u + (t >> 3)] >> (t & 7u)) & 0x01010101u) << 3);
    } else {
        const uint32_t end = 6u * (t + 1u);
        const uint32_t w = (end - 1u) >> 5;
        const uint32_t prev = (w == 0u) ? 11u : (w - 1u);
        const uint32_t x = __builtin_amdgcn_alignbit(tw[prev], tw[w], ((w + 1u) << 5) - end) & 0x00FFFFFFu;
        return nib4(x * kK0[t & 3u]) + (((tw[12u + (t >> 2)] >> ((t & 3u) << 1)) & 0x03030303u) << 2);
    }
}

// Single-expert row_owner FP32 kernel (launch k times)
template <int CODE, int KG>
__global__ __launch_bounds__(16 * KG) void moe_single_f32(
    const uint32_t* __restrict__ st, const uint16_t* __restrict__ sr,
    const float* __restrict__ x, float* __restrict__ y, uint32_t N, uint32_t K, float unit) {
    constexpr uint32_t W = Tr<CODE>::W;
    constexpr float C = Tr<CODE>::C;
    __shared__ float sm[KG][16];
    const uint32_t tn = blockIdx.x, kg = threadIdx.x >> 4, r = threadIdx.x & 15u;
    const uint32_t tiles_n = N >> 4, tiles_k = K >> 4;
    const size_t stride = static_cast<size_t>(tiles_n) * W;
    const uint32_t* tw = st + (static_cast<size_t>(kg) * tiles_n + tn) * W;
    const uint32_t t0 = r << 2;
    float aq = 0.0f, ax = 0.0f;
    for (uint32_t tk = kg; tk < tiles_k; tk += KG, tw += stride * KG) {
        const float* xp = x + (tk << 4);
        const float4 x0 = *reinterpret_cast<const float4*>(xp);
        const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
        const float4 x2 = *reinterpret_cast<const float4*>(xp + 8);
        const float4 x3 = *reinterpret_cast<const float4*>(xp + 12);
        ax += (x0.x+x0.y+x0.z+x0.w)+(x1.x+x1.y+x1.z+x1.w)+(x2.x+x2.y+x2.z+x2.w)+(x3.x+x3.y+x3.z+x3.w);
        const uint32_t p0 = dec<CODE>(tw, t0), p1 = dec<CODE>(tw, t0+1), p2 = dec<CODE>(tw, t0+2), p3 = dec<CODE>(tw, t0+3);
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
        y[row] = (s * unit) * f16_to_f32_d(sr[row]);
    }
}

// Grouped k-experts in ONE launch! `grid = (N/16, 1, K_EXP)`
template <int CODE, int KG>
__global__ __launch_bounds__(16 * KG) void moe_grouped_f32(
    const uint32_t* const* __restrict__ st_ptrs, const uint16_t* const* __restrict__ sr_ptrs,
    const int* __restrict__ exp_ids, const float* __restrict__ x, float* __restrict__ y_out,
    uint32_t N, uint32_t K, float unit) {
    constexpr uint32_t W = Tr<CODE>::W;
    constexpr float C = Tr<CODE>::C;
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
    float aq = 0.0f, ax = 0.0f;
    for (uint32_t tk = kg; tk < tiles_k; tk += KG, tw += stride * KG) {
        const float* xp = x + (tk << 4);
        const float4 x0 = *reinterpret_cast<const float4*>(xp);
        const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
        const float4 x2 = *reinterpret_cast<const float4*>(xp + 8);
        const float4 x3 = *reinterpret_cast<const float4*>(xp + 12);
        ax += (x0.x+x0.y+x0.z+x0.w)+(x1.x+x1.y+x1.z+x1.w)+(x2.x+x2.y+x2.z+x2.w)+(x3.x+x3.y+x3.z+x3.w);
        const uint32_t p0 = dec<CODE>(tw, t0), p1 = dec<CODE>(tw, t0+1), p2 = dec<CODE>(tw, t0+2), p3 = dec<CODE>(tw, t0+3);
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
        y[row] = (s * unit) * f16_to_f32_d(sr[row]);
    }
}

// Grouped k-experts `sudot4` in ONE launch!
template <int CODE, int KG>
__global__ __launch_bounds__(16 * KG) void moe_grouped_sudot4(
    const uint32_t* const* __restrict__ st_ptrs, const uint16_t* const* __restrict__ sr_ptrs,
    const int* __restrict__ exp_ids, const int32_t* __restrict__ xq8, const float* __restrict__ xs,
    const int32_t* __restrict__ xqsum, float* __restrict__ y_out, uint32_t N, uint32_t K, float unit) {
    constexpr uint32_t W = Tr<CODE>::W;
    constexpr float C = Tr<CODE>::C;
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
        d = __builtin_amdgcn_sudot4(false, static_cast<int32_t>(dec<CODE>(tw, t0)),   true, xq.x, d, false);
        d = __builtin_amdgcn_sudot4(false, static_cast<int32_t>(dec<CODE>(tw, t0+1)), true, xq.y, d, false);
        d = __builtin_amdgcn_sudot4(false, static_cast<int32_t>(dec<CODE>(tw, t0+2)), true, xq.z, d, false);
        d = __builtin_amdgcn_sudot4(false, static_cast<int32_t>(dec<CODE>(tw, t0+3)), true, xq.w, d, false);
        acc += (static_cast<float>(d) - C * static_cast<float>(xqsum[tk])) * xs[tk];
    }
    sm[kg][r] = acc;
    __syncthreads();
    if (kg == 0u) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < KG; ++i) s += sm[i][r];
        const uint32_t row = (tn << 4) + r;
        y[row] = (s * unit) * f16_to_f32_d(sr[row]);
    }
}

static bool find_st(const std::string& path, const std::string& name, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary); if (!f) return false;
    uint64_t hl = 0; f.read(reinterpret_cast<char*>(&hl), 8);
    std::string h(hl, '\0'); f.read(h.data(), hl);
    size_t pos = h.find("\"" + name + "\":"); if (pos == std::string::npos) return false;
    std::string rec = h.substr(pos, h.find('}', pos) - pos + 1);
    size_t op = rec.find("\"data_offsets\":[");
    uint64_t o0 = std::strtoull(rec.c_str() + op + 16, nullptr, 10);
    uint64_t o1 = std::strtoull(rec.c_str() + rec.find(',', op + 16) + 1, nullptr, 10);
    out.resize(o1 - o0);
    f.seekg(8 + hl + o0, std::ios::beg);
    f.read(reinterpret_cast<char*>(out.data()), o1 - o0);
    return (bool) f;
}

template <int CODE>
static void bench_grouped(const char* label, const char* shard, const char* base,
                          uint32_t N, uint32_t K, float unit) {
    constexpr int KEXP = 8;
    constexpr int POOL = 128;
    std::vector<uint8_t> st_b, sr_b;
    if (!find_st(shard, std::string(base) + ".streams", st_b) ||
        !find_st(shard, std::string(base) + ".s_row", sr_b)) return;

    std::vector<uint32_t*> h_stp(POOL);
    std::vector<uint16_t*> h_srp(POOL);
    for (int i = 0; i < POOL; ++i) {
        HIP_CHECK(hipMalloc(&h_stp[i], st_b.size()));
        HIP_CHECK(hipMalloc(&h_srp[i], sr_b.size()));
        HIP_CHECK(hipMemcpy(h_stp[i], st_b.data(), st_b.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(h_srp[i], sr_b.data(), sr_b.size(), hipMemcpyHostToDevice));
    }
    uint32_t** d_stp = nullptr; uint16_t** d_srp = nullptr;
    int* d_ids = nullptr;
    HIP_CHECK(hipMalloc(&d_stp, POOL * sizeof(void*)));
    HIP_CHECK(hipMalloc(&d_srp, POOL * sizeof(void*)));
    HIP_CHECK(hipMalloc(&d_ids, POOL * sizeof(int)));
    HIP_CHECK(hipMemcpy(d_stp, h_stp.data(), POOL * sizeof(void*), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_srp, h_srp.data(), POOL * sizeof(void*), hipMemcpyHostToDevice));
    std::vector<int> ids(POOL); for (int i = 0; i < POOL; ++i) ids[i] = i;
    HIP_CHECK(hipMemcpy(d_ids, ids.data(), POOL * sizeof(int), hipMemcpyHostToDevice));

    std::vector<float> hx(K);
    uint64_t rng = 0x1122334455667788ull + CODE;
    for (uint32_t i = 0; i < K; ++i) { rng = rng * 6364136223846793005ull + 1442695040888963407ull; hx[i] = float((rng >> 40) & 0xFFFFFFu)/8388608.0f - 1.0f; }
    uint32_t tk_c = K / 16u;
    std::vector<int32_t> hxq(K / 4u), hxqs(tk_c, 0); std::vector<float> hxs(tk_c);
    for (uint32_t tk = 0; tk < tk_c; ++tk) {
        float mx = 1e-12f; for (uint32_t i = 0; i < 16; ++i) mx = std::max(mx, std::fabs(hx[tk*16+i]));
        hxs[tk] = mx / 127.0f; int32_t sm = 0;
        for (uint32_t g = 0; g < 4; ++g) { uint32_t pk = 0; for (uint32_t i = 0; i < 4; ++i) { int qv = std::max(-127, std::min(127, int(std::lrint(hx[tk*16+g*4+i]/hxs[tk])))); sm += qv; pk |= (uint32_t(uint8_t(int8_t(qv)))<<(i*8)); } hxq[tk*4+g] = int32_t(pk); }
        hxqs[tk] = sm;
    }
    float *dx=nullptr, *dy=nullptr, *dxs=nullptr; int32_t *dxq=nullptr, *dxqs=nullptr;
    HIP_CHECK(hipMalloc(&dx, K*4)); HIP_CHECK(hipMalloc(&dy, size_t(KEXP)*N*4));
    HIP_CHECK(hipMalloc(&dxq, hxq.size()*4)); HIP_CHECK(hipMalloc(&dxs, hxs.size()*4)); HIP_CHECK(hipMalloc(&dxqs, hxqs.size()*4));
    HIP_CHECK(hipMemcpy(dx, hx.data(), K*4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dxq, hxq.data(), hxq.size()*4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dxs, hxs.data(), hxs.size()*4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dxqs, hxqs.data(), hxqs.size()*4, hipMemcpyHostToDevice));

    double bytes8 = double(KEXP) * double(st_b.size() + sr_b.size()) + K * 4;
    std::printf("\n=== %s k=8 [%u,%u] %.2f MB total (pool=%d, %.0f MB cold) ===\n",
                label, N, K, bytes8 / (1024.0 * 1024.0), POOL, double(POOL) * st_b.size() / (1024.0 * 1024.0));

    auto run_t = [&](const char* name, auto fn) {
        hipEvent_t e0, e1; HIP_CHECK(hipEventCreate(&e0)); HIP_CHECK(hipEventCreate(&e1));
        fn(0); HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipEventRecord(e0));
        for (int it = 0; it < 40; ++it) fn((it * KEXP) % POOL);
        HIP_CHECK(hipEventRecord(e1)); HIP_CHECK(hipEventSynchronize(e1));
        float ms = 0.0f; HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
        HIP_CHECK(hipEventDestroy(e0)); HIP_CHECK(hipEventDestroy(e1));
        double us = (ms * 1000.0) / 40.0;
        std::printf("  %-26s %6.2f us | %6.1f GB/s\n", name, us, (bytes8 / 1e9) / (us / 1e6));
    };

    uint32_t tn = N / 16u;
    run_t("8x_single_f32_ks8",  [&](int off) { for (int k = 0; k < KEXP; ++k) moe_single_f32<CODE, 8><<<tn, 128>>>(h_stp[(off+k)%POOL], h_srp[(off+k)%POOL], dx, dy + k*N, N, K, unit); });
    run_t("1x_grouped_f32_ks8", [&](int off) { moe_grouped_f32<CODE, 8><<<dim3(tn, 1, KEXP), 128>>>(d_stp, d_srp, d_ids + off, dx, dy, N, K, unit); });
    run_t("1x_grouped_f32_ks16",[&](int off) { moe_grouped_f32<CODE, 16><<<dim3(tn, 1, KEXP), 256>>>(d_stp, d_srp, d_ids + off, dx, dy, N, K, unit); });
    run_t("1x_grouped_dot4_ks8",[&](int off) { moe_grouped_sudot4<CODE, 8><<<dim3(tn, 1, KEXP), 128>>>(d_stp, d_srp, d_ids + off, dxq, dxs, dxqs, dy, N, K, unit); });
    run_t("1x_grouped_dot4_ks16",[&](int off){ moe_grouped_sudot4<CODE, 16><<<dim3(tn, 1, KEXP), 256>>>(d_stp, d_srp, d_ids + off, dxq, dxs, dxqs, dy, N, K, unit); });
    run_t("1x_grouped_dot4_ks4",[&](int off) { moe_grouped_sudot4<CODE, 4><<<dim3(tn, 1, KEXP), 64>>>(d_stp, d_srp, d_ids + off, dxq, dxs, dxqs, dy, N, K, unit); });

    for (int i = 0; i < POOL; ++i) { HIP_CHECK(hipFree(h_stp[i])); HIP_CHECK(hipFree(h_srp[i])); }
    HIP_CHECK(hipFree(d_stp)); HIP_CHECK(hipFree(d_srp)); HIP_CHECK(hipFree(d_ids));
    HIP_CHECK(hipFree(dx)); HIP_CHECK(hipFree(dy)); HIP_CHECK(hipFree(dxq)); HIP_CHECK(hipFree(dxs)); HIP_CHECK(hipFree(dxqs));
}

int main(int argc, char** argv) {
    const char* hy = (argc > 1) ? argv[1] : "hy41-flash-fitq2-3.05bpw";
    std::string s5 = std::string(hy) + "/fitq2-00005.safetensors";
    std::string s6 = std::string(hy) + "/fitq2-00006.safetensors";
    HIP_CHECK(hipSetDevice(0));
    hipDeviceProp_t prop{}; HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("[DEVICE] %s (%s)\n", prop.name, prop.gcnArchName);
    bench_grouped<7>("Hy4.1 fq2p5 gate_up", s5.c_str(), "model.layers.1.mlp.experts.0.gate_up_proj.weight", 3072, 1536, 0.13025465607643127f);
    bench_grouped<8>("Hy4.1 fq3   down",    s6.c_str(), "model.layers.2.mlp.experts.0.down_proj.weight",    1536, 1536, 0.14904826879501343f);
    bench_grouped<9>("Hy4.1 fq3p5 down",    s5.c_str(), "model.layers.1.mlp.experts.0.down_proj.weight",    1536, 1536, 0.14546477794647217f);
    return 0;
}
