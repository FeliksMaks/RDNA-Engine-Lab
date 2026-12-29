// bench_shared_gate.hip - Cold-cache standalone RDNA3 benchmark for DS4 routing + shared expert:
//   1. ffn.gate (BF16, 384x5120 = 3.93 MB/layer, 157 MB/tok)
//   2. shared.w1/w3 (Q5_K, 2304x5120 = 8.11 MB each, 649 MB/tok)
//   3. shared.w2 (Q5_K, 5120x2304 = 8.11 MB, nsb=72! 324 MB/tok)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cmath>

#define CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { fprintf(stderr, "HIP err %s at %d\n", hipGetErrorString(e), __LINE__); exit(1); } } while (0)

__device__ __forceinline__ float h2f(const uint8_t* p) {
    uint16_t u; __builtin_memcpy(&u, p, 2); return __half2float(*reinterpret_cast<const __half*>(&u));
}
__device__ __forceinline__ uint32_t ld4(const uint8_t* p) { uint32_t u; __builtin_memcpy(&u, p, 4); return u; }
__device__ __forceinline__ void q4k_scale(const uint8_t* s, int ib, int& sc, int& m) {
    if (ib < 4) { sc = s[ib] & 63; m = s[ib + 4] & 63; }
    else { sc = (s[ib + 4] & 0x0f) | ((s[ib - 4] >> 6) << 4); m = (s[ib + 4] >> 4) | ((s[ib] >> 6) << 4); }
}
__device__ __forceinline__ int dp4a_iu8(uint32_t u, int x) {
    return __builtin_amdgcn_sudot4(false, (int)u, true, x, 0, false);
}
template <int LPR>
__device__ __forceinline__ float sw_sum(float v) {
#pragma unroll
    for (int off = LPR / 2; off > 0; off >>= 1) v += __shfl_down(v, off, LPR);
    return v;
}

template <int WARPS, int LPR>
__global__ void __launch_bounds__(WARPS * 32) q5k_mv(
    const uint8_t* __restrict__ W, int ld, int K, int N,
    const int8_t* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ Y)
{
    const int tid = threadIdx.x;
    const int row = blockIdx.x * (WARPS * (32 / LPR)) + (tid / LPR);
    if (row >= N) return;
    const int l = tid & (LPR - 1);
    const int nsb = K / 32;
    const uint8_t* wr = W + (size_t)row * ld;
    float acc = 0.0f;
    for (int kb = l; kb < nsb; kb += LPR) {
        const uint8_t* b = wr + (size_t)(kb >> 3) * 176;
        const int ib = kb & 7;
        int sc, m; q4k_scale(b + 4, ib, sc, m);
        const uint8_t* qs = b + 48 + 32 * (ib >> 1);
        const int sh = 4 * (ib & 1);
        const int4* xp = (const int4*)(xq + (size_t)kb * 32);
        const int4 xa = xp[0], xb = xp[1];
        const int xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        int sd = 0, xs = 0;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            uint32_t q = ((ld4(qs + 4*t) >> sh) & 0x0f0f0f0fu) | (((ld4(b + 16 + 4*t) >> ib) & 0x01010101u) << 4);
            sd = __builtin_amdgcn_sudot4(false, (int)q, true, xv[t], sd, false);
            xs = __builtin_amdgcn_sudot4(false, 0x01010101, true, xv[t], xs, false);
        }
        acc = fmaf(xd[kb], (h2f(b)*(float)sc)*(float)sd - (h2f(b+2)*(float)m)*(float)xs, acc);
    }
    float s = sw_sum<LPR>(acc);
    if (l == 0) Y[row] = s;
}

template <int WPB>
__global__ void __launch_bounds__(WPB * 32) bf16_gate_mv(
    const uint16_t* __restrict__ W, const float* __restrict__ x, int N, int K, float* __restrict__ Y)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * WPB + warp;
    if (row >= N) return;
    const uint4* wr = (const uint4*)(W + (size_t)row * K);
    const float4* xr = (const float4*)x;
    const int n8 = K / 8;
    float acc = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        uint4 v = wr[i];
        float4 a = xr[2*i], b = xr[2*i+1];
        auto u2f = [](uint32_t u) -> float2 {
            float f0 = __uint_as_float(u << 16);
            float f1 = __uint_as_float(u & 0xffff0000u);
            return make_float2(f0, f1);
        };
        float2 p0 = u2f(v.x), p1 = u2f(v.y), p2 = u2f(v.z), p3 = u2f(v.w);
        acc = fmaf(p0.x, a.x, acc); acc = fmaf(p0.y, a.y, acc);
        acc = fmaf(p1.x, a.z, acc); acc = fmaf(p1.y, a.w, acc);
        acc = fmaf(p2.x, b.x, acc); acc = fmaf(p2.y, b.y, acc);
        acc = fmaf(p3.x, b.z, acc); acc = fmaf(p3.y, b.w, acc);
    }
    float s = sw_sum<32>(acc);
    if (lane == 0) Y[row] = s;
}

void bench_q5k(int dev, const char* name, int K, int N) {
    CHECK(hipSetDevice(dev));
    const int ld = (K / 256) * 176;
    const size_t wb = (size_t)N * ld;
    const int nc = std::max(1, (int)((256ull*1024*1024 + wb - 1) / wb));
    std::vector<uint8_t*> ws(nc);
    for (int i = 0; i < nc; ++i) { CHECK(hipMalloc(&ws[i], wb)); CHECK(hipMemset(ws[i], 0x11, wb)); }
    int8_t* xq; float *xd, *y;
    CHECK(hipMalloc(&xq, K)); CHECK(hipMalloc(&xd, (K/32)*4)); CHECK(hipMalloc(&y, N*4));
    auto run = [&](const char* nm, auto fn) {
        for (int i = 0; i < 6; ++i) fn(ws[i%nc]);
        CHECK(hipDeviceSynchronize());
        hipEvent_t e0, e1; CHECK(hipEventCreate(&e0)); CHECK(hipEventCreate(&e1));
        CHECK(hipEventRecord(e0));
        for (int i = 0; i < 80; ++i) fn(ws[i%nc]);
        CHECK(hipEventRecord(e1)); CHECK(hipEventSynchronize(e1));
        float ms=0; CHECK(hipEventElapsedTime(&ms, e0, e1)); ms/=80.0f;
        printf("  dev%d %-10s %-14s %6.2f us  %6.1f GB/s\n", dev, name, nm, ms*1000.0f, (wb/1e9)/(ms/1e3));
        CHECK(hipEventDestroy(e0)); CHECK(hipEventDestroy(e1));
    };
    run("W8_L32", [&](uint8_t* w){ hipLaunchKernelGGL((q5k_mv<8,32>), dim3((N+7)/8), 256, 0, 0, w, ld, K, N, xq, xd, y); });
    run("W4_L32", [&](uint8_t* w){ hipLaunchKernelGGL((q5k_mv<4,32>), dim3((N+3)/4), 128, 0, 0, w, ld, K, N, xq, xd, y); });
    run("W8_L16", [&](uint8_t* w){ hipLaunchKernelGGL((q5k_mv<8,16>), dim3((N+15)/16), 256, 0, 0, w, ld, K, N, xq, xd, y); });
    run("W8_L8",  [&](uint8_t* w){ hipLaunchKernelGGL((q5k_mv<8,8>),  dim3((N+31)/32), 256, 0, 0, w, ld, K, N, xq, xd, y); });
    for (auto p : ws) (void)hipFree(p);
    (void)hipFree(xq); (void)hipFree(xd); (void)hipFree(y);
}

void bench_gate(int dev) {
    CHECK(hipSetDevice(dev));
    const int N = 384, K = 5120;
    const size_t wb = (size_t)N * K * 2;
    const int nc = std::max(1, (int)((256ull*1024*1024 + wb - 1) / wb));
    std::vector<uint16_t*> ws(nc);
    for (int i = 0; i < nc; ++i) { CHECK(hipMalloc(&ws[i], wb)); CHECK(hipMemset(ws[i], 0x3c, wb)); }
    float *x, *y; CHECK(hipMalloc(&x, K*4)); CHECK(hipMalloc(&y, N*4));
    auto run = [&](const char* nm, auto fn) {
        for (int i = 0; i < 6; ++i) fn(ws[i%nc]);
        CHECK(hipDeviceSynchronize());
        hipEvent_t e0, e1; CHECK(hipEventCreate(&e0)); CHECK(hipEventCreate(&e1));
        CHECK(hipEventRecord(e0));
        for (int i = 0; i < 120; ++i) fn(ws[i%nc]);
        CHECK(hipEventRecord(e1)); CHECK(hipEventSynchronize(e1));
        float ms=0; CHECK(hipEventElapsedTime(&ms, e0, e1)); ms/=120.0f;
        printf("  dev%d %-10s %-14s %6.2f us  %6.1f GB/s\n", dev, "gate_bf16", nm, ms*1000.0f, (wb/1e9)/(ms/1e3));
        CHECK(hipEventDestroy(e0)); CHECK(hipEventDestroy(e1));
    };
    run("WPB8", [&](uint16_t* w){ hipLaunchKernelGGL((bf16_gate_mv<8>), dim3((N+7)/8), 256, 0, 0, w, x, N, K, y); });
    run("WPB4", [&](uint16_t* w){ hipLaunchKernelGGL((bf16_gate_mv<4>), dim3((N+3)/4), 128, 0, 0, w, x, N, K, y); });
    run("WPB2", [&](uint16_t* w){ hipLaunchKernelGGL((bf16_gate_mv<2>), dim3((N+1)/2), 64, 0, 0, w, x, N, K, y); });
    run("WPB1", [&](uint16_t* w){ hipLaunchKernelGGL((bf16_gate_mv<1>), dim3(N), 32, 0, 0, w, x, N, K, y); });
    for (auto p : ws) (void)hipFree(p);
    (void)hipFree(x); (void)hipFree(y);
}

int main() {
    for (int d = 0; d < 2; ++d) {
        printf("\n=== GPU%d ===\n", d);
        bench_gate(d);
        bench_q5k(d, "sh_w1", 5120, 2304);
        bench_q5k(d, "sh_w2", 2304, 5120);
    }
    return 0;
}
