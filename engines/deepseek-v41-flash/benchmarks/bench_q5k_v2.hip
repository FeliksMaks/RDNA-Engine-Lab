// bench_q5k_v2.hip - Sub-warp & wave-packed Q5_K GEMV for RDNA3 (gfx1100/gfx1101)
// Targets the exact tail-waste & low-occupancy shapes in DeepSeek-V4.1-Flash:
//   wq_b (32768x1280, nsb=40): 32 lanes wasted 37.5%! LPR=8 gives 40/8=5.0 exact!
//   wo_a (1024x4096, 8 slices): only 128 CTAs! 4-warp CTAs + LPR=16/8 boosts occupancy!
//   wo_b (5120x8192): ref already 613 GB/s -> test LPR=32 with uint4/128B & 4-warp!
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>

#define CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { fprintf(stderr, "HIP err %s at %d\n", hipGetErrorString(e), __LINE__); exit(1); } } while (0)

__device__ __forceinline__ float h2f(const uint8_t* p) {
    uint16_t u; __builtin_memcpy(&u, p, 2);
    return __half2float(*reinterpret_cast<const __half*>(&u));
}
__device__ __forceinline__ uint32_t ld4(const uint8_t* p) {
    uint32_t u; __builtin_memcpy(&u, p, 4); return u;
}
__device__ __forceinline__ void q4k_scale(const uint8_t* s, int ib, int& sc, int& m) {
    if (ib < 4) { sc = s[ib] & 63; m = s[ib + 4] & 63; }
    else { sc = (s[ib + 4] & 0x0f) | ((s[ib - 4] >> 6) << 4); m = (s[ib + 4] >> 4) | ((s[ib] >> 6) << 4); }
}
__device__ __forceinline__ int dp4a_iu8(uint32_t u, int x) {
    return __builtin_amdgcn_sudot4(false, (int)u, true, x, 0, false);
}
template <int LPR>
__device__ __forceinline__ float subwarp_sum(float v) {
#pragma unroll
    for (int off = LPR / 2; off > 0; off >>= 1) v += __shfl_down(v, off, LPR);
    return v;
}

// Reference 32 lanes/row (matches ds4_iq.cu mv_kernel)
template <int WARPS, int LPR>
__global__ void __launch_bounds__(WARPS * 32) q5k_lpr(
    const uint8_t* __restrict__ W, int ld, int K, int N,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ Y)
{
    const int tid = threadIdx.x;
    const int row = blockIdx.x * (WARPS * (32 / LPR)) + (tid / LPR);
    if (row >= N) return;
    const int lane = tid & (LPR - 1);
    const int nsb = K / 32;
    const uint8_t* wrow = W + (size_t)row * ld;
    float acc = 0.0f;
    for (int kb = lane; kb < nsb; kb += LPR) {
        const uint8_t* b = wrow + (size_t)(kb >> 3) * 176;
        const int ib = kb & 7;
        int sc, m; q4k_scale(b + 4, ib, sc, m);
        const uint8_t* qs = b + 48 + 32 * (ib >> 1);
        const int sh = 4 * (ib & 1);
        const int4* xp = (const int4*)(xq + (size_t)kb * 32);
        const int4 xa = xp[0], xb = xp[1];
        const int xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        int sdot = 0, xsum = 0;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            uint32_t q = ((ld4(qs + 4 * t) >> sh) & 0x0f0f0f0fu) | (((ld4(b + 16 + 4 * t) >> ib) & 0x01010101u) << 4);
            sdot += dp4a_iu8(q, xv[t]);
            xsum += __builtin_amdgcn_sudot4(false, 0x01010101, true, xv[t], 0, false);
        }
        acc = fmaf(xd[kb], (h2f(b) * (float)sc) * (float)sdot - (h2f(b + 2) * (float)m) * (float)xsum, acc);
    }
    float sum = subwarp_sum<LPR>(acc);
    if (lane == 0) Y[row] = sum;
}

// Super-packed: LPR=8 (1 superblock = 8 lanes, exact 1 lane per sub-block!) + superblock header read ONCE + broadcast via shfl!
// Wait: even better, read FULL qh[0..31] by lane 0..7? Each lane reads only ITS 4B slice? No: each sub-block needs ALL 32B of qh (1 bit per byte)!
// With LPR=8, every lane in a group handles sub-block `ib = lane` across ALL superblocks `blk = 0..nblk-1`.
// Also stage xq & xd & xsum in LDS when K <= 4096 (tiny: 1280B..4096B!).
template <int WARPS, int LPR, bool LDS_X>
__global__ void __launch_bounds__(WARPS * 32) q5k_lpr_fast(
    const uint8_t* __restrict__ W, int ld, int K, int N,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ Y)
{
    const int nsb = K / 32;
    extern __shared__ uint8_t smem[];
    int4* sxq = (int4*)smem;
    float* sxd = (float*)(smem + K);
    int* sxs = (int*)(smem + K + nsb * 4);
    if constexpr (LDS_X) {
        const int4* gx = (const int4*)xq;
        for (int i = threadIdx.x; i < K / 16; i += WARPS * 32) sxq[i] = gx[i];
        for (int i = threadIdx.x; i < nsb; i += WARPS * 32) sxd[i] = xd[i];
        __syncthreads();
        for (int kb = threadIdx.x; kb < nsb; kb += WARPS * 32) {
            const int4 xa = sxq[kb * 2], xb = sxq[kb * 2 + 1];
            int xs = 0;
            xs += __builtin_amdgcn_sudot4(false, 0x01010101, true, xa.x, 0, false);
            xs += __builtin_amdgcn_sudot4(false, 0x01010101, true, xa.y, 0, false);
            xs += __builtin_amdgcn_sudot4(false, 0x01010101, true, xa.z, 0, false);
            xs += __builtin_amdgcn_sudot4(false, 0x01010101, true, xa.w, 0, false);
            xs += __builtin_amdgcn_sudot4(false, 0x01010101, true, xb.x, 0, false);
            xs += __builtin_amdgcn_sudot4(false, 0x01010101, true, xb.y, 0, false);
            xs += __builtin_amdgcn_sudot4(false, 0x01010101, true, xb.z, 0, false);
            xs += __builtin_amdgcn_sudot4(false, 0x01010101, true, xb.w, 0, false);
            sxs[kb] = xs;
        }
        __syncthreads();
    }

    const int tid = threadIdx.x;
    const int row = blockIdx.x * (WARPS * (32 / LPR)) + (tid / LPR);
    if (row >= N) return;
    const int lane = tid & (LPR - 1);
    const uint8_t* wrow = W + (size_t)row * ld;
    float acc = 0.0f;
    for (int kb = lane; kb < nsb; kb += LPR) {
        const uint8_t* b = wrow + (size_t)(kb >> 3) * 176;
        const int ib = kb & 7;
        int sc, m; q4k_scale(b + 4, ib, sc, m);
        const uint8_t* qs = b + 48 + 32 * (ib >> 1);
        const int sh = 4 * (ib & 1);
        int4 xa, xb;
        float xdv;
        int xsum = 0;
        if constexpr (LDS_X) {
            xa = sxq[kb * 2]; xb = sxq[kb * 2 + 1]; xdv = sxd[kb]; xsum = sxs[kb];
        } else {
            const int4* xp = (const int4*)(xq + (size_t)kb * 32);
            xa = xp[0]; xb = xp[1]; xdv = xd[kb];
            xsum += __builtin_amdgcn_sudot4(false, 0x01010101, true, xa.x, 0, false);
            xsum += __builtin_amdgcn_sudot4(false, 0x01010101, true, xa.y, 0, false);
            xsum += __builtin_amdgcn_sudot4(false, 0x01010101, true, xa.z, 0, false);
            xsum += __builtin_amdgcn_sudot4(false, 0x01010101, true, xa.w, 0, false);
            xsum += __builtin_amdgcn_sudot4(false, 0x01010101, true, xb.x, 0, false);
            xsum += __builtin_amdgcn_sudot4(false, 0x01010101, true, xb.y, 0, false);
            xsum += __builtin_amdgcn_sudot4(false, 0x01010101, true, xb.z, 0, false);
            xsum += __builtin_amdgcn_sudot4(false, 0x01010101, true, xb.w, 0, false);
        }
        const int xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        int sdot = 0;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            uint32_t q = ((ld4(qs + 4 * t) >> sh) & 0x0f0f0f0fu) | (((ld4(b + 16 + 4 * t) >> ib) & 0x01010101u) << 4);
            sdot += dp4a_iu8(q, xv[t]);
        }
        acc = fmaf(xdv, (h2f(b) * (float)sc) * (float)sdot - (h2f(b + 2) * (float)m) * (float)xsum, acc);
    }
    float sum = subwarp_sum<LPR>(acc);
    if (lane == 0) Y[row] = sum;
}

// Also test batched multi-row LPR=32 with uint4 qs/qh loads (4 uint32 at once!) and NO extra instructions
template <int WARPS, int LPR>
__global__ void __launch_bounds__(WARPS * 32) q5k_lpr_v4(
    const uint8_t* __restrict__ W, int ld, int K, int N,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ Y)
{
    const int tid = threadIdx.x;
    const int row = blockIdx.x * (WARPS * (32 / LPR)) + (tid / LPR);
    if (row >= N) return;
    const int lane = tid & (LPR - 1);
    const int nsb = K / 32;
    const uint8_t* wrow = W + (size_t)row * ld;
    float acc = 0.0f;
    for (int kb = lane; kb < nsb; kb += LPR) {
        const uint8_t* b = wrow + (size_t)(kb >> 3) * 176;
        const int ib = kb & 7;
        int sc, m; q4k_scale(b + 4, ib, sc, m);
        const uint8_t* qs = b + 48 + 32 * (ib >> 1);
        const int sh = 4 * (ib & 1);
        // Load ALL 32B of qs & qh in 2x uint4-width unaligned bursts before dot loop
        uint32_t qw[8], hw[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) { qw[t] = ld4(qs + 4 * t); hw[t] = ld4(b + 16 + 4 * t); }
        const int4* xp = (const int4*)(xq + (size_t)kb * 32);
        const int4 xa = xp[0], xb = xp[1];
        const int xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        int sdot = 0, xsum = 0;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            uint32_t q = ((qw[t] >> sh) & 0x0f0f0f0fu) | (((hw[t] >> ib) & 0x01010101u) << 4);
            sdot += dp4a_iu8(q, xv[t]);
            xsum += __builtin_amdgcn_sudot4(false, 0x01010101, true, xv[t], 0, false);
        }
        acc = fmaf(xd[kb], (h2f(b) * (float)sc) * (float)sdot - (h2f(b + 2) * (float)m) * (float)xsum, acc);
    }
    float sum = subwarp_sum<LPR>(acc);
    if (lane == 0) Y[row] = sum;
}

void run_shape(const char* name, int K, int N, int dev) {
    CHECK(hipSetDevice(dev));
    hipDeviceProp_t prop; CHECK(hipGetDeviceProperties(&prop, dev));
    const int ld = (K / 256) * 176;
    const size_t wbytes = (size_t)N * ld;
    const int ncopies = std::max(1, (int)((256ull * 1024 * 1024 + wbytes - 1) / wbytes));
    std::vector<uint8_t> hW(wbytes);
    for (size_t i = 0; i < wbytes; ++i) hW[i] = (uint8_t)((i * 131u + 17u) & 255u);
    for (int r = 0; r < N; ++r)
        for (int b = 0; b < K / 256; ++b) {
            uint8_t* p = hW.data() + (size_t)r * ld + b * 176;
            __half h1 = __float2half(0.01f), h2 = __float2half(0.002f);
            __builtin_memcpy(p, &h1, 2); __builtin_memcpy(p + 2, &h2, 2);
        }
    std::vector<int8_t> hxq(K); std::vector<float> hxd(K / 32);
    for (int i = 0; i < K; ++i) hxq[i] = (int8_t)((i * 37) % 127 - 63);
    for (int i = 0; i < K / 32; ++i) hxd[i] = 0.01f * (1 + (i % 5));
    std::vector<uint8_t*> dWs(ncopies);
    for (int c = 0; c < ncopies; ++c) { CHECK(hipMalloc(&dWs[c], wbytes)); CHECK(hipMemcpy(dWs[c], hW.data(), wbytes, hipMemcpyHostToDevice)); }
    int8_t* dxq; float *dxd, *dYref, *dY;
    CHECK(hipMalloc(&dxq, K)); CHECK(hipMemcpy(dxq, hxq.data(), K, hipMemcpyHostToDevice));
    CHECK(hipMalloc(&dxd, (K/32)*4)); CHECK(hipMemcpy(dxd, hxd.data(), (K/32)*4, hipMemcpyHostToDevice));
    CHECK(hipMalloc(&dYref, N*4)); CHECK(hipMalloc(&dY, N*4));
    const size_t smem = (size_t)K + (size_t)(K/32)*8;

    auto bench = [&](const char* kname, auto fn) {
        hipLaunchKernelGGL((q5k_lpr<8,32>), dim3((N+7)/8), dim3(256), 0, 0, dWs[0], ld, K, N, dxq, dxd, dYref);
        fn(dWs[0], dY);
        CHECK(hipDeviceSynchronize());
        std::vector<float> hRef(N), hOut(N);
        CHECK(hipMemcpy(hRef.data(), dYref, N*4, hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(hOut.data(), dY, N*4, hipMemcpyDeviceToHost));
        float maxd = 0.0f;
        for (int i = 0; i < N; ++i) maxd = std::max(maxd, fabsf(hOut[i]-hRef[i]) / std::max(1.0f, fabsf(hRef[i])));
        for (int i = 0; i < 6; ++i) fn(dWs[i%ncopies], dY);
        CHECK(hipDeviceSynchronize());
        hipEvent_t e0, e1; CHECK(hipEventCreate(&e0)); CHECK(hipEventCreate(&e1));
        const int iters = 80;
        CHECK(hipEventRecord(e0));
        for (int i = 0; i < iters; ++i) fn(dWs[i%ncopies], dY);
        CHECK(hipEventRecord(e1)); CHECK(hipEventSynchronize(e1));
        float ms = 0.0f; CHECK(hipEventElapsedTime(&ms, e0, e1)); ms /= iters;
        printf("  dev%d %-8s %-18s %6.2f us  %6.1f GB/s  rel=%.2e\n", dev, name, kname, ms*1000.0f, (wbytes/1e9)/(ms/1e3), maxd);
        CHECK(hipEventDestroy(e0)); CHECK(hipEventDestroy(e1));
    };

    printf("\n=== GPU%d %s (N=%d K=%d, %.2f MB) ===\n", dev, prop.gcnArchName, N, K, wbytes/1e6);
    bench("ref_W8_L32",    [&](uint8_t* w, float* y){ hipLaunchKernelGGL((q5k_lpr<8,32>), dim3((N+7)/8), dim3(256), 0, 0, w, ld, K, N, dxq, dxd, y); });
    bench("lpr_W4_L32",    [&](uint8_t* w, float* y){ hipLaunchKernelGGL((q5k_lpr<4,32>), dim3((N+3)/4), dim3(128), 0, 0, w, ld, K, N, dxq, dxd, y); });
    bench("lpr_W8_L16",    [&](uint8_t* w, float* y){ hipLaunchKernelGGL((q5k_lpr<8,16>), dim3((N+15)/16), dim3(256), 0, 0, w, ld, K, N, dxq, dxd, y); });
    bench("lpr_W4_L16",    [&](uint8_t* w, float* y){ hipLaunchKernelGGL((q5k_lpr<4,16>), dim3((N+7)/8), dim3(128), 0, 0, w, ld, K, N, dxq, dxd, y); });
    bench("lpr_W8_L8",     [&](uint8_t* w, float* y){ hipLaunchKernelGGL((q5k_lpr<8,8>), dim3((N+31)/32), dim3(256), 0, 0, w, ld, K, N, dxq, dxd, y); });
    bench("lpr_W4_L8",     [&](uint8_t* w, float* y){ hipLaunchKernelGGL((q5k_lpr<4,8>), dim3((N+15)/16), dim3(128), 0, 0, w, ld, K, N, dxq, dxd, y); });
    bench("lds_W8_L8",     [&](uint8_t* w, float* y){ hipLaunchKernelGGL((q5k_lpr_fast<8,8,true>), dim3((N+31)/32), dim3(256), smem, 0, w, ld, K, N, dxq, dxd, y); });
    bench("lds_W8_L16",    [&](uint8_t* w, float* y){ hipLaunchKernelGGL((q5k_lpr_fast<8,16,true>), dim3((N+15)/16), dim3(256), smem, 0, w, ld, K, N, dxq, dxd, y); });
    bench("v4_W8_L8",      [&](uint8_t* w, float* y){ hipLaunchKernelGGL((q5k_lpr_v4<8,8>), dim3((N+31)/32), dim3(256), 0, 0, w, ld, K, N, dxq, dxd, y); });
    bench("v4_W8_L16",     [&](uint8_t* w, float* y){ hipLaunchKernelGGL((q5k_lpr_v4<8,16>), dim3((N+15)/16), dim3(256), 0, 0, w, ld, K, N, dxq, dxd, y); });
    bench("v4_W8_L32",     [&](uint8_t* w, float* y){ hipLaunchKernelGGL((q5k_lpr_v4<8,32>), dim3((N+7)/8), dim3(256), 0, 0, w, ld, K, N, dxq, dxd, y); });
    bench("v4_W4_L32",     [&](uint8_t* w, float* y){ hipLaunchKernelGGL((q5k_lpr_v4<4,32>), dim3((N+3)/4), dim3(128), 0, 0, w, ld, K, N, dxq, dxd, y); });
    for (auto p : dWs) (void)hipFree(p);
    (void)hipFree(dxq); (void)hipFree(dxd); (void)hipFree(dYref); (void)hipFree(dY);
}

int main() {
    for (int dev = 0; dev < 2; ++dev) {
        run_shape("wq_b", 1280, 32768, dev);
        run_shape("wo_b", 8192, 5120, dev);
        run_shape("wo_a", 4096, 1024, dev);
    }
    return 0;
}
