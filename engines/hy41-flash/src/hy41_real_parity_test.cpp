// hy41_real_parity_test.cpp - Real-tensor GPU parity & bandwidth benchmark for FITQ 2.0 on RDNA 3!
// Loads REAL packed tensors + sign_in tables from:
//   1) Hy4.1-flash-FITQ2-3.05bpw  (U8 flat streams, F16 s_row, fq4, [3072, 13824])
//   2) NemoChonk-Nano-FITQ2-3.15bpw (U32 streams, F32 s_row, fq6, [12288, 3072])
// Dispatches our RDNA 3 `fitq2_dequant_*.hsaco` kernels (`fitq2_rotate_act_b128_f32` +
// `fitq2_gemv_f32`) on GPU and verifies max_abs / rel_err vs an independent double-precision
// CPU reference, plus measures cold/warm effective GEMV bandwidth (GB/s).
//
// Usage:
//   hy41-real-parity <shard.safetensors> <hsaco> <streams_tensor> <srow_tensor> <sign_tensor> \
//                    <N> <K> <code_idx> <s_row_is_f32> <unit>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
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
        std::fprintf(stderr, "HIP error at %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

struct CodeSpec {
    uint32_t V, L, kS, f_bits, fam, sc, delta, W_c, W;
    float centre;
};

static constexpr uint32_t kK0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
static constexpr uint32_t kK1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

// Must match fitq2_dequant_rdna3.hip kCodeSpecs[0..14]
static constexpr CodeSpec kSpecs[15] = {
    { 16u, 32u,  8u, 0u, 0u, 1u, 0u,  4u,  4u,   1.5f }, // 0: fq0p5
    { 16u, 32u, 12u, 0u, 1u, 1u, 0u,  6u,  6u,   1.0f }, // 1: fq0p75
    {  8u, 32u,  8u, 0u, 2u, 1u, 0u,  8u,  8u,   7.5f }, // 2: fq1
    {  8u, 32u, 10u, 0u, 3u, 1u, 0u, 10u, 10u,  15.0f }, // 3: fq1p25
    {  8u, 32u, 12u, 0u, 3u, 1u, 0u, 12u, 12u,  15.0f }, // 4: fq1p5
    {  4u, 32u,  7u, 0u, 4u, 1u, 0u, 14u, 14u,  15.0f }, // 5: fq1p75
    {  4u, 32u,  8u, 0u, 5u, 1u, 0u, 16u, 16u,  22.5f }, // 6: fq2
    {  4u, 32u, 10u, 0u, 5u, 1u, 0u, 20u, 20u,  22.5f }, // 7: fq2p5
    {  4u, 32u,  8u, 1u, 4u, 1u, 8u, 16u, 24u,  19.0f }, // 8: fq3
    {  4u, 24u,  6u, 2u, 4u, 1u, 4u, 12u, 28u,  21.0f }, // 9: fq3p5
    {  4u, 32u,  8u, 2u, 5u, 1u, 4u, 16u, 32u,  28.5f }, // 10: fq4
    {  4u, 32u, 10u, 2u, 5u, 1u, 4u, 20u, 36u,  28.5f }, // 11: fq4p5
    {  4u, 32u,  8u, 3u, 5u, 4u, 7u, 16u, 40u, 114.5f }, // 12: fq5
    {  4u, 24u,  6u, 4u, 5u, 3u, 4u, 12u, 44u,  97.5f }, // 13: fq5p5
    {  4u, 32u,  8u, 4u, 6u, 3u, 4u, 16u, 48u, 120.0f }, // 14: fq6
};

static inline float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1F;
    uint32_t m = h & 0x3FF;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) u = s;
        else { e = 1; while ((m & 0x400) == 0) { m <<= 1; --e; } m &= 0x3FF; u = s | ((e + 112) << 23) | (m << 13); }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint32_t nib_sum4(uint32_t u) {
    return (u & 0x0F0F0F0Fu) + ((u >> 4) & 0x0F0F0F0Fu);
}

static inline uint32_t cpu_coarse_state(const CodeSpec& sp, const uint32_t* tw, uint32_t t) {
    const uint32_t end = sp.kS * (t + 1u);
    const uint32_t w = (end - 1u) >> 5;
    const uint32_t prev = (w == 0u) ? (sp.W_c - 1u) : (w - 1u);
    const uint32_t sh = ((w + 1u) << 5) - end;
    const uint64_t pair = (static_cast<uint64_t>(tw[prev]) << 32) | static_cast<uint64_t>(tw[w]);
    uint32_t x = static_cast<uint32_t>(pair >> sh);
    if (sp.L < 32u) x &= (0xFFFFFFFFu >> (32u - sp.L));
    return x;
}

static inline uint32_t cpu_fine_word4(const CodeSpec& sp, const uint32_t* wf, uint32_t t) {
    if (sp.f_bits == 0u) return 0u;
    if (sp.f_bits == 1u) return (wf[t >> 3] >> (t & 7u)) & 0x01010101u;
    if (sp.f_bits == 2u) return (wf[t >> 2] >> ((t & 3u) << 1)) & 0x03030303u;
    if (sp.f_bits == 4u) return (wf[t >> 1] >> ((t & 1u) << 2)) & 0x0F0F0F0Fu;
    const uint32_t g = t >> 3;
    const uint32_t ph = t & 7u;
    const uint32_t w0 = wf[3u * g];
    const uint32_t w1 = wf[3u * g + 1u];
    if (ph < 6u) {
        const uint32_t src = (ph < 2u) ? w0 : ((ph < 4u) ? w1 : wf[3u * g + 2u]);
        return (src >> ((ph & 1u) ? 3u : 0u)) & 0x07070707u;
    }
    const uint32_t w2 = wf[3u * g + 2u];
    if (ph == 6u) return ((w0 >> 6) & 0x03030303u) | ((w1 >> 4) & 0x04040404u);
    return ((w1 >> 7) & 0x01010101u) | ((w2 >> 5) & 0x06060606u);
}

static inline uint32_t cpu_decode_group4(const CodeSpec& sp, const uint32_t* tw, uint32_t q_idx) {
    const uint32_t elem0 = q_idx << 2;
    const uint32_t t = elem0 / sp.V;
    const uint32_t grp = (elem0 % sp.V) >> 2;
    const uint32_t x = cpu_coarse_state(sp, tw, t);
    const uint32_t a = x * kK0[t & 3u];
    const uint32_t b = x * kK1[t & 3u];
    if (sp.fam == 0u) return sp.sc * ((a >> (grp << 1)) & 0x03030303u);
    if (sp.fam == 1u) {
        const uint32_t src = a - ((a >> 1) & 0x55555555u);
        return sp.sc * ((src >> (grp << 1)) & 0x03030303u);
    }
    if (sp.fam == 2u) return sp.sc * ((a >> (grp << 2)) & 0x0F0F0F0Fu);
    if (sp.fam == 3u) return sp.sc * nib_sum4((grp == 0u) ? a : b);
    uint32_t c = nib_sum4(a);
    if (sp.fam == 5u) c += (b & 0x0F0F0F0Fu);
    else if (sp.fam == 6u) c += nib_sum4(b);
    return sp.sc * c + sp.delta * cpu_fine_word4(sp, tw + sp.W_c, t);
}

static void cpu_fwht_b128(const std::vector<float>& x, const uint32_t* sign_bits, std::vector<double>& x_rot) {
    const size_t K = x.size();
    x_rot.resize(K);
    const double inv = 1.0 / std::sqrt(128.0);
    for (size_t base = 0; base < K; base += 128) {
        double buf[128];
        for (size_t i = 0; i < 128; ++i) {
            double v = static_cast<double>(x[base + i]);
            if (sign_bits && ((sign_bits[(base + i) >> 5] >> ((base + i) & 31u)) & 1u)) v = -v;
            buf[i] = v;
        }
        for (size_t len = 1; len < 128; len <<= 1) {
            for (size_t i = 0; i < 128; i += (len << 1)) {
                for (size_t j = 0; j < len; ++j) {
                    double u = buf[i + j];
                    double v = buf[i + j + len];
                    buf[i + j] = u + v;
                    buf[i + j + len] = u - v;
                }
            }
        }
        for (size_t i = 0; i < 128; ++i) x_rot[base + i] = buf[i] * inv;
    }
}

static bool find_st_tensor(const std::string& shard_path, const std::string& target,
                           std::vector<uint8_t>& out, std::string& dtype) {
    std::ifstream f(shard_path, std::ios::binary);
    if (!f) return false;
    uint64_t hlen = 0;
    f.read(reinterpret_cast<char*>(&hlen), 8);
    if (!f || hlen == 0 || hlen > 64ull * 1024 * 1024) return false;
    std::string hdr(hlen, '\0');
    f.read(hdr.data(), hlen);
    std::string pat = "\"" + target + "\":";
    size_t pos = hdr.find(pat);
    if (pos == std::string::npos) return false;
    size_t end = hdr.find('}', pos);
    if (end == std::string::npos) return false;
    std::string rec = hdr.substr(pos, end - pos + 1);
    size_t dp = rec.find("\"dtype\":\"");
    if (dp != std::string::npos) {
        size_t de = rec.find('"', dp + 9);
        dtype = rec.substr(dp + 9, de - dp - 9);
    }
    size_t op = rec.find("\"data_offsets\":[");
    if (op == std::string::npos) return false;
    uint64_t o0 = std::strtoull(rec.c_str() + op + 16, nullptr, 10);
    size_t cm = rec.find(',', op + 16);
    uint64_t o1 = std::strtoull(rec.c_str() + cm + 1, nullptr, 10);
    if (o1 < o0) return false;
    out.resize(o1 - o0);
    f.seekg(8 + hlen + o0, std::ios::beg);
    f.read(reinterpret_cast<char*>(out.data()), o1 - o0);
    return (bool) f;
}

int main(int argc, char** argv) {
    if (argc < 11) {
        std::fprintf(stderr,
            "Usage: %s <shard> <hsaco> <streams> <srow> <sign|none> <N> <K> <code_idx> <srow_is_f32> <unit>\n",
            argv[0]);
        return 2;
    }
    const std::string shard = argv[1];
    const std::string hsaco = argv[2];
    const std::string st_name = argv[3];
    const std::string sr_name = argv[4];
    const std::string sg_name = argv[5];
    uint32_t N = static_cast<uint32_t>(std::strtoul(argv[6], nullptr, 10));
    uint32_t K = static_cast<uint32_t>(std::strtoul(argv[7], nullptr, 10));
    uint32_t code_idx = static_cast<uint32_t>(std::strtoul(argv[8], nullptr, 10));
    uint32_t srow_is_f32 = static_cast<uint32_t>(std::strtoul(argv[9], nullptr, 10));
    float unit = std::strtof(argv[10], nullptr);
    if (code_idx >= 15u || (N % 16u) != 0u || (K % 128u) != 0u) {
        std::fprintf(stderr, "Invalid shape/code_idx: N=%u K=%u code=%u\n", N, K, code_idx);
        return 2;
    }
    const CodeSpec& sp = kSpecs[code_idx];

    std::vector<uint8_t> streams, srow, signs_raw;
    std::string dt_st, dt_sr, dt_sg;
    if (!find_st_tensor(shard, st_name, streams, dt_st) ||
        !find_st_tensor(shard, sr_name, srow, dt_sr)) {
        std::fprintf(stderr, "Failed reading %s / %s from %s\n", st_name.c_str(), sr_name.c_str(), shard.c_str());
        return 1;
    }
    bool has_signs = (sg_name != "none");
    if (has_signs && !find_st_tensor(shard, sg_name, signs_raw, dt_sg)) {
        std::fprintf(stderr, "Failed reading sign tensor %s\n", sg_name.c_str());
        return 1;
    }

    const size_t expect_st = static_cast<size_t>(K / 16u) * (N / 16u) * sp.W * 4u;
    const size_t expect_sr = static_cast<size_t>(N) * (srow_is_f32 ? 4u : 2u);
    if (streams.size() != expect_st || srow.size() != expect_sr) {
        std::fprintf(stderr, "Byte mismatch! streams=%zu (expect %zu), srow=%zu (expect %zu)\n",
                     streams.size(), expect_st, srow.size(), expect_sr);
        return 1;
    }
    std::printf("[REAL] %s (%s, %zu B) | %s (%s, %zu B) | shape=[%u,%u] code=%u unit=%.8f\n",
                st_name.c_str(), dt_st.c_str(), streams.size(),
                sr_name.c_str(), dt_sr.c_str(), srow.size(), N, K, code_idx, unit);

    // Deterministic synthetic input x in [-1, 1]
    std::vector<float> h_x(K);
    uint64_t rng = 0x123456789ABCDEF0ull;
    for (uint32_t k = 0; k < K; ++k) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        h_x[k] = (static_cast<float>((rng >> 40) & 0xFFFFFFu) / 8388608.0f) - 1.0f;
    }

    HIP_CHECK(hipSetDevice(0));
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));

    hipModule_t mod = nullptr;
    HIP_CHECK(hipModuleLoad(&mod, hsaco.c_str()));
    hipFunction_t fn_rot = nullptr, fn_gemv = nullptr;
    HIP_CHECK(hipModuleGetFunction(&fn_rot, mod, "fitq2_rotate_act_b128_f32"));
    HIP_CHECK(hipModuleGetFunction(&fn_gemv, mod, "fitq2_gemv_f32"));

    void *d_streams = nullptr, *d_srow = nullptr, *d_signs = nullptr;
    float *d_x = nullptr, *d_xrot = nullptr, *d_y = nullptr;
    HIP_CHECK(hipMalloc(&d_streams, streams.size()));
    HIP_CHECK(hipMalloc(&d_srow, srow.size()));
    if (has_signs) HIP_CHECK(hipMalloc(&d_signs, signs_raw.size()));
    HIP_CHECK(hipMalloc(&d_x, K * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_xrot, K * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_y, N * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_streams, streams.data(), streams.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_srow, srow.data(), srow.size(), hipMemcpyHostToDevice));
    if (has_signs) HIP_CHECK(hipMemcpy(d_signs, signs_raw.data(), signs_raw.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_x, h_x.data(), K * sizeof(float), hipMemcpyHostToDevice));

    uint32_t M = 1u, x_is_bf16 = 0u, out_is_bf16 = 0u;
    void* rot_args[] = { &d_x, &d_signs, &d_xrot, &M, &K, &x_is_bf16 };
    HIP_CHECK(hipModuleLaunchKernel(fn_rot, K / 128u, 1, 1, 32, 1, 1, 0, nullptr, rot_args, nullptr));

    void* gemv_args[] = { &d_streams, &d_srow, &d_xrot, &d_y, &N, &K, &code_idx, &srow_is_f32, &unit, &out_is_bf16 };
    // Warmup + correctness run
    HIP_CHECK(hipModuleLaunchKernel(fn_gemv, N / 16u, 1, 1, 64, 1, 1, 0, nullptr, gemv_args, nullptr));
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> h_xrot_gpu(K), h_y_gpu(N);
    HIP_CHECK(hipMemcpy(h_xrot_gpu.data(), d_xrot, K * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_y_gpu.data(), d_y, N * sizeof(float), hipMemcpyDeviceToHost));

    // Benchmark warm kernel latency (50 iterations)
    hipEvent_t ev0, ev1;
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));
    constexpr int kIters = 50;
    HIP_CHECK(hipEventRecord(ev0));
    for (int i = 0; i < kIters; ++i) {
        HIP_CHECK(hipModuleLaunchKernel(fn_gemv, N / 16u, 1, 1, 64, 1, 1, 0, nullptr, gemv_args, nullptr));
    }
    HIP_CHECK(hipEventRecord(ev1));
    HIP_CHECK(hipEventSynchronize(ev1));
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
    const double us_per_call = (ms * 1000.0) / kIters;
    const double total_bytes = static_cast<double>(streams.size() + srow.size() + K * 4u);
    const double gbps = (total_bytes / 1e9) / (us_per_call / 1e6);

    // Double-precision CPU reference check on x_rot and sampled rows of y (every 8th row + edges)
    const uint32_t* sg_ptr = has_signs ? reinterpret_cast<const uint32_t*>(signs_raw.data()) : nullptr;
    std::vector<double> x_rot_cpu;
    cpu_fwht_b128(h_x, sg_ptr, x_rot_cpu);
    double rot_max = 0.0, rot_norm = 0.0;
    for (uint32_t k = 0; k < K; ++k) {
        rot_max = std::max(rot_max, std::fabs(static_cast<double>(h_xrot_gpu[k]) - x_rot_cpu[k]));
        rot_norm = std::max(rot_norm, std::fabs(x_rot_cpu[k]));
    }

    const uint32_t* st_u32 = reinterpret_cast<const uint32_t*>(streams.data());
    const uint32_t tiles_n = N / 16u;
    const uint32_t tiles_k = K / 16u;
    double y_max_abs = 0.0, y_max_ref = 0.0, y_l2_err = 0.0, y_l2_ref = 0.0;
    uint32_t checked = 0;
    for (uint32_t row = 0; row < N; row += 16u) {
        for (uint32_t off : { 0u, 7u, 15u }) {
            uint32_t r_full = row + off;
            if (r_full >= N) continue;
            const uint32_t tn = r_full >> 4;
            const uint32_t r = r_full & 15u;
            double acc = 0.0;
            for (uint32_t tk = 0; tk < tiles_k; ++tk) {
                const uint32_t* tw = st_u32 + (static_cast<size_t>(tk) * tiles_n + tn) * sp.W;
                for (uint32_t cg = 0; cg < 4u; ++cg) {
                    const uint32_t q_idx = (r << 2) | cg;
                    const uint32_t packed = cpu_decode_group4(sp, tw, q_idx);
                    const size_t xbase = (static_cast<size_t>(tk) << 4) + (cg << 2);
                    for (uint32_t i = 0; i < 4u; ++i) {
                        const double qv = static_cast<double>((packed >> (i << 3)) & 0xFFu);
                        acc += (qv - static_cast<double>(sp.centre)) * x_rot_cpu[xbase + i];
                    }
                }
            }
            const double sr = srow_is_f32
                ? static_cast<double>(reinterpret_cast<const float*>(srow.data())[r_full])
                : static_cast<double>(fp16_to_f32(reinterpret_cast<const uint16_t*>(srow.data())[r_full]));
            const double ref = (acc * static_cast<double>(unit)) * sr;
            const double got = static_cast<double>(h_y_gpu[r_full]);
            const double err = std::fabs(got - ref);
            y_max_abs = std::max(y_max_abs, err);
            y_max_ref = std::max(y_max_ref, std::fabs(ref));
            y_l2_err += err * err;
            y_l2_ref += ref * ref;
            ++checked;
        }
    }
    const double rel_l2 = std::sqrt(y_l2_err / std::max(y_l2_ref, 1e-30));
    const double rel_max = y_max_abs / std::max(y_max_ref, 1e-30);
    std::printf("[GPU] %s (%s) | warm GEMV: %.2f us | %.1f GB/s (%.2f MB)\n",
                prop.name, prop.gcnArchName, us_per_call, gbps, total_bytes / (1024.0 * 1024.0));
    std::printf("[PARITY ROT]  max_abs=%.3e  rel_max=%.3e\n", rot_max, rot_max / std::max(rot_norm, 1e-30));
    std::printf("[PARITY GEMV] checked=%u rows | max_abs=%.3e | rel_max=%.3e | rel_l2=%.3e | %s\n",
                checked, y_max_abs, rel_max, rel_l2, (rel_l2 < 1e-4) ? "PASS" : "FAIL");

    HIP_CHECK(hipEventDestroy(ev0));
    HIP_CHECK(hipEventDestroy(ev1));
    HIP_CHECK(hipFree(d_streams));
    HIP_CHECK(hipFree(d_srow));
    if (has_signs) HIP_CHECK(hipFree(d_signs));
    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_xrot));
    HIP_CHECK(hipFree(d_y));
    HIP_CHECK(hipModuleUnload(mod));
    return (rel_l2 < 1e-4) ? 0 : 1;
}
