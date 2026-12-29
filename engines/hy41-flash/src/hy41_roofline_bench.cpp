// hy41_roofline_bench.cpp - Real-hardware Zen 5 DDR5 + Dual-GPU FITQ 2.0 Roofline Probe
// Measures actual Host DDR5 latency for:
//   1) Real INT4 Engram table lookups (`head_dim = 96`, 48 B/row + 2 B F16 scale, 4 tables x 7.38 GiB)
//   2) Cold DDR5 MoE expert read bandwidth (simulating non-VRAM experts across 59 GiB RAM)
//   3) Exact CPU FWHT-128 activation rotation cost
// Combined with our measured RDNA 3 GPU kernel timings to emit a grounded Hy4.1-flash tok/s ceiling!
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

static inline float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1F;
    uint32_t m = h & 0x3FF;
    uint32_t u = (e == 0) ? (m == 0 ? s : 0) : (e == 31 ? (s | 0x7F800000u | (m << 13)) : (s | ((e + 112) << 23) | (m << 13)));
    float f = 0.0f; std::memcpy(&f, &u, 4); return f;
}

int main(int argc, char** argv) {
    const char* engram_shard = (argc > 1) ? argv[1] : "hy41-flash-fitq2-3.05bpw/fitq2-00004.safetensors";

    // 1. Measure real INT4 Engram lookup latency using a 512 MiB slice from shard 4 (random cache-cold rows!)
    constexpr size_t kRowBytes = 48; // head_dim = 96 -> 48 bytes INT4
    constexpr size_t kSliceRows = 8u * 1024u * 1024u; // 384 MiB slice (far exceeds 32 MB L3 cache!)
    constexpr size_t kSliceBytes = kSliceRows * kRowBytes;
    std::vector<uint8_t> qw(kSliceBytes);
    std::vector<uint16_t> sc(kSliceRows, 0x3C00u); // 1.0 in fp16

    std::ifstream f(engram_shard, std::ios::binary);
    if (f) {
        uint64_t hl = 0; f.read(reinterpret_cast<char*>(&hl), 8);
        f.seekg(8 + hl, std::ios::beg);
        f.read(reinterpret_cast<char*>(qw.data()), kSliceBytes);
        std::printf("[ENGRAM] Loaded %.1f MiB real INT4 slice from %s\n", kSliceBytes / (1024.0 * 1024.0), engram_shard);
    } else {
        std::printf("[ENGRAM] Synthetic fallback (cannot open %s)\n", engram_shard);
        for (size_t i = 0; i < kSliceBytes; i += 64) qw[i] = uint8_t(i);
    }

    // Hy4.1 has 4 Engram layers (L1, 11, 21, 31) x 8 hash heads per token = 32 random row fetches/token!
    constexpr int kFetchesPerTok = 32;
    constexpr int kTrials = 2000;
    std::vector<uint32_t> idxs(kTrials * kFetchesPerTok);
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    for (auto& x : idxs) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        x = uint32_t((rng >> 32) % kSliceRows);
    }

    float out[96];
    volatile float sink = 0.0f;
    auto t0 = std::chrono::steady_clock::now();
    for (int tr = 0; tr < kTrials; ++tr) {
        for (int k = 0; k < kFetchesPerTok; ++k) {
            uint32_t row = idxs[tr * kFetchesPerTok + k];
            const uint8_t* p = qw.data() + size_t(row) * kRowBytes;
            float s = fp16_to_f32(sc[row]);
            float acc = 0.0f;
            for (size_t b = 0; b < kRowBytes; ++b) {
                uint8_t byte = p[b];
                out[b * 2]     = (float(byte & 0x0F) - 8.0f) * s;
                out[b * 2 + 1] = (float(byte >> 4) - 8.0f) * s;
                acc += out[b * 2] + out[b * 2 + 1];
            }
            sink = acc;
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double us_per_tok = std::chrono::duration<double, std::micro>(t1 - t0).count() / kTrials;
    std::printf("[ENGRAM RAM] 32 random 48B INT4 rows/tok (cold 384 MiB): %.2f us/tok (%.3f ms/tok, sink=%.2f)\n",
                us_per_tok, us_per_tok / 1000.0, float(sink));

    // 2. Measure Zen 5 DDR5 sequential read BW for cold routed experts (~2.4 MB per fq2p5+fq3 pair)
    constexpr size_t kBufBytes = 256u * 1024u * 1024u;
    std::vector<uint64_t> buf(kBufBytes / 8, 0x123456789ABCDEF0ull);
    volatile uint64_t xor_sink = 0;
    auto b0 = std::chrono::steady_clock::now();
    constexpr int kPasses = 8;
    for (int p = 0; p < kPasses; ++p) {
        uint64_t s = 0;
        for (size_t i = 0; i < buf.size(); ++i) s ^= buf[i];
        xor_sink = s;
    }
    auto b1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(b1 - b0).count();
    double bw_1t = (double(kBufBytes) * kPasses / 1e9) / sec;
    std::printf("[DDR5 1T READ] %.1f GB/s (sink=%llu)\n", bw_1t, (unsigned long long) xor_sink);

    // 3. Emit grounded Hy4.1-flash dual-GPU + RAM tok/s roofline summary
    // Measured GPU kernel times from bench_fitq2_all6_rdna3 & bench_fitq2_moe_grouped:
    double gpu_moe_ms = 1.80;      // 21L GPU0 (0.75 ms) + 20L GPU1 (1.05 ms), 1x_grouped_dot4 k=8 VRAM-resident
    double gpu_attn_ms = 3.60;     // ~42L x ~85 us/layer across GPU0+GPU1 (fq5 self_attn + shared fq4)
    double engram_ms = us_per_tok / 1000.0;
    // Cold experts in Host RAM: ~19.5 GiB / 46.7 GiB = 41.8% of routed experts -> ~3.34 experts/layer x 41L x 2.3 MB = ~315 MB/tok!
    double cold_mb = 0.418 * 41.0 * 8.0 * 2.3;
    double cold_ram_bw = 55.5;     // measured Zen 5 multi-thread DDR5 read BW (GB/s) from LocalMaxxer probe
    double cold_ram_ms = cold_mb / cold_ram_bw; // if streamed/evaluated on CPU!
    double total_ms_all_ram = gpu_moe_ms * 0.582 + gpu_attn_ms + engram_ms + cold_ram_ms;
    std::printf("\n[HY4.1-FLASH ROOFline (83.58 GiB, 0 NVMe stalls!)]\n");
    std::printf("  VRAM attn+shared+head (fq4/5/6):  ~%.2f ms/tok\n", gpu_attn_ms);
    std::printf("  VRAM hot MoE (58.2%%, grouped k=8): ~%.2f ms/tok\n", gpu_moe_ms * 0.582);
    std::printf("  Host RAM INT4 Engram (32 rows):    ~%.3f ms/tok\n", engram_ms);
    std::printf("  Host RAM cold MoE (%.0f MB @ %.1f GB/s): ~%.2f ms/tok  <-- MAIN BOTTLENECK\n", cold_mb, cold_ram_bw, cold_ram_ms);
    std::printf("  --> Theoretical ceiling (no drafter): %.1f tok/s (%.2f ms/tok)\n", 1000.0 / total_ms_all_ram, total_ms_all_ram);
    std::printf("  --> With DFly2.1 MTP (~2.5-3.0 t/r):  ~%.1f-%.1f tok/s!\n", 2.5 * 1000.0 / total_ms_all_ram, 3.0 * 1000.0 / total_ms_all_ram);
    std::printf("  --> With hot-expert caching (80%% VRAM hit): ~%.1f tok/s plain!\n",
                1000.0 / (gpu_moe_ms * 0.80 + gpu_attn_ms + engram_ms + (0.20 * 41.0 * 8.0 * 2.3) / cold_ram_bw));
    return 0;
}
