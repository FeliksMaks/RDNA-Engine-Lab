// hy41_tiered_loader.hpp - Custom multi-GPU + Host RAM tiered planner & manifest loader
// for Hy4.1-flash-FITQ2-3.05bpw (FITQ 2.0).
//
// Why this exists: single-GPU unified-memory runtimes require >=84 GiB free on one device.
// This prototype splits layers across multiple discrete AMD GPUs (VRAM) while keeping
// INT4 Engram tables and cold routed experts in Host DDR5 RAM / mmap.
//
// Format references (credited in CREDITS.md):
//   - WarpGrid v0.12.3 FITQ 2.0 layout (cglab-public/warpgrid)
//   - TensorFold v1.5.0 fitq2_codes.zig (ashhart/TensorFold, Apache-2.0)
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace rdna_hy41 {

struct GpuBudget {
    int id = 0;
    std::string name;
    std::string arch;
    uint64_t total_bytes = 0;
    uint64_t free_bytes = 0;
    uint64_t usable_bytes = 0; // after safety reserve
};

struct LayerCost {
    int layer_id = -1;
    uint64_t dense_bytes = 0;
    uint64_t expert_bytes = 0;
    uint64_t engram_bytes = 0;
};

struct TierPlan {
    std::vector<int> layer_gpu;            // -1 = host RAM, >=0 = GPU index
    std::vector<uint64_t> gpu_dense_used;
    std::vector<uint64_t> gpu_expert_used;
    std::vector<int> gpu_hot_experts;
    uint64_t host_expert_bytes = 0;
    uint64_t host_engram_bytes = 0;
    uint64_t vision_bytes = 0;
    uint64_t drafter_bytes = 0;
    uint64_t lm_head_bytes = 0;
    int lm_head_gpu = -1;
    int vision_gpu = -1;
    int drafter_gpu = -1;
};

// Lightweight scanner for fitq_manifest.json (avoids heavy external JSON dependencies).
// Tallies byte budgets by category across all 43,882 records in Hy4.1-flash-FITQ2-3.05bpw.
struct ManifestSummary {
    bool ok = false;
    uint64_t total_bytes = 0;
    uint64_t lm_head_bytes = 0;
    uint64_t embed_bytes = 0;
    uint64_t vision_bytes = 0;
    uint64_t drafter_bytes = 0;
    uint64_t engram_bytes = 0;
    uint64_t dense_bytes = 0;
    uint64_t expert_bytes = 0;
    size_t record_count = 0;
    size_t packed_count = 0;
    size_t exact_count = 0;
    std::vector<LayerCost> layers;

    static bool extract_uint(const std::string& line, const char* key, uint64_t& out) {
        std::string pat = std::string("\"") + key + "\":";
        size_t pos = line.find(pat);
        if (pos == std::string::npos) return false;
        pos += pat.size();
        while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
        if (pos >= line.size() || line[pos] < '0' || line[pos] > '9') return false;
        out = std::strtoull(line.c_str() + pos, nullptr, 10);
        return true;
    }

    static bool extract_str(const std::string& line, const char* key, std::string& out) {
        std::string pat = std::string("\"") + key + "\":";
        size_t pos = line.find(pat);
        if (pos == std::string::npos) return false;
        pos += pat.size();
        while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
        if (pos >= line.size() || line[pos] != '"') return false;
        size_t end = line.find('"', pos + 1);
        if (end == std::string::npos) return false;
        out = line.substr(pos + 1, end - pos - 1);
        return true;
    }
};

inline ManifestSummary scan_manifest(const std::string& model_dir, int num_layers = 42) {
    ManifestSummary ms;
    ms.layers.resize((size_t) num_layers);
    for (int i = 0; i < num_layers; ++i) ms.layers[(size_t) i].layer_id = i;

    const std::string path = model_dir + "/fitq_manifest.json";
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "[hy41] cannot open %s\n", path.c_str());
        return ms;
    }

    std::string buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    // Parse meta.shards[] directly: exact 53-shard layout of Hy4.1-flash-FITQ2-3.05bpw
    // (4x 7.68 GiB INT4 Engram tables, 42 transformer layers, dfly 0.50 GiB, global_head 0.33 GiB, global_embed 0.73 GiB).
    size_t spos = buf.find("\"shards\":[");
    if (spos != std::string::npos) {
        size_t send = buf.find(']', spos);
        size_t cur = spos;
        while (send != std::string::npos && cur < send) {
            size_t obj_s = buf.find('{', cur);
            if (obj_s == std::string::npos || obj_s >= send) break;
            size_t obj_e = buf.find('}', obj_s);
            if (obj_e == std::string::npos || obj_e > send) break;
            std::string rec = buf.substr(obj_s, obj_e - obj_s + 1);
            cur = obj_e + 1;

            std::string file, group;
            uint64_t bytes = 0;
            if (!ManifestSummary::extract_str(rec, "file", file)) continue;
            ManifestSummary::extract_str(rec, "group", group);
            ManifestSummary::extract_uint(rec, "bytes", bytes);
            ms.record_count++;
            ms.total_bytes += bytes;

            constexpr uint64_t kEngramMinBytes = 4ull * 1024ull * 1024ull * 1024ull; // 7.68 GiB INT4 tables
            if (group == "global_head") {
                ms.lm_head_bytes += bytes;
            } else if (group == "global_embed") {
                ms.embed_bytes += bytes;
            } else if (group == "dfly") {
                ms.drafter_bytes += bytes;
            } else if (group == "core" || group == "vision" || group == "dense" || group == "mtp") {
                // NemoChonk-style manifest grouping (non-routed weights fit directly in GPU VRAM)
                ms.dense_bytes += bytes;
                if (!ms.layers.empty()) ms.layers[0].dense_bytes += bytes;
            } else if (group == "experts") {
                ms.expert_bytes += bytes;
                // Spread evenly across layers for tier planning
                for (int li = 0; li < num_layers; ++li) {
                    ms.layers[(size_t) li].expert_bytes += bytes / (uint64_t) num_layers;
                }
            } else if (group.rfind("layer_", 0) == 0) {
                int li = std::atoi(group.c_str() + 6);
                if (bytes >= kEngramMinBytes) {
                    ms.engram_bytes += bytes;
                    if (li >= 0 && li < num_layers) ms.layers[(size_t) li].engram_bytes += bytes;
                } else {
                    // Dense + routed experts per layer (~0.10 GiB dense / ~1.12 GiB experts on non-Engram shards)
                    uint64_t dense_est = bytes < (200ull * 1024ull * 1024ull) ? bytes : (105ull * 1024ull * 1024ull);
                    uint64_t exp_est = bytes > dense_est ? (bytes - dense_est) : 0;
                    ms.dense_bytes += dense_est;
                    ms.expert_bytes += exp_est;
                    if (li >= 0 && li < num_layers) {
                        ms.layers[(size_t) li].dense_bytes += dense_est;
                        ms.layers[(size_t) li].expert_bytes += exp_est;
                    }
                }
            }
        }
    }
    ms.packed_count = 0;
    ms.exact_count = 0;
    size_t tpos = buf.find("\"tensors\":");
    if (tpos != std::string::npos) {
        size_t p = tpos;
        while ((p = buf.find("\"kind\":\"packed\"", p)) != std::string::npos) { ++ms.packed_count; p += 15; }
        p = tpos;
        while ((p = buf.find("\"kind\":\"exact\"", p)) != std::string::npos) { ++ms.exact_count; p += 14; }
    }
    ms.ok = (ms.record_count > 0);
    return ms;
}

// Compute a greedy 3-tier placement across N discrete GPUs + Host RAM.
// Priority in VRAM: (1) all dense trunk layers (attention/iHC/shared),
// (2) lm_head + vision tower + DFly2.1 drafter, (3) hot routed experts filling remaining VRAM.
// Priority in Host RAM: INT4 Engram tables + remaining cold routed experts.
inline TierPlan build_tier_plan(const ManifestSummary& ms, const std::vector<GpuBudget>& gpus,
                                uint64_t host_ram_avail_bytes, uint64_t kv_reserve_per_gpu_bytes) {
    TierPlan p;
    const size_t ng = gpus.size();
    const size_t nl = ms.layers.size();
    p.layer_gpu.assign(nl, -1);
    p.gpu_dense_used.assign(ng, 0);
    p.gpu_expert_used.assign(ng, 0);
    p.gpu_hot_experts.assign(ng, 0);
    p.host_engram_bytes = ms.engram_bytes;
    p.vision_bytes = ms.vision_bytes;
    p.drafter_bytes = ms.drafter_bytes;
    p.lm_head_bytes = ms.lm_head_bytes;

    if (ng == 0) {
        p.host_expert_bytes = ms.expert_bytes;
        return p;
    }

    std::vector<uint64_t> avail(ng, 0);
    for (size_t g = 0; g < ng; ++g) {
        avail[g] = gpus[g].usable_bytes > kv_reserve_per_gpu_bytes
                       ? (gpus[g].usable_bytes - kv_reserve_per_gpu_bytes)
                       : 0;
    }

    // Place lm_head, vision, and drafter on the last GPU (keeps GPU0 maximally free for early layers)
    auto try_place_aux = [&](uint64_t bytes, int& target_gpu) {
        if (bytes == 0) return;
        for (int g = (int) ng - 1; g >= 0; --g) {
            if (avail[(size_t) g] >= bytes) {
                avail[(size_t) g] -= bytes;
                p.gpu_dense_used[(size_t) g] += bytes;
                target_gpu = g;
                return;
            }
        }
        target_gpu = -1; // fallback to host
    };
    try_place_aux(ms.lm_head_bytes, p.lm_head_gpu);
    try_place_aux(ms.vision_bytes, p.vision_gpu);
    try_place_aux(ms.drafter_bytes, p.drafter_gpu);

    // Split dense trunk layers evenly across GPUs
    size_t g_cur = 0;
    for (size_t i = 0; i < nl; ++i) {
        const uint64_t db = ms.layers[i].dense_bytes;
        while (g_cur + 1 < ng && avail[g_cur] < db) ++g_cur;
        if (avail[g_cur] >= db) {
            avail[g_cur] -= db;
            p.gpu_dense_used[g_cur] += db;
            p.layer_gpu[i] = (int) g_cur;
            if (i == nl / 2 - 1 && g_cur + 1 < ng) ++g_cur;
        }
    }

    // Fill remaining VRAM per GPU with routed experts (~1.9 MB avg per FITQ2 expert)
    uint64_t experts_placed_vram = 0;
    for (size_t i = 0; i < nl; ++i) {
        const int g = p.layer_gpu[i];
        if (g >= 0 && ms.layers[i].expert_bytes > 0) {
            const uint64_t fit = std::min(avail[(size_t) g], ms.layers[i].expert_bytes);
            avail[(size_t) g] -= fit;
            p.gpu_expert_used[(size_t) g] += fit;
            experts_placed_vram += fit;
        }
    }
    p.host_expert_bytes = ms.expert_bytes > experts_placed_vram ? (ms.expert_bytes - experts_placed_vram) : 0;
    (void) host_ram_avail_bytes;
    return p;
}

} // namespace rdna_hy41
