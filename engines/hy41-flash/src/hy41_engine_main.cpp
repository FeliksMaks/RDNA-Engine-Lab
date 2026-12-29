// hy41_engine_main.cpp - Day-1 custom multi-GPU + Host RAM tiered Hy4.1-flash-FITQ2 runner/probe.
// Discovers AMD ROCm GPUs, loads our verified RDNA 3 fitq2_dequant_*.hsaco module,
// parses fitq_manifest.json, and emits a concrete 3-tier VRAM/RAM placement plan.
#include "hy41_tiered_loader.hpp"

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static uint64_t gib_to_bytes(double g) {
    return (uint64_t) (g * 1024.0 * 1024.0 * 1024.0);
}

static double to_gib(uint64_t b) {
    return (double) b / (1024.0 * 1024.0 * 1024.0);
}

int main(int argc, char** argv) {
    std::string model_dir;
    std::string hsaco_path;
    double reserve_mib = 512.0;
    double kv_gib_per_gpu = 0.75;
    double host_ram_gib = 48.0;
    int num_layers = 42;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (std::strcmp(argv[i], "--hsaco") == 0 && i + 1 < argc) hsaco_path = argv[++i];
        else if (std::strcmp(argv[i], "--reserve-mib") == 0 && i + 1 < argc) reserve_mib = std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--kv-gib") == 0 && i + 1 < argc) kv_gib_per_gpu = std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--ram-gib") == 0 && i + 1 < argc) host_ram_gib = std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--layers") == 0 && i + 1 < argc) num_layers = std::atoi(argv[++i]);
    }
    if (model_dir.empty()) {
        std::fprintf(stderr, "Usage: %s --model <fitq2-dir> [--hsaco <fitq2_dequant.hsaco>] [--layers 42] [--reserve-mib 512] [--kv-gib 0.75] [--ram-gib 48]\n", argv[0]);
        return 2;
    }

    int ndev = 0;
    hipError_t he = hipGetDeviceCount(&ndev);
    std::vector<rdna_hy41::GpuBudget> gpus;
    if (he == hipSuccess && ndev > 0) {
        for (int i = 0; i < ndev; ++i) {
            hipDeviceProp_t prop{};
            size_t free_b = 0, total_b = 0;
            hipSetDevice(i);
            hipGetDeviceProperties(&prop, i);
            hipMemGetInfo(&free_b, &total_b);
            rdna_hy41::GpuBudget gb;
            gb.id = i;
            gb.name = prop.name;
            gb.arch = prop.gcnArchName;
            gb.total_bytes = total_b;
            gb.free_bytes = free_b;
            const uint64_t rsv = (uint64_t) (reserve_mib * 1024.0 * 1024.0);
            gb.usable_bytes = free_b > rsv ? (free_b - rsv) : 0;
            gpus.push_back(gb);
            std::printf("[GPU%d] %s (%s) | free %.2f / %.2f GiB | usable %.2f GiB\n",
                        i, gb.name.c_str(), gb.arch.c_str(), to_gib(free_b), to_gib(total_b), to_gib(gb.usable_bytes));
        }
    } else {
        std::printf("[WARN] No HIP devices visible (%s); planning CPU-only fallback\n", hipGetErrorString(he));
    }

    if (!hsaco_path.empty() && !gpus.empty()) {
        hipSetDevice(0);
        hipModule_t mod = nullptr;
        hipError_t me = hipModuleLoad(&mod, hsaco_path.c_str());
        if (me == hipSuccess) {
            hipFunction_t fn = nullptr;
            hipError_t fe = hipModuleGetFunction(&fn, mod, "fitq2_gemv_f32");
            std::printf("[HSACO] Loaded %s | fitq2_gemv_f32=%s\n", hsaco_path.c_str(), fe == hipSuccess ? "OK" : hipGetErrorString(fe));
            hipModuleUnload(mod);
        } else {
            std::printf("[HSACO] Failed to load %s: %s\n", hsaco_path.c_str(), hipGetErrorString(me));
        }
    }

    auto ms = rdna_hy41::scan_manifest(model_dir, num_layers);
    if (!ms.ok) return 1;

    std::printf("\n[MANIFEST] %zu records (%zu packed, %zu exact) | total indexed %.2f GiB\n",
                ms.record_count, ms.packed_count, ms.exact_count, to_gib(ms.total_bytes));
    std::printf("  dense=%.2f GiB | experts=%.2f GiB | engram=%.2f GiB | lm_head=%.2f GiB | vision=%.2f GiB | drafter=%.2f GiB\n",
                to_gib(ms.dense_bytes), to_gib(ms.expert_bytes), to_gib(ms.engram_bytes),
                to_gib(ms.lm_head_bytes), to_gib(ms.vision_bytes), to_gib(ms.drafter_bytes));

    auto plan = rdna_hy41::build_tier_plan(ms, gpus, gib_to_bytes(host_ram_gib), gib_to_bytes(kv_gib_per_gpu));
    std::printf("\n[3-TIER PLAN]\n");
    std::printf("  aux placement: lm_head=GPU%d | vision=GPU%d | dfly2.1=GPU%d\n",
                plan.lm_head_gpu, plan.vision_gpu, plan.drafter_gpu);
    for (size_t g = 0; g < gpus.size(); ++g) {
        std::printf("  GPU%zu: dense+aux=%.2f GiB | hot_experts=%.2f GiB | total_vram=%.2f GiB\n",
                    g, to_gib(plan.gpu_dense_used[g]), to_gib(plan.gpu_expert_used[g]),
                    to_gib(plan.gpu_dense_used[g] + plan.gpu_expert_used[g]));
    }
    const uint64_t ram_need = plan.host_engram_bytes + plan.host_expert_bytes;
    std::printf("  Host RAM: engram=%.2f GiB + cold_experts=%.2f GiB = %.2f GiB (budget %.2f GiB, status=%s)\n",
                to_gib(plan.host_engram_bytes), to_gib(plan.host_expert_bytes), to_gib(ram_need), host_ram_gib,
                ram_need <= gib_to_bytes(host_ram_gib) ? "FITS" : "SPILL_TO_NVME");
    return 0;
}
