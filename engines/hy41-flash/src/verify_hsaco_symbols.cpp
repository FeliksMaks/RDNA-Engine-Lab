// verify_hsaco_symbols.cpp - Verifies ALL 12 exported FITQ 2.0 RDNA 3 kernel symbols load cleanly
// inside both fitq2_dequant_gfx1100.hsaco and fitq2_dequant_gfx1101.hsaco on live GPUs!
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    const char* hsaco = (argc > 1) ? argv[1] : "fitq2_dequant_gfx1100.hsaco";
    const char* syms[] = {
        "fitq2_rotate_act_b128_f32",
        "fitq2_dequant_matrix_f32",
        "fitq2_gemv_f32",
        "fitq2_engram_int4_lookup_f32",
        "fitq2_gemv_fq4_row_f32",
        "fitq2_gemv_fq6_row_f32",
        "fitq2_gemv_fq4_row_sudot4",
        "fitq2_gemv_fq6_row_sudot4",
        "fitq2_gemv_fq5_row_f32",
        "fitq2_moe_grouped_fq2p5_sudot4",
        "fitq2_moe_grouped_fq3_sudot4",
        "fitq2_moe_grouped_fq3p5_sudot4",
    };
    if (hipSetDevice(0) != hipSuccess) return 1;
    hipDeviceProp_t p{};
    if (hipGetDeviceProperties(&p, 0) != hipSuccess) return 1;
    hipModule_t mod = nullptr;
    if (hipModuleLoad(&mod, hsaco) != hipSuccess) {
        std::fprintf(stderr, "Failed loading %s on %s\n", hsaco, p.gcnArchName);
        return 1;
    }
    int ok = 0, total = sizeof(syms) / sizeof(syms[0]);
    for (int i = 0; i < total; ++i) {
        hipFunction_t fn = nullptr;
        hipError_t e = hipModuleGetFunction(&fn, mod, syms[i]);
        std::printf("  [%s] %s (%s)\n", e == hipSuccess ? "OK" : "MISSING", syms[i], p.gcnArchName);
        if (e == hipSuccess) ++ok;
    }
    if (hipModuleUnload(mod) != hipSuccess) return 1;
    std::printf("[SUMMARY] %s on %s: %d/%d kernel symbols PASS\n", hsaco, p.gcnArchName, ok, total);
    return (ok == total) ? 0 : 1;
}
