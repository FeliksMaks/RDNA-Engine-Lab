#!/usr/bin/env bash
set -euo pipefail
mkdir -p shaders/spv
G=glslangValidator
build() {
  local out="$1"; shift
  "$G" -V --target-env vulkan1.3 "$@" -o "shaders/spv/$out"
}
# Decode / GEMV (M=1)
build fq2p5_f32.spv    -DCODE_ID=7  -DKGROUPS=8  -DTILES_PER_BLK=1 -DUSE_DOT4=0 -DUNROLL=1 shaders/fitq2_row_v2.comp
build fq2p5_dot4.spv   -DCODE_ID=7  -DKGROUPS=8  -DTILES_PER_BLK=1 -DUSE_DOT4=1 -DUNROLL=1 shaders/fitq2_row_v2.comp
build fq3_f32.spv      -DCODE_ID=8  -DKGROUPS=8  -DTILES_PER_BLK=1 -DUSE_DOT4=0 -DUNROLL=1 shaders/fitq2_row_v2.comp
build fq3_dot4.spv     -DCODE_ID=8  -DKGROUPS=8  -DTILES_PER_BLK=1 -DUSE_DOT4=1 -DUNROLL=1 shaders/fitq2_row_v2.comp
build fq3p5_f32.spv    -DCODE_ID=9  -DKGROUPS=8  -DTILES_PER_BLK=1 -DUSE_DOT4=0 -DUNROLL=1 shaders/fitq2_row_v2.comp
build fq3p5_dot4.spv   -DCODE_ID=9  -DKGROUPS=8  -DTILES_PER_BLK=1 -DUSE_DOT4=1 -DUNROLL=1 shaders/fitq2_row_v2.comp
build fq4_f32.spv      -DCODE_ID=10 -DKGROUPS=16 -DTILES_PER_BLK=1 -DUSE_DOT4=0 -DUNROLL=1 shaders/fitq2_row_v2.comp
build fq4_dot4.spv     -DCODE_ID=10 -DKGROUPS=16 -DTILES_PER_BLK=1 -DUSE_DOT4=1 -DUNROLL=1 shaders/fitq2_row_v2.comp
build fq4_dot4_u2.spv  -DCODE_ID=10 -DKGROUPS=16 -DTILES_PER_BLK=1 -DUSE_DOT4=1 -DUNROLL=2 shaders/fitq2_row_v2.comp
build fq5_f32.spv      -DCODE_ID=12 -DKGROUPS=16 -DTILES_PER_BLK=1 -DUSE_DOT4=0 -DUNROLL=1 shaders/fitq2_row_v2.comp
build fq5_dot4.spv     -DCODE_ID=12 -DKGROUPS=16 -DTILES_PER_BLK=1 -DUSE_DOT4=1 -DUNROLL=1 shaders/fitq2_row_v2.comp
build fq6_f32.spv      -DCODE_ID=14 -DKGROUPS=4  -DTILES_PER_BLK=4 -DUSE_DOT4=0 -DUNROLL=1 shaders/fitq2_row_v2.comp
build fq6_dot4.spv     -DCODE_ID=14 -DKGROUPS=4  -DTILES_PER_BLK=4 -DUSE_DOT4=1 -DUNROLL=1 shaders/fitq2_row_v2.comp
build fq6_dot4_u2.spv  -DCODE_ID=14 -DKGROUPS=4  -DTILES_PER_BLK=4 -DUSE_DOT4=1 -DUNROLL=2 shaders/fitq2_row_v2.comp
build fq6_dot4_tpb2.spv -DCODE_ID=14 -DKGROUPS=8 -DTILES_PER_BLK=2 -DUSE_DOT4=1 -DUNROLL=1 shaders/fitq2_row_v2.comp
build fq6_dot4_tpb2_u2.spv -DCODE_ID=14 -DKGROUPS=8 -DTILES_PER_BLK=2 -DUSE_DOT4=1 -DUNROLL=2 shaders/fitq2_row_v2.comp
# Additional FITQ 2.0 codes (Ling-3.3-flash coverage: fq0p5..fq2, fq4p5, fq5p5)
# Per-code optimal KGROUPS (sliding-window row4 + branchless get_k0/get_k1)
for c in 0 1 2 6; do
  build c${c}_dot4.spv     -DCODE_ID=$c -DKGROUPS=8 -DTILES_PER_BLK=1 -DUSE_DOT4=1 -DUNROLL=1 shaders/fitq2_row_v2.comp
  build i8_w4m2n8_c${c}.spv -DCODE_ID=$c -DWAVES_M=4 -DMT=2 -DNT=8 shaders/fitq2_prefill_wmma_int8.comp
  build i8_w4m2n4_c${c}.spv -DCODE_ID=$c -DWAVES_M=4 -DMT=2 -DNT=4 shaders/fitq2_prefill_wmma_int8.comp
done
for c in 3 4 5; do
  build c${c}_dot4.spv     -DCODE_ID=$c -DKGROUPS=8 -DTILES_PER_BLK=1 -DUSE_DOT4=1 -DUNROLL=1 shaders/fitq2_row_v2.comp
  build i8_w4m2n8_c${c}.spv -DCODE_ID=$c -DWAVES_M=4 -DMT=2 -DNT=8 shaders/fitq2_prefill_wmma_i8_v2.comp
  build i8_w4m2n4_c${c}.spv -DCODE_ID=$c -DWAVES_M=4 -DMT=2 -DNT=4 shaders/fitq2_prefill_wmma_i8_v2.comp
done
for c in 11 13; do
  build c${c}_dot4.spv     -DCODE_ID=$c -DKGROUPS=16 -DTILES_PER_BLK=1 -DUSE_DOT4=1 -DUNROLL=1 shaders/fitq2_row_v2.comp
  build i8_w4m2n8_c${c}.spv -DCODE_ID=$c -DWAVES_M=4 -DMT=2 -DNT=8 shaders/fitq2_prefill_wmma_int8.comp
  build i8_w4m2n4_c${c}.spv -DCODE_ID=$c -DWAVES_M=4 -DMT=2 -DNT=4 shaders/fitq2_prefill_wmma_int8.comp
done
# Grouped MoE k=8 (BDA, single dispatch — Hy4.1 + Ling-3.3-flash codes 1..9)
# Codes 3,4,5 (Hy4.1 routed experts fq1p25/fq1p5/fq1p75) use zero-LDS Wave32/64 subgroupShuffle + UNROLL=2 MLP
for c in 1 2 6; do
  build moe_c${c}_dot4.spv   -DCODE_ID=$c -DKGROUPS=2 -DTILES_PER_BLK=1 -DUSE_DOT4=1 shaders/fitq2_moe_grouped.comp
done
for c in 3 4 5; do
  build moe_c${c}_dot4.spv    -DCODE_ID=$c -DKGROUPS=1 -DTILES_PER_BLK=4 -DUNROLL=2 shaders/fitq2_moe_v3_shfl.comp
  build moe_c${c}_t8_dot4.spv -DCODE_ID=$c -DKGROUPS=1 -DTILES_PER_BLK=8 -DUNROLL=2 shaders/fitq2_moe_v3_shfl.comp
done
build moe_fq2p5_f32.spv  -DCODE_ID=7 -DKGROUPS=4 -DTILES_PER_BLK=1 -DUSE_DOT4=0 shaders/fitq2_moe_grouped.comp
build moe_fq2p5_dot4.spv -DCODE_ID=7 -DKGROUPS=4 -DTILES_PER_BLK=1 -DUSE_DOT4=1 shaders/fitq2_moe_grouped.comp
build moe_fq3_f32.spv    -DCODE_ID=8 -DKGROUPS=4 -DTILES_PER_BLK=4 -DUSE_DOT4=0 shaders/fitq2_moe_grouped.comp
build moe_fq3_dot4.spv   -DCODE_ID=8 -DKGROUPS=4 -DTILES_PER_BLK=4 -DUSE_DOT4=1 shaders/fitq2_moe_grouped.comp
build moe_fq3p5_f32.spv  -DCODE_ID=9 -DKGROUPS=4 -DTILES_PER_BLK=1 -DUSE_DOT4=0 shaders/fitq2_moe_grouped.comp
build moe_fq3p5_dot4.spv -DCODE_ID=9 -DKGROUPS=4 -DTILES_PER_BLK=1 -DUSE_DOT4=1 shaders/fitq2_moe_grouped.comp
# Helper ops
build fwht128_q8.spv     shaders/fwht128_q8.comp
build rmsnorm.spv        shaders/rmsnorm.comp
build swiglu.spv         shaders/swiglu.comp
# Prefill GEMM: DOT4 (BM=8,16) + FP16 WMMA v2 (w4m1n12k1p0) + INT8 WMMA (w4m2n8 & w4m2n4)
for c in 7 8 9 10 12 14; do
  build pf_c${c}_m8_dot4.spv  -DCODE_ID=$c -DBM=8  -DUSE_DOT4=1 shaders/fitq2_prefill_gemm.comp
  build pf_c${c}_m16_dot4.spv -DCODE_ID=$c -DBM=16 -DUSE_DOT4=1 shaders/fitq2_prefill_gemm.comp
  build pf_wmma_c${c}.spv     -DCODE_ID=$c -DWAVES_M=4 -DMT=1 -DNT=12 -DTK_STEP=1 -DSW_PAD=0 shaders/fitq2_prefill_wmma_v2.comp
  build i8_w4m2n8_c${c}.spv   -DCODE_ID=$c -DWAVES_M=4 -DMT=2 -DNT=8 shaders/fitq2_prefill_wmma_int8.comp
  build i8_w4m2n4_c${c}.spv   -DCODE_ID=$c -DWAVES_M=4 -DMT=2 -DNT=4 shaders/fitq2_prefill_wmma_int8.comp
done
echo "Built 53 SPIR-V shaders cleanly (decode + MoE + helpers + DOT4/FP16-WMMA/INT8-WMMA prefill)."
