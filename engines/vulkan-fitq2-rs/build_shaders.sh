#!/usr/bin/env bash
set -euo pipefail
mkdir -p shaders/spv
G=glslangValidator
build() {
  local out="$1"; shift
  "$G" -V --target-env vulkan1.3 "$@" -o "shaders/spv/$out"
}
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
build moe_fq2p5_f32.spv  -DCODE_ID=7 -DKGROUPS=4 -DTILES_PER_BLK=1 -DUSE_DOT4=0 shaders/fitq2_moe_grouped.comp
build moe_fq2p5_dot4.spv -DCODE_ID=7 -DKGROUPS=4 -DTILES_PER_BLK=1 -DUSE_DOT4=1 shaders/fitq2_moe_grouped.comp
build moe_fq3_f32.spv    -DCODE_ID=8 -DKGROUPS=4 -DTILES_PER_BLK=4 -DUSE_DOT4=0 shaders/fitq2_moe_grouped.comp
build moe_fq3_dot4.spv   -DCODE_ID=8 -DKGROUPS=4 -DTILES_PER_BLK=4 -DUSE_DOT4=1 shaders/fitq2_moe_grouped.comp
build moe_fq3p5_f32.spv  -DCODE_ID=9 -DKGROUPS=4 -DTILES_PER_BLK=1 -DUSE_DOT4=0 shaders/fitq2_moe_grouped.comp
build moe_fq3p5_dot4.spv -DCODE_ID=9 -DKGROUPS=4 -DTILES_PER_BLK=1 -DUSE_DOT4=1 shaders/fitq2_moe_grouped.comp
build fwht128_q8.spv     shaders/fwht128_q8.comp
build rmsnorm.spv        shaders/rmsnorm.comp
build swiglu.spv         shaders/swiglu.comp
echo "Built 23 SPIR-V shaders cleanly."
