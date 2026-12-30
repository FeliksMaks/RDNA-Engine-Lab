#!/usr/bin/env bash
# Build the isolated Linux CLI against a prebuilt Maya Qwen4-only HIP tree.
set -euo pipefail
: "${MAYA:?set MAYA to Project Maya source}" "${WARPGRID:?set WARPGRID to WarpGrid source}"
here=$(cd "$(dirname "$0")" && pwd)
build=${MAYA_BUILD:-$MAYA/build-qwen4moe}
rocm=${ROCM_PATH:-/opt/rocm}
out=${OUT:-out}
mkdir -p "$out"
src=$MAYA/src/qwen4moe
wg=$WARPGRID/src
flags=(-O3 -march=znver5 -I"$src" -I"$build/q4_gen" -I"$src/gpu" -I"$rocm/include" -DQ4_WITH_HIP=1 -D__HIP_PLATFORM_AMD__=1)
hip=("$rocm/bin/hipcc" --offload-arch=gfx1100 --offload-arch=gfx1101 -std=c++20 -I"$wg" -DWARPGRID_ROCM -DHIPBLAS_V2 -DWARPGRID_USE_IO_URING)
python3 "$here/adapt.py" "$src" "$out"
if [[ ! -e $out/forward.o || $out/q4_dev_forward.cpp -nt $out/forward.o || ${REBUILD:-0} == 1 ]]; then
    g++ -std=c++17 "${flags[@]}" -ffp-contract=off -c "$out/q4_dev_forward.cpp" -o "$out/forward.o"
fi
for unit in engine kernels; do
    if [[ ! -e $out/$unit.o || $wg/dflash2/rocm/$unit.hip -nt $out/$unit.o || ${REBUILD:-0} == 1 ]]; then
        "${hip[@]}" "${flags[@]}" -c "$wg/dflash2/rocm/$unit.hip" -o "$out/$unit.o"
    fi
done
if [[ ! -e $out/serve.o || $out/q4_serve.cpp -nt $out/serve.o || $out/q4_serve.h -nt $out/serve.o || ${REBUILD:-0} == 1 ]]; then
    g++ -std=c++17 "${flags[@]}" -ffp-contract=off -c "$out/q4_serve.cpp" -o "$out/serve.o"
fi
if [[ ! -e $out/main.o || $out/q4_serve.h -nt $out/main.o || $out/q4_main.cpp -nt $out/main.o || ${REBUILD:-0} == 1 ]]; then
    g++ -std=c++17 "${flags[@]}" -DUSE_PROF_API=1 -c "$out/q4_main.cpp" -o "$out/main.o"
fi
"${hip[@]}" "${flags[@]}" -c "$here/bridge.hip" -o "$out/bridge.o"
"${hip[@]}" "$out"/{main,serve,forward,bridge,engine,kernels}.o "$build"/libq4_{gpu,core}.a -L"$rocm/lib" -Wl,-rpath,"$rocm/lib" -lhipblas -lhipblaslt -luring -ldl -lpthread -o "$out/maya-df2"
