#!/usr/bin/env bash
# Run against a private copy of the previously tuned Citri tree.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "${CITRI:-$here/../citri}/build/engine"
graph=lib/citri/engine/qwen4/rx7900xtx/graph.rb
if grep -q CITRI_Q8_ROWS "$graph"; then
  echo 'Use a clean copy of the tuned Citri tree for the release patch.' >&2
  exit 1
fi
for tile in {2..8}; do
  spv="build/iq4_pairs_$tile.spv"
  ws="build/workspace/iq4_pairs_$tile.spv"
  glslc --target-env=vulkan1.3 -O -DTILE=$tile "$here/iq4_tile.comp" -o "$spv"
  spirv-val --target-env vulkan1.3 "$spv"
  ruby --disable-gems ext/citri/engine/qwen4/rx7900xtx/workspace-shader.rb "$spv" "$ws"
  spirv-val --target-env vulkan1.3 "$ws"
done
if ! grep -q CITRI_LAB_IQ4 "$graph"; then
  patch --batch --forward -p1 --fuzz=0 < "$here/iq4.patch"
fi
ruby -c "$graph"
sha256sum build/workspace/iq4_pairs_*.spv
