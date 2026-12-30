#!/usr/bin/env bash
# Run from a fresh results directory using absolute model and prompt paths.
set -euo pipefail
: "${CITRI:?set CITRI}" "${TARGET:?set TARGET}" "${DRAFT:?set DRAFT}" "${PROMPT:?set PROMPT}"
here=$(cd "$(dirname "$0")" && pwd)
results=$PWD
cd "$CITRI/build/engine"
export OMP_THREAD_LIMIT=4 OMP_NUM_THREADS=4 CITRI_ATTN_SPLIT=16 CACHE_MIB=4096
ruby_cmd=(ruby --disable-gems -Ilib -I../core -I../deps/lib)
for mode in 0 1; do
    CITRI_PROFILE_VERIFY_WIDTH=8 CITRI_PROFILE_WEIGHTS=1 CITRI_LAB_IQ4=$mode \
        "${ruby_cmd[@]}" "$here/replay.rb" "$TARGET" "$PROMPT" > "$results/verify-$mode.log"
    grep '^width ' "$results/verify-$mode.log"
    [[ $(grep -c '^check ' "$results/verify-$mode.log") == 29 ]]
done
diff -u <(grep '^check ' "$results/verify-0.log") <(grep '^check ' "$results/verify-1.log")
export LAB_TRACE="$results/width" LAB_FIXED=0 LAB_LONG=0
LAB_MODE=record CITRI_LAB_IQ4=0 "${ruby_cmd[@]}" "$here/generate.rb" "$TARGET" "$DRAFT" > "$results/record.log"
for mode in 0 1; do
    LAB_MODE=replay CITRI_LAB_IQ4=$mode "${ruby_cmd[@]}" "$here/generate.rb" "$TARGET" "$DRAFT" > "$results/gen-$mode.log"
    grep '^decode ' "$results/gen-$mode.log"
done
diff -u <(awk '/^decode /{print $2,$3,$4,$6}' "$results/gen-0.log") \
        <(awk '/^decode /{print $2,$3,$4,$6}' "$results/gen-1.log")
