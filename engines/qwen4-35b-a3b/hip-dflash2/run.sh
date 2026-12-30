#!/usr/bin/env bash
# MODE is plain, mtp, bf16 or q8. Pass --serve or --tokens FILE -n N.
set -euo pipefail
: "${TARGET:?first GGUF shard}" "${PLE:?Engram file}"
mode=${MODE:-q8}
case "$mode" in
    plain|mtp)
        : "${MAYA:?Maya checkout}"
        exe=${MAYA_BUILD:-$MAYA/build-qwen4moe}/maya-qwen4moe
        split=26,14
        args=(--drafting off)
        if [[ $mode == mtp ]]; then
            args=(--drafting on --spec-min-p 0.0)
            split=28,12
        fi
        ;;
    bf16|q8)
        : "${DRAFT:?directory with BF16 model.safetensors and config.json}"
        exe=${OUT:-out}/maya-df2
        split=26,14
        export MAYA_DFLASH_HIP=1 MAYA_DFLASH_Q8=0
        if [[ $mode == q8 ]]; then export MAYA_DFLASH_Q8=1; fi
        args=(--draft dflash2 --draft-model "$DRAFT" --spec "${SPEC:-4}")
        ;;
    *) echo "unknown MODE $mode" >&2; exit 2 ;;
esac
exec "$exe" --model "$TARGET" --ple "$PLE" --backend hip --gpus 0,1 \
    --layer-split "${SPLIT:-$split}" --kv q8 --max-context 32768 \
    --prefill-chunk 4096 --ignore-cal "$@" "${args[@]}"
