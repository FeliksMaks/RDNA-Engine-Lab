#!/usr/bin/env bash
set -euo pipefail
export HIP_VISIBLE_DEVICES=0,1 ROCR_VISIBLE_DEVICES=0,1 DS4_IQ1S_RDNA3=1 DS4_IQ1S_RDNA3_NE6=1 DS4_IQ_PERSIST=1
for d in 0 1; do
  for p in ref 2 4 8 0; do
    x=24
    if [[ $p == ref ]]; then x=0; fi
    DS4_X=$x DS4_POOL=$p ./poolbench $d pbuf > "p$d-$p.txt"
    if [[ $p == ref ]]; then cp pbuf pref; else cmp pref pbuf; fi
  done
  paste p$d-ref.txt p$d-2.txt p$d-4.txt p$d-8.txt p$d-0.txt | awk '{print $1,$2,$3,$4,$9,$14,$19,$24}'
done
