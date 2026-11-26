#!/usr/bin/env bash
# Generate the new R100 candidate bank, rank with its online heads, then pair with E5 + online.
set -euo pipefail
if (( $# != 1 )); then
    echo "Usage: bash scripts/evaluation/goal_nft_followup/run_adaptive_online_navtest.sh TRAINING_DIRECTORY" >&2
    exit 2
fi
bundle="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
repo="$(cd "$bundle/../../.." && pwd -P)"
train="$(realpath -e -- "$1")"
out="$train/navtest_v1_paired"
export PYTHONPATH="$repo:$repo/nuplan-devkit${PYTHONPATH:+:$PYTHONPATH}"
export EVAL_CONTRACT="$bundle/adaptive20_online.json"
unset PREVIOUS_EVAL_DIR
export GPU_IDS="${GPU_IDS:-0,1,2,3}" ROUND=100 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
bash "$bundle/run_navtest.sh" "$train/round_100.ckpt" "$out"
python3 -u "$bundle/compare_adaptive_to_e5_online.py" "$out"
