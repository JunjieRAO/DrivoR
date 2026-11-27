#!/usr/bin/env bash
set -euo pipefail
if (( $# < 1 || $# > 2 )); then
    echo "Usage: bash run_navtest_multigoal.sh TRAIN_DIR [OUTPUT_DIR] (WINNER_HEADS=/path/to/scorer_round_100.pt is optional)" >&2
    exit 2
fi
bundle=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd "$bundle/../../.." && pwd -P)
train=$(realpath -e -- "$1")
round=${ROUND:-100}
limit=${DIAGNOSTIC_SCENES:-0}
default=$train/navtest_v1_multigoal_vs_e10
if (( limit )); then default=$train/navtest_multigoal_diag_r${round}_n$limit; fi
out=$(realpath -m -- "${2:-$default}")
cd "$repo"
export PYTHONPATH="$repo:$repo/nuplan-devkit${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export NAVSIM_DEVKIT_ROOT="$repo" NAVSIM_EXP_ROOT=/mnt/workspace/roa7sgh/DrivoR/exp
export OPENSCENE_DATA_ROOT=/mnt/workspace/hru4sgh/NAVSIM/dataset
export NUPLAN_MAPS_ROOT="$OPENSCENE_DATA_ROOT/maps" NAVSIM_MAPS_ROOT="$OPENSCENE_DATA_ROOT/maps" NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=${GPU_IDS:-0,1,2,3}
IFS=, read -r -a devices <<< "$CUDA_VISIBLE_DEVICES"
if (( !limit && ${#devices[@]} != 4 )); then echo "Full navtest requires four GPUs" >&2; exit 2; fi
mkdir -p "$out"
exec 9>"$out/.evaluation.lock"
flock -n 9 || { echo "Evaluation already running in $out" >&2; exit 1; }
extra=()
if [[ -n "${WINNER_HEADS:-}" ]]; then extra+=(--winner-heads "$(realpath -e -- "$WINNER_HEADS")"); fi
python3 -u -m torch.distributed.run --standalone --nproc-per-node="${#devices[@]}" \
    "$bundle/evaluate_multigoal.py" --train "$train" --output "$out" --round "$round" \
    --diagnostic-scenes "$limit" --reward-workers "${REWARD_WORKERS:-3}" "${extra[@]}"
python3 -u "$bundle/summarize_multigoal.py" --output "$out"
