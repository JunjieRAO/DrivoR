#!/usr/bin/env bash
# Resumeable full navtest v1: official frozen deployment draw + three paired draws.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo"
train="${TRAIN_DIR:-$repo/exp/ke/fm_goal_nft_A_short050_navveto_round100_20261125_153213_756523}"
output="${EVAL_DIR:-$train/navtest_v1_paired}"
data="${OPENSCENE_DATA_ROOT:-/mnt/workspace/hru4sgh/NAVSIM/dataset}"
features="${FEATURE_CACHE_DIR:-$output/official_features}"
export OPENSCENE_DATA_ROOT="$data" NAVSIM_DEVKIT_ROOT="$repo" NAVSIM_EXP_ROOT="$repo/exp"
export NAVSIM_MAPS_ROOT="$data/maps" NUPLAN_MAPS_ROOT="$data/maps" NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export PYTHONPATH="$repo:$repo/nuplan-devkit${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${GPU_IDS:-0,1,2,3}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
IFS=, read -r -a gpus <<< "$CUDA_VISIBLE_DEVICES"
mkdir -p "$output"
exec 9>"$output/.evaluation.lock"
flock -n 9 || { echo "Evaluation already running in $output" >&2; exit 1; }
stages=( "$@" )
if (( ${#stages[@]} == 0 )); then stages=(0 25 50 100); fi
for stage in "${stages[@]}"; do
    case "$stage" in
        0) ;;
        25|50|100)
            path="$(printf '%s/round_%03d.ckpt' "$train" "$stage")"
            [[ -s "$path" ]] || { echo "Checkpoint missing: $path" >&2; exit 1; }
            ;;
        *) echo "Unknown completed checkpoint stage: $stage" >&2; exit 2 ;;
    esac
done
echo "$(date -Iseconds) stage=official_features action=prepare path=$features"
GPU_IDS="$CUDA_VISIBLE_DEVICES" bash scripts/evaluation/cache_goal_nft_navtest_features.sh "$features"
[[ -s "$features/manifest.json" && -s "$features/ready.json" ]] || {
    echo "Official feature extraction ended without a complete cache in $features" >&2
    exit 1
}
echo "$(date -Iseconds) stage=official_features action=ready path=$features"
for stage in "${stages[@]}"; do
    ckpt=()
    if (( stage != 0 )); then
        ckpt=(--checkpoint "$(printf '%s/round_%03d.ckpt' "$train" "$stage")")
    fi
    echo "$(date -Iseconds) start navtest round=$stage output=$output"
    python3 -u -m torch.distributed.run --standalone --nproc-per-node="${#gpus[@]}" \
        --module navsim.planning.script.evaluate_drivor_goal_nft_fixed \
        --round "$stage" --output-root "$output" --data-root "$data" --feature-cache "$features" \
        --batch-size "${SCENE_BATCH_SIZE:-4}" --workers "${REWARD_WORKERS:-4}" "${ckpt[@]}"
    echo "$(date -Iseconds) complete navtest round=$stage"
done
