#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo"
if (( $# < 1 )); then
    echo "Usage: bash scripts/evaluation/cache_goal_nft_navtest_features.sh CACHE_ROOT [--only-shards rank_000/batch_000000 ...]" >&2
    exit 2
fi
out="$1"
shift
mkdir -p "$out"
exec 9>"$out/.feature_writer.lock"
flock -n 9 || { echo "Feature cache preparation is already running in $out" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="${GPU_IDS:-0,1,2,3}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-/mnt/workspace/hru4sgh/NAVSIM/dataset}"
export NAVSIM_DEVKIT_ROOT="$repo" NAVSIM_EXP_ROOT="$repo/exp"
export NUPLAN_MAPS_ROOT="$OPENSCENE_DATA_ROOT/maps" NAVSIM_MAPS_ROOT="$OPENSCENE_DATA_ROOT/maps"
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export PYTHONPATH="$repo:$repo/nuplan-devkit${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
IFS=, read -r -a gpus <<< "$CUDA_VISIBLE_DEVICES"
exec python3 -u -m torch.distributed.run --standalone --nproc-per-node="${#gpus[@]}" \
    --module navsim.planning.script.cache_goal_nft_navtest_features --output "$out" \
    --data-root "$OPENSCENE_DATA_ROOT" "$@"
