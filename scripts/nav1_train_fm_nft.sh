#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
export NAVSIM_DEVKIT_ROOT="$repo_root"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-$repo_root/exp}"
export OPENSCENE_DATA_ROOT="${DATA_ROOT:-/mnt/workspace/hru4sgh/NAVSIM/dataset}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$OPENSCENE_DATA_ROOT/maps}"
export PYTHONPATH="$repo_root:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${GPU_IDS:-0,1,2,3}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

IFS=',' read -r -a devices <<< "$CUDA_VISIBLE_DEVICES"
source_run="${FM_SOURCE_RUN:-${FM1_SOURCE_RUN:-$NAVSIM_EXP_ROOT/ke/training_drivoR_FM1_Nav1_25epochs/11.04_16.31}}"
checkpoint="${BASE_CHECKPOINT:-$source_run/lightning_logs/version_0/checkpoints/last.ckpt}"
config="${AGENT_CONFIG:-$source_run/code/hydra/config.yaml}"
metric_cache="${METRIC_CACHE:-$OPENSCENE_DATA_ROOT/metric_cache/metric_cache_navtrain}"
output="${OUTPUT_DIR:-$NAVSIM_EXP_ROOT/ke/fm1_nft_$(date +%Y%m%d_%H%M%S)_$$}"
printf 'FM1 source: %s\nNFT output: %s\nGPU IDs: %s\n' "$checkpoint" "$output" "$CUDA_VISIBLE_DEVICES"

exec "${PYTHON_BIN:-python3}" -u -m torch.distributed.run --standalone \
  --nproc-per-node="${#devices[@]}" --module navsim.planning.script.run_training_drivor_fm1_nft \
  --base-checkpoint "$checkpoint" --agent-config "$config" \
  --data-root "$OPENSCENE_DATA_ROOT" --metric-cache "$metric_cache" --output-dir "$output" \
  --seed 0 \
  --scenes-per-round 128 --num-candidates 64 --rollout-batch-size 2 \
  --minibatch-size 32 --reward-workers 2 --lr 1e-5 --beta 1 --ema-decay 0.9 \
  --std-factor 2 --scale-floor 0.05 --max-grad-norm 1 "$@"
