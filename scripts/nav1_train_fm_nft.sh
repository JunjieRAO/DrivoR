#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
export NAVSIM_DEVKIT_ROOT="$repo_root"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-$repo_root/exp}"
export OPENSCENE_DATA_ROOT="${DATA_ROOT:-/mnt/workspace/hru4sgh/NAVSIM/dataset}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$OPENSCENE_DATA_ROOT/maps}"
export CUDA_VISIBLE_DEVICES="${GPU_IDS:-0,1,2,3}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export PYTHONFAULTHANDLER="${PYTHONFAULTHANDLER:-1}"

# E10 uses the E5 generator objective and adapts the native scorer on deployment draws.
preset=e10
case "${1:-}" in
  e10|e10_fm4_rank|goal_a|fm1) preset="$1"; shift ;;
esac
if [[ "$preset" == e10 || "$preset" == e10_fm4_rank ]]; then
  export PYTHONPATH="$repo_root/nuplan-devkit${PYTHONPATH:+:$PYTHONPATH}"
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  run_name=fm_goal_nft_e5_online_scorer_ema095
  sampling=(--rescue-fork-step 7)
  if [[ "$preset" == e10_fm4_rank ]]; then
    run_name=fm_goal_nft_fm4_fork3_full_scorer_component_rank
    sampling=(--sampling-steps 4 --rescue-fork-step 3 --full-scorer-component-rank)
  fi
  export OUTPUT_DIR="${OUTPUT_DIR:-$NAVSIM_EXP_ROOT/ke/${run_name}_round100_$(date +%Y%m%d_%H%M%S)_$$}"
  set -- --winner-replay-weight 0.10 --rescue-draws 12 --rescue-strategy random \
    "${sampling[@]}" --online-scorer "$@"
fi
export PYTHONPATH="$repo_root:${PYTHONPATH:-}"

IFS=',' read -r -a devices <<< "$CUDA_VISIBLE_DEVICES"
if [[ "$preset" != fm1 ]]; then
  source_run="${FM_GOAL_SOURCE_RUN:-$NAVSIM_EXP_ROOT/ke/training_drivoR_FM_Goal_Nav1_25epochs/11.23_13.45}"
  checkpoint="${BASE_CHECKPOINT:-$source_run/lightning_logs/version_0/checkpoints/last.ckpt}"
  config="${AGENT_CONFIG:-$source_run/code/hydra/config.yaml}"
  metric_cache="${METRIC_CACHE:-$OPENSCENE_DATA_ROOT/metric_cache/metric_cache_navtrain}"
  pool_dir="${GOAL_POOL_DIR:-$source_run/nft_a_navtrain_pools_v1}"
  output="${OUTPUT_DIR:-$NAVSIM_EXP_ROOT/ke/fm_goal_nft_A_$(date +%Y%m%d_%H%M%S)_$$}"
  py="${PYTHON_BIN:-python3}"
  torchrun=("$py" -u -m torch.distributed.run --standalone --nproc-per-node="${#devices[@]}" --module)
  common=(--agent-config "$config" --base-checkpoint "$checkpoint"
          --data-root "$OPENSCENE_DATA_ROOT" --metric-cache "$metric_cache")
  prep=navsim.planning.script.prepare_drivor_goal_nft_pools
  printf 'Goal NFT source: %s\nNavtrain pools: %s\nNFT output: %s\nGPU IDs: %s\n' \
    "$checkpoint" "$pool_dir" "$output" "$CUDA_VISIBLE_DEVICES"
  mkdir -p "$pool_dir"
  (
    flock -x 9
    "$py" -u -m "$prep" index "${common[@]}" --output "$pool_dir"
    if [[ ! -s "$pool_dir/pools.csv" ]]; then
      "${torchrun[@]}" "$prep" screen "${common[@]}" --output "$pool_dir" \
        --batch-size "${POOL_BATCH_SIZE:-4}" --reward-workers "${POOL_REWARD_WORKERS:-2}"
      "$py" -u -m "$prep" merge "${common[@]}" --output "$pool_dir"
    fi
  ) 9>"$pool_dir/prepare.lock"
  exec "${torchrun[@]}" navsim.planning.script.run_training_drivor_goal_nft \
    "${common[@]}" --pools "$pool_dir/pools.csv" --output-dir "$output" \
    --seed 0 --rollout-batch-size 2 --minibatch-size 32 --reward-workers 2 \
    --lr 1e-5 --beta 1 --ema-decay 0.9 "$@"
fi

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
