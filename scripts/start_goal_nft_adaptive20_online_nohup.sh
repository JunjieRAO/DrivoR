#!/usr/bin/env bash
# Launch 100 rounds of adaptive goal rescue and online scorer training on four GPUs.
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$repo_root"
export GPU_IDS="${GPU_IDS:-0,1,2,3}"
IFS=',' read -r -a cards <<< "$GPU_IDS"
if [[ ${#cards[@]} != 4 ]]; then echo 'Expected four CUDA device IDs' >&2; exit 2; fi
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-/mnt/workspace/roa7sgh/DrivoR/exp}"
export DATA_ROOT="${DATA_ROOT:-/mnt/workspace/hru4sgh/NAVSIM/dataset}"
export PYTHONPATH="$repo_root:$repo_root/nuplan-devkit${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export FM_GOAL_SOURCE_RUN="$NAVSIM_EXP_ROOT/ke/training_drivoR_FM_Goal_Nav1_25epochs/11.23_13.45"
export BASE_CHECKPOINT="$FM_GOAL_SOURCE_RUN/lightning_logs/version_0/checkpoints/last.ckpt"
export AGENT_CONFIG="$FM_GOAL_SOURCE_RUN/code/hydra/config.yaml"
export GOAL_POOL_DIR="$FM_GOAL_SOURCE_RUN/nft_a_navtrain_pools_v1"
export METRIC_CACHE="$DATA_ROOT/metric_cache/metric_cache_navtrain"
run_id="fm_goal_nft_adaptive20_online_scorer_round100_$(date +%Y%m%d_%H%M%S)_$$"
export OUTPUT_DIR="$(realpath -m "${OUTPUT_DIR:-$NAVSIM_EXP_ROOT/ke/$run_id}")"
if [[ -e "$OUTPUT_DIR" ]]; then echo "Use a new output path: $OUTPUT_DIR" >&2; exit 2; fi
log="$NAVSIM_EXP_ROOT/logs/$(basename "$OUTPUT_DIR").log"
mkdir -p "$NAVSIM_EXP_ROOT/logs" "$(dirname "$OUTPUT_DIR")"
nohup bash scripts/nav1_train_fm_nft.sh goal_a --rounds 100 --save-rounds 25 50 100 \
  --winner-replay-weight 0.10 --rescue-strategy adaptive --rescue-draws 20 --rescue-fork-step 7 \
  --online-scorer > "$log" 2>&1 < /dev/null &
printf 'PID=%s\nTraining directory=%s\nLog=%s\n' "$!" "$OUTPUT_DIR" "$log"
