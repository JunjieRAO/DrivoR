#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/mnt/workspace/roa7sgh/DrivoR}"
export CHECKPOINT_PATH="${CHECKPOINT_PATH:-/mnt/workspace/roa7sgh/DrivoR/exp/ke/training_drivoR_Nav1_traj_long_25epochs/10.29_18.49/lightning_logs/version_0/checkpoints/last.ckpt}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-}"
export METRIC_CACHE_PATH="${METRIC_CACHE_PATH:-/mnt/workspace/hru4sgh/NAVSIM/dataset/metric_cache/metric_cache_navtest}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
GPU_BATCH_SIZE="${GPU_BATCH_SIZE:-16}"
DATALOADER_WORKERS="${DATALOADER_WORKERS:-8}"
SCORING_WORKERS="${SCORING_WORKERS:-72}"
LOG_DIR="${LOG_DIR:-$REPO_ROOT/exp/logs}"

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export NUPLAN_MAPS_ROOT=/mnt/workspace/hru4sgh/NAVSIM/dataset/maps
export NAVSIM_DEVKIT_ROOT="$REPO_ROOT"
export OPENSCENE_DATA_ROOT=/mnt/workspace/hru4sgh/NAVSIM/dataset
export NAVSIM_EXP_ROOT="$REPO_ROOT/exp"
export SUBSCORE_PATH="$NAVSIM_EXP_ROOT"

if [[ ! -d "$METRIC_CACHE_PATH/metadata" ]]; then
  echo "[ERROR] Evaluation metric cache metadata not found: $METRIC_CACHE_PATH/metadata" >&2
  exit 1
fi

EVAL_OUTPUT_ARGS=()
if [[ -z "$EXPERIMENT_NAME" ]]; then
  if [[ "$CHECKPOINT_PATH" != /* ]]; then
    CHECKPOINT_PATH="$REPO_ROOT/$CHECKPOINT_PATH"
  fi
  if [[ "$CHECKPOINT_PATH" != */lightning_logs/* ]]; then
    echo "[ERROR] Checkpoint path must contain /lightning_logs/ when EXPERIMENT_NAME is unset: $CHECKPOINT_PATH" >&2
    exit 1
  fi
  export SUBSCORE_PATH="${CHECKPOINT_PATH%/lightning_logs/*}/nav1_eval"
  EVAL_OUTPUT_ARGS=('output_dir=${oc.env:SUBSCORE_PATH}')
fi

mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/${EXPERIMENT_NAME:-nav1_eval}_$(date +%Y%m%d_%H%M%S)_$$.log"

nohup python3 -u "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score_multi_gpu.py" \
  worker.threads_per_node="$SCORING_WORKERS" \
  train_test_split=navtest \
  agent="${AGENT:-drivoR}" \
  'agent.checkpoint_path=${oc.env:CHECKPOINT_PATH}' \
  'experiment_name=${oc.env:EXPERIMENT_NAME}' \
  +evaluate_all_proposals=true \
  +trainer.params.devices=4 \
  trainer.params.strategy=ddp \
  dataloader.params.batch_size="$GPU_BATCH_SIZE" \
  dataloader.params.num_workers="$DATALOADER_WORKERS" \
  'metric_cache_path=${oc.env:METRIC_CACHE_PATH}' \
  agent.config.proposal_num=64 \
  agent.config.refiner_ls_values=0.0 \
  agent.config.image_backbone.focus_front_cam=false \
  agent.config.one_token_per_traj=true \
  agent.config.refiner_num_heads=1 \
  agent.config.tf_d_model=256 \
  agent.config.tf_d_ffn=1024 \
  agent.config.area_pred=false \
  agent.config.agent_pred=false \
  agent.config.ref_num=4 \
  agent.config.noc=1 \
  agent.config.dac=1 \
  agent.config.ddc=0.0 \
  agent.config.ttc=5 \
  agent.config.ep=5 \
  agent.config.comfort=2 \
  "${EVAL_OUTPUT_ARGS[@]}" \
  "$@" > "$LOG_FILE" 2>&1 < /dev/null &

EVAL_PID=$!
echo "[INFO] Background process PID: $EVAL_PID"
echo "[INFO] Log file: $LOG_FILE"