#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/mnt/workspace/roa7sgh/DrivoR}"
DATA_ROOT="${DATA_ROOT:-/mnt/workspace/hru4sgh/NAVSIM/dataset}"
export TRAIN_METRIC_CACHE_PATH="${TRAIN_METRIC_CACHE_PATH:-$REPO_ROOT/dataset/train_metric_cache_navtrain}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
DATALOADER_WORKERS="${DATALOADER_WORKERS:-16}"
BATCH_SIZE="${BATCH_SIZE:-16}"
MAX_EPOCHS="${MAX_EPOCHS:-25}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-training_drivoR_Nav1_traj_long_25epochs}"
LOG_DIR="${LOG_DIR:-$REPO_ROOT/exp/logs}"

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$DATA_ROOT/maps}"
export NAVSIM_DEVKIT_ROOT="$REPO_ROOT"
export OPENSCENE_DATA_ROOT="$DATA_ROOT"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-$REPO_ROOT/exp}"
export SUBSCORE_PATH="$NAVSIM_EXP_ROOT"
export HYDRA_FULL_ERROR=1

IFS=',' read -ra GPU_ARRAY <<< "$GPU_IDS"
NUM_GPUS="${#GPU_ARRAY[@]}"
if (( NUM_GPUS > 1 )); then
  TRAINER_STRATEGY=ddp
else
  TRAINER_STRATEGY=auto
fi

mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/${EXPERIMENT_NAME}_$(date +%Y%m%d_%H%M%S)_$$.log"

echo "[INFO] GPUs: $GPU_IDS ($NUM_GPUS device(s))"
echo "[INFO] Training metric cache: $TRAIN_METRIC_CACHE_PATH"
echo "[INFO] Training outputs: $NAVSIM_EXP_ROOT"
echo "[INFO] Training LoRA adapters and other trainable modules; pretrained DINO weights stay frozen."

nohup python3 -u "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_training.py" \
  agent="${AGENT:-drivoR}" \
  experiment_name="$EXPERIMENT_NAME" \
  train_test_split=navtrain \
  cache_path=null \
  use_cache_without_dataset=false \
  trainer.params.max_epochs="$MAX_EPOCHS" \
  +trainer.params.devices="$NUM_GPUS" \
  trainer.params.strategy="$TRAINER_STRATEGY" \
  dataloader.params.prefetch_factor=1 \
  dataloader.params.batch_size="$BATCH_SIZE" \
  dataloader.params.num_workers="$DATALOADER_WORKERS" \
  agent.checkpoint_path='' \
  agent.lr_args.name=AdamW \
  agent.lr_args.base_lr="${BASE_LR:-0.0002}" \
  agent.num_gpus="$NUM_GPUS" \
  agent.progress_bar=false \
  agent.config.refiner_ls_values=0.0 \
  agent.config.image_backbone.use_lora=true \
  agent.config.image_backbone.finetune=false \
  agent.config.image_backbone.lora_rank=32 \
  agent.config.image_backbone.focus_front_cam=false \
  agent.config.one_token_per_traj=true \
  agent.config.refiner_num_heads=1 \
  agent.config.tf_d_model=256 \
  agent.config.tf_d_ffn=1024 \
  agent.config.area_pred=false \
  agent.config.agent_pred=false \
  agent.config.ref_num=4 \
  agent.loss.prev_weight=0.0 \
  agent.config.long_trajectory_additional_poses="${LONG_TRAJECTORY_ADDITIONAL_POSES:-2}" \
  seed="${SEED:-2}" \
  "$@" > "$LOG_FILE" 2>&1 < /dev/null &

TRAIN_PID=$!
echo "[INFO] Background process PID: $TRAIN_PID"
echo "[INFO] Log file: $LOG_FILE"