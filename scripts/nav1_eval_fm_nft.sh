#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$BASH_SOURCE")/.." && pwd)"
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

source_run="${FM_SOURCE_RUN:-${FM1_SOURCE_RUN:-$NAVSIM_EXP_ROOT/ke/training_drivoR_FM1_Nav1_25epochs/11.04_16.31}}"
nft_run="${NFT_RUN:-$NAVSIM_EXP_ROOT/ke/fm1_nft_k64_round100_20261112_102529}"
output="${OUTPUT_DIR:-$NAVSIM_EXP_ROOT/ke/fm1_nft_eval/navtest/$(basename "$nft_run")_$(date +%Y%m%d_%H%M%S)_$$}"
log="${LOG_FILE:-$output.log}"
IFS=',' read -r -a devices <<< "$CUDA_VISIBLE_DEVICES"
if [[ "${BASELINE_ONLY:-0}" == 1 ]]; then
  policies=(--baseline-only)
elif [[ -n "${NFT_CHECKPOINT:-}" ]]; then
  policies=(--nft-checkpoints "$NFT_CHECKPOINT")
else
  policies=(--nft-checkpoints "$nft_run/round_025.ckpt" "$nft_run/round_050.ckpt" "$nft_run/round_100.ckpt")
fi
args=("${PYTHON_BIN:-python3}" -u -m torch.distributed.run --standalone
  --nproc-per-node="${#devices[@]}" --module navsim.planning.script.run_eval_drivor_fm1_nft
  --agent-config "${AGENT_CONFIG:-$source_run/code/hydra/config.yaml}"
  --base-checkpoint "${BASE_CHECKPOINT:-$source_run/lightning_logs/version_0/checkpoints/last.ckpt}"
  "${policies[@]}"
  --data-root "$OPENSCENE_DATA_ROOT"
  --metric-cache "${METRIC_CACHE:-$OPENSCENE_DATA_ROOT/metric_cache/metric_cache_navtest}"
  --output-dir "$output" --seed "${SEED:-0}" --max-scenes "${MAX_SCENES:-0}"
  --batch-size "${SCENE_BATCH_SIZE:-4}" --reward-workers "${REWARD_WORKERS:-12}" "$@")

mkdir -p "$(dirname "$output")" "$(dirname "$log")"
if [[ "${FOREGROUND:-0}" == 1 ]]; then
  exec "${args[@]}"
fi
nohup "${args[@]}" >> "$log" 2>&1 < /dev/null &
printf 'PID=%s\nlog=%s\nsummary=%s/summary.json\n' "$!" "$log" "$output"
