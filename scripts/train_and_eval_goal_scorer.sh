#!/usr/bin/env bash
# Train only the native scorer output heads on the frozen E4 generator, then evaluate R100.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$repo"
export NAVSIM_DEVKIT_ROOT="$repo"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-$repo/exp}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-/mnt/workspace/hru4sgh/NAVSIM/dataset}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$OPENSCENE_DATA_ROOT/maps}"
export PYTHONPATH="$repo:$repo/nuplan-devkit${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export GPU_IDS="${GPU_IDS:-0,1,2,3}"
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
IFS=, read -r -a devices <<< "$GPU_IDS"
source_run="$NAVSIM_EXP_ROOT/ke/training_drivoR_FM_Goal_Nav1_25epochs/11.23_13.45"
e4="$NAVSIM_EXP_ROOT/ke/fm_goal_nft_winner10_planning12_fork7_round100_20261126_051656"
training="${OUTPUT_DIR:-$NAVSIM_EXP_ROOT/ke/fm_goal_scorer_e4_navtrain_round100_$(date +%Y%m%d_%H%M%S)_$$}"
python_bin="${PYTHON_BIN:-python3}"
checkpoint="$e4/round_100.ckpt"
config="$source_run/code/hydra/config.yaml"
pools="$source_run/nft_a_navtrain_pools_v1/pools.csv"
if (( ${#devices[@]} != 4 )); then echo "Set GPU_IDS to four CUDA device IDs." >&2; exit 2; fi
for required in "$checkpoint" "$config" "$pools"; do test -s "$required" || { echo "Missing $required" >&2; exit 2; }; done
printf 'Training E4 scorer heads on navtrain\nCheckpoint source %s\nOutput %s\n' "$checkpoint" "$training"
"$python_bin" -u -m torch.distributed.run --standalone --nproc-per-node="${#devices[@]}" \
  --module navsim.planning.script.run_training_drivor_goal_scorer \
  --base-checkpoint "$checkpoint" --expected-base-sha256 1f3246dfb5ffabc4f21242f61d7d85e6aa229067a8ed51bc4a6a2b1a606dc7f9 \
  --agent-config "$config" --data-root "$OPENSCENE_DATA_ROOT" \
  --metric-cache "$OPENSCENE_DATA_ROOT/metric_cache/metric_cache_navtrain" --pools "$pools" \
  --output-dir "$training" --rounds 100 --save-rounds 25 50 100
for round_id in 025 050 100; do test -s "$training/round_$round_id.ckpt"; done
printf 'Training finished at %s\n' "$(date -Is)"
git rev-parse HEAD > "$training/code_at_evaluation.txt"
bash scripts/evaluation/goal_nft_scorer/run_navtest.sh "$training/round_100.ckpt" "$training/navtest_v1_paired"
test -s "$training/navtest_v1_paired/summary.json"
printf 'Evaluation finished at %s\n' "$(date -Is)"
