#!/usr/bin/env bash
# E5 with simultaneous native scorer training and EMA, followed by a fixed-bank navtest.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$repo"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-/mnt/workspace/roa7sgh/DrivoR/exp}"
export DATA_ROOT="${DATA_ROOT:-/mnt/workspace/hru4sgh/NAVSIM/dataset}"
export PYTHONPATH="$repo:$repo/nuplan-devkit${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export GPU_IDS="${GPU_IDS:-0,1,2,3}"
IFS=',' read -r -a cards <<< "$GPU_IDS"
if (( ${#cards[@]} != 4 )); then echo "E5 online scorer requires four GPUs" >&2; exit 2; fi
export FM_GOAL_SOURCE_RUN="$NAVSIM_EXP_ROOT/ke/training_drivoR_FM_Goal_Nav1_25epochs/11.23_13.45"
export BASE_CHECKPOINT="$FM_GOAL_SOURCE_RUN/lightning_logs/version_0/checkpoints/last.ckpt"
export AGENT_CONFIG="$FM_GOAL_SOURCE_RUN/code/hydra/config.yaml"
export GOAL_POOL_DIR="$FM_GOAL_SOURCE_RUN/nft_a_navtrain_pools_v1"
export METRIC_CACHE="$DATA_ROOT/metric_cache/metric_cache_navtrain"
e5="$NAVSIM_EXP_ROOT/ke/fm_goal_nft_winner10_random12_fork7_round100_20261126_075442"
export OUTPUT_DIR="$(realpath -m "${OUTPUT_DIR:-$NAVSIM_EXP_ROOT/ke/fm_goal_nft_e5_online_scorer_ema095_round100_$(date +%Y%m%d_%H%M%S)_$$}")"
if [[ -e "$OUTPUT_DIR" ]]; then echo "Use a new training path: $OUTPUT_DIR" >&2; exit 2; fi
printf '%s  %s\n' \
    0627a41ed0335c8c5b5b1ae83c467e1fa5c4b23cf66bfb243112d8d7fd586a13 "$BASE_CHECKPOINT" \
    92fd60cb80c7fe092f47acd57381fd3916aeccc13d300dd8d9cf0199e76c00a3 "$AGENT_CONFIG" \
    e3914108a611f4907f0eca61deaab13ca77d206425c70bbafb608d3e376fcd0d "$GOAL_POOL_DIR/pools.csv" \
    3ecff8ddaa78d8b4b7eaafbc08c8a3a78fb410ef0ceb324335a70ee2103bb302 "$e5/round_100.ckpt" | sha256sum -c -
test -s "$e5/navtest_v1_paired/summary.json"
mkdir -p "$(dirname "$OUTPUT_DIR")"
printf '%s stage=train output=%s\n' "$(date -Is)" "$OUTPUT_DIR"
bash scripts/nav1_train_fm_nft.sh goal_a --rounds 100 --save-rounds 25 50 100 \
    --winner-replay-weight 0.10 --rescue-draws 12 --rescue-strategy random --rescue-fork-step 7 \
    --online-scorer
git rev-parse HEAD > "$OUTPUT_DIR/code_at_evaluation.txt"
for r in 025 050 100; do test -s "$OUTPUT_DIR/scorer_round_$r.pt"; done
printf '%s stage=generator_replay_audit\n' "$(date -Is)"
"${PYTHON_BIN:-python3}" -u scripts/evaluation/goal_nft_scorer/audit_e5_generator_replay.py \
    --reference "$e5" --candidate "$OUTPUT_DIR" --output "$OUTPUT_DIR/e5_generator_replay.json"
printf '%s stage=fixed_bank_navtest\n' "$(date -Is)"
bash scripts/evaluation/goal_nft_scorer/run_navtest_online_ema.sh \
    "$OUTPUT_DIR/scorer_round_100.pt" "$OUTPUT_DIR/navtest_v1_online_ema"
test -s "$OUTPUT_DIR/navtest_v1_online_ema/summary.json"
printf '%s stage=done summary=%s\n' "$(date -Is)" "$OUTPUT_DIR/navtest_v1_online_ema/summary.json"
