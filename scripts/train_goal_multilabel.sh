#!/usr/bin/env bash
# Reproduce E10 from its supervised FM_GOAL source, changing only the requested ablation.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
if (( $# < 2 || $# > 3 )); then
  echo "Usage: bash scripts/train_goal_multilabel.sh {control|static|rotating|static_diversity|rotating_diversity} {heads|full} [same_run_checkpoint]" >&2
  exit 2
fi
arm="$1"
scope="$2"
exp_root="$(realpath "${NAVSIM_EXP_ROOT:-$repo/exp}")"
source_run="$exp_root/ke/training_drivoR_FM_Goal_Nav1_25epochs/11.23_13.45"
base="$source_run/lightning_logs/version_0/checkpoints/last.ckpt"
expected=0627a41ed0335c8c5b5b1ae83c467e1fa5c4b23cf66bfb243112d8d7fd586a13
printf '%s  %s\n' "$expected" "$base" | sha256sum --check --status || {
  echo "Supervised FM_GOAL source differs from E10: $base" >&2
  exit 1
}
export NAVSIM_EXP_ROOT="$exp_root" FM_GOAL_SOURCE_RUN="$source_run" BASE_CHECKPOINT="$base"
export AGENT_CONFIG="$source_run/code/hydra/config.yaml" GOAL_POOL_DIR="$source_run/nft_a_navtrain_pools_v1"
export E10_SUPERVISED_BASE_SHA256="$expected"
args=(--sampling-steps 8 --rounds 100 --save-rounds 25 50 100)
case "$arm" in
  control) ;;
  static|rotating|static_diversity|rotating_diversity)
    args+=(--offline-goal-library "${GOAL_LIBRARY:-$exp_root/offline_goals_navtrain_103k_v1/full}"
           --goal-targets "${arm%_diversity}" --goal-lr 1e-5)
    if [[ "$arm" == *_diversity ]]; then args+=(--goal-diversity-weight 0.05); fi ;;
  *) echo "Unknown goal ablation: $arm" >&2; exit 2 ;;
esac
case "$scope" in
  heads) ;;
  full) args+=(--full-scorer-absolute) ;;
  *) echo "Unknown scorer scope: $scope" >&2; exit 2 ;;
esac
if [[ -n "${3:-}" ]]; then
  checkpoint="$(realpath "$3")"
  [[ -f "$checkpoint" && -s "$checkpoint" ]] || { echo "Checkpoint unavailable: $checkpoint" >&2; exit 2; }
  args+=(--resume-from "$checkpoint")
  export OUTPUT_DIR="${OUTPUT_DIR:-$(dirname "$checkpoint")}"
else
  export OUTPUT_DIR="${OUTPUT_DIR:-$exp_root/ke/goal_multilabel_${arm}_${scope}_$(date +%Y%m%d_%H%M%S)_$$}"
fi
echo "Fresh-run initialization $base ($expected); mode=$arm scorer=$scope output=$OUTPUT_DIR"
exec bash scripts/nav1_train_fm_nft.sh e10 "${args[@]}"
