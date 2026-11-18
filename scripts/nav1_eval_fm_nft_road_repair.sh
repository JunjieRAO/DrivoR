#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
repo="$PWD"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-$repo/exp}"
export GPU_IDS="${GPU_IDS:-0,1,2,3}"
export SCENE_BATCH_SIZE=4 MAX_SCENES=0 SEED=0
export PYTHONPATH="$repo:${PYTHONPATH:-}"

if (( $# > 1 )); then
  echo "Usage: bash scripts/nav1_eval_fm_nft_road_repair.sh [TRAINING_RUN_DIR]" >&2
  exit 2
fi
default_run="$NAVSIM_EXP_ROOT/ke/fm1_nft_k64_road_round_4s_pos20_6_1_type1_2_2_round100_20261118_134806_414955"
run="$(realpath -- "${1:-$default_run}")"
case "$(basename "$run")" in
  fm1_nft_k64_road_round_4s_pos20_6_1_type1_2_2_*) label=pos20_6_1_type1_2_2 ;;
  fm1_nft_k64_road_all_cap20_*) label=road_all_cap20 ;;
  fm1_nft_k64_road_all_cap10_*) label=road_all_cap10 ;;
  *) label=road_center ;;
esac
root="$NAVSIM_EXP_ROOT/ke/fm1_nft_eval/navtest"
control_run="fm1_nft_k64_scheme_b_all_round100_20261116_180824_3693490"
control="$root/${control_run}_r100_vs_expert/scheme_b_seed0"
grouping="$root/fm1_nft_k64_p080_expert_safety25_round100_20261116_112307_1248591_vs_expert/fm1_grouping_seed1"
out="$root/$(basename "$run")_r100_vs_scheme_b"
scores="$out/${label}_seed0"
for f in "$run/round_100.ckpt" "$control/summary.json" "$grouping/summary.json"; do
  [[ -s "$f" ]] || { echo "Missing evaluation input: $f" >&2; exit 1; }
done

mkdir -p "$out"
exec 9>"$out/.evaluation.lock"
flock -n 9 || { echo "Evaluation is already running in $out" >&2; exit 1; }
if [[ ! -s "$scores/summary.json" ]]; then
  resume=()
  if [[ -s "$scores/config.json" ]]; then resume=(--resume); fi
  FOREGROUND=1 BASELINE_ONLY=0 NFT_RUN="$run" NFT_CHECKPOINT="$run/round_100.ckpt" OUTPUT_DIR="$scores" \
    bash scripts/nav1_eval_fm_nft.sh "${resume[@]}"
fi
"${PYTHON_BIN:-python3}" -m navsim.planning.script.summarize_fm1_nft_safety \
  --grouping-dir "$grouping" --control-dir "$control" --treatment-dir "$scores" \
  --rounds round_100 --control-label scheme_b --treatment-label "$label" --include-quality \
  --output "$out/safety_by_group.json"
