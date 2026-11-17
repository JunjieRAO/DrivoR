#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
repo_root="$PWD"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-$repo_root/exp}"
export GPU_IDS="${GPU_IDS:-0,1,2,3}"
export SCENE_BATCH_SIZE=4 MAX_SCENES=0
eval_root="$NAVSIM_EXP_ROOT/ke/fm1_nft_eval/navtest"
treatment="$NAVSIM_EXP_ROOT/ke/fm1_nft_k64_p080_expert_safety25_round100_20261116_112307_1248591"
control="$eval_root/fm1_nft_k64_p080_expert_round100_20261112_173824_2416663_20261112_195149_2555716"
grouping="$eval_root/$(basename "$treatment")_vs_expert/fm1_grouping_seed1"
mode_args=()
report_args=()
nft_checkpoint=""
if [[ "${1:-}" == --scheme-b-round100 ]]; then
  shift
  mode_args=(--scheme-b-round100)
  treatment="$NAVSIM_EXP_ROOT/ke/fm1_nft_k64_scheme_b_all_round100_20261116_180824_3693490"
  out="$eval_root/$(basename "$treatment")_r100_vs_expert"
  measurement="$out/scheme_b_seed0"
  nft_checkpoint="$treatment/round_100.ckpt"
  checkpoints=("$nft_checkpoint")
  report_args=(--rounds round_100 --treatment-label scheme_b)
else
  out="$eval_root/$(basename "$treatment")_vs_expert"
  measurement="$out/safety25_seed0"
  checkpoints=("$treatment"/round_{025,050,100}.ckpt)
fi
if (( $# > 1 )) || [[ $# == 1 && "$1" != --foreground ]]; then
  echo "Usage: bash $0 [--scheme-b-round100] [--foreground]" >&2
  exit 2
fi
report="$out/safety_by_group.json"
log="$out/evaluation.log"

for path in "$control/summary.json" "${checkpoints[@]}"; do
  [[ -s "$path" ]] || { echo "Missing evaluation input: $path" >&2; exit 1; }
done
mkdir -p "$out"
if [[ "${1:-}" != --foreground ]]; then
  nohup bash "$repo_root/scripts/nav1_eval_fm_nft_safety25.sh" "${mode_args[@]}" --foreground >> "$log" 2>&1 < /dev/null &
  printf 'PID=%s\nlog=%s\nreport=%s\n' "$!" "$log" "$report"
  exit 0
fi

exec 9>"$out/.comparison.lock"
flock -n 9 || { echo "Another safety comparison is running in $out" >&2; exit 1; }

run_stage() {
  local output="$1" seed="$2" baseline_only="$3"
  if [[ -s "$output/summary.json" ]]; then
    echo "Reusing completed evaluation: $output"
    return
  fi
  local resume=()
  if [[ -f "$output/config.json" ]]; then resume=(--resume); fi
  echo "Evaluating $output (seed=$seed, baseline_only=$baseline_only)"
  FOREGROUND=1 SEED="$seed" BASELINE_ONLY="$baseline_only" NFT_RUN="$treatment" OUTPUT_DIR="$output" \
    NFT_CHECKPOINT="$nft_checkpoint" bash scripts/nav1_eval_fm_nft.sh "${resume[@]}"
}

run_stage "$grouping" 1 1
run_stage "$measurement" 0 0
"${PYTHON_BIN:-python3}" -m navsim.planning.script.summarize_fm1_nft_safety \
  --grouping-dir "$grouping" --control-dir "$control" --treatment-dir "$measurement" --output "$report" "${report_args[@]}"
