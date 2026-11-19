#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mode="${1:-road_round_event}"
duration="${2:-round100}"

if [[ "$mode" == road_round || "$mode" == road_round_event ]]; then
  experiment="fm1_nft_k64_road_round_4s_pos20_6_1_type1_2_2"
  objective=(--training-scheme scheme-b-road-repair-all)
  if [[ "$mode" == road_round_event ]]; then
    experiment+="_neg_event_pre2s"
    objective+=(--negative-event-windows)
  fi
elif [[ "$mode" == road_repair ]]; then
  experiment="fm1_nft_k64_scheme_b_road_center"
  objective=(--training-scheme scheme-b-road-repair)
elif [[ "$mode" == scheme_b ]]; then
  experiment="fm1_nft_k64_scheme_b_all"
  objective=(--training-scheme scheme-b)
else
  experiment="fm1_nft_k64_p080_${mode}"
  expert_loss_weight=0.10
  rare_good_loss_share=0
  rare_good_max_safe=16
  safety_aux_weight=0
  case "$mode" in
    expert_safety25) safety_aux_weight=0.25 ;;
    expert_rare16) rare_good_loss_share=0.10 ;;
    expert_rare4|expert_rare) rare_good_max_safe=4; rare_good_loss_share=0.10 ;;
    expert) ;;
    control) expert_loss_weight=0 ;;
    *) printf 'Usage: bash %s [road_round_event|road_round|road_repair|scheme_b|expert_safety25|expert_rare16|expert_rare4|expert_rare|expert|control] [epoch1|round100]\n' "$0" >&2; exit 2 ;;
  esac
  objective=(--expert-loss-weight "$expert_loss_weight" --rare-good-loss-share "$rare_good_loss_share"
             --rare-good-max-safe "$rare_good_max_safe" --safety-aux-weight "$safety_aux_weight")
fi

case "$duration" in
  epoch1)   schedule=(--epochs 1 --save-rounds 665) ;;
  round100) schedule=(--rounds 100 --save-rounds 100) ;;
  *) printf 'Unknown duration %s (expected epoch1 or round100)\n' "$duration" >&2; exit 2 ;;
esac

mkdir -p exp/logs
run_id="${experiment}_${duration}_$(date +%Y%m%d_%H%M%S)_$$"
out="$PWD/exp/ke/$run_id"
log="$PWD/exp/logs/$run_id.log"

nohup env GPU_IDS=0,1,2,3 OUTPUT_DIR="$out" \
  bash scripts/nav1_train_fm_nft.sh "${schedule[@]}" "${objective[@]}" \
  > "$log" 2>&1 < /dev/null &

printf 'PID=%s  日志=%s  权重目录=%s\n' "$!" "$log" "$out"
