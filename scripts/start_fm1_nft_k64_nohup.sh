#!/usr/bin/env bash
set -euo pipefail

mode="${1:-e10}"
duration="${2:-round100}"
if (( $# < 2 )) && [[ "$mode" == road_round_event_all_fast ]]; then
  duration=round250
fi

usage() {
  printf 'Usage: bash %s [e10|e10_fm4_rank|goal_a|goal_a_replay|goal_b_independent|goal_b_planning|goal_b_planning_fork7|goal_b_random_fork7|goal_b_random_fork7_shuffled|goal_b_endpoint|goal_b_endpoint_winner_distance|road_round_event_all_fast|road_round_event_fast|road_round_event|road_round|road_repair|scheme_b|expert_safety25|expert_rare16|expert_rare4|expert_rare|expert|control] [round100|round250|round400|round665|epoch1] [resume_checkpoint]\n' "${BASH_SOURCE[0]}" >&2
}
if (( $# > 3 )); then usage; exit 2; fi

checkpoint=
if (( $# == 3 )); then
  if [[ ! -f "$3" || ! -s "$3" || ! -r "$3" ]]; then
    printf 'Cannot read resume checkpoint: %s\n' "$3" >&2; exit 2
  fi
  checkpoint="$(realpath -- "$3")"
fi
launcher="$(realpath -- "${BASH_SOURCE[0]}")"
cd "$(dirname "$launcher")/.."

entry_args=(fm1)
case "$mode" in
  e10|e10_fm4_rank|goal_a|goal_a_replay|goal_b_independent|goal_b_planning|goal_b_planning_fork7|goal_b_random_fork7|goal_b_random_fork7_shuffled|goal_b_endpoint|goal_b_endpoint_winner_distance) goal_training=1 ;;
  *) goal_training=0 ;;
esac
if (( goal_training )); then
  [[ "$duration" == round100 ]] || { printf '%s supports round100\n' "$mode" >&2; exit 2; }
  experiment=fm_goal_nft_A_short050_navveto
  entry_args=(goal_a)
  objective=()
  if [[ "$mode" == e10_fm4_rank ]]; then
    experiment=fm_goal_nft_fm4_fork3_full_scorer_component_rank
    entry_args=(e10_fm4_rank)
  elif [[ "$mode" == e10 ]]; then
    experiment=fm_goal_nft_e5_online_scorer_ema095
    entry_args=(e10)
  elif [[ "$mode" != goal_a ]]; then
    experiment+="_winner_sft010"
    objective=(--winner-replay-weight 0.10)
  fi
  case "$mode" in
    goal_b_independent) experiment+="_independent12"; objective+=(--rescue-draws 12) ;;
    goal_b_planning) experiment+="_planning12"; objective+=(--rescue-draws 12 --rescue-strategy planning) ;;
    goal_b_planning_fork7) experiment+="_planning12_fork7"; objective+=(--rescue-draws 12 --rescue-strategy planning --rescue-fork-step 7) ;;
    goal_b_random_fork7|goal_b_random_fork7_shuffled|goal_b_endpoint|goal_b_endpoint_winner_distance)
      experiment+="_random12_fork7"
      objective+=(--rescue-draws 12 --rescue-strategy random --rescue-fork-step 7)
      if [[ "$mode" == goal_b_random_fork7_shuffled ]]; then
        experiment+="_shuffled_cycles"
        objective+=(--scene-sampling shuffled_cycles)
      elif [[ "$mode" != goal_b_random_fork7 ]]; then
        experiment+="_endpoint001"
        objective+=(--positive-endpoint-weight 0.01)
      fi
      if [[ "$mode" == goal_b_endpoint_winner_distance ]]; then
        experiment+="_winner_distance"
        objective+=(--winner-distance-weighting linear_1m_2m)
      fi
      ;;
  esac
elif [[ "$mode" == road_round || "$mode" == road_round_event || "$mode" == road_round_event_fast || "$mode" == road_round_event_all_fast ]]; then
  experiment="fm1_nft_k64_road_round_4s_pos20_6_1_type1_2_1_xp_pdms_discount"
  objective=(--training-scheme scheme-b-road-repair-all)
  if [[ "$mode" != road_round ]]; then
    experiment+="_neg_event_pre2s"
    objective+=(--negative-event-windows)
  fi
  if [[ "$mode" == road_round_event_fast ]]; then
    experiment+="_fastsearch"
    objective+=(--fast-repair-search)
  elif [[ "$mode" == road_round_event_all_fast ]]; then
    experiment+="_all_events_fastsearch"
    objective+=(--event-repair-search)
  fi
  experiment+="_anchored2s"
elif [[ "$mode" == road_repair ]]; then
  experiment="fm1_nft_k64_scheme_b_road_center_anchored2s"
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
    *) usage; exit 2 ;;
  esac
  objective=(--expert-loss-weight "$expert_loss_weight" --rare-good-loss-share "$rare_good_loss_share"
             --rare-good-max-safe "$rare_good_max_safe" --safety-aux-weight "$safety_aux_weight")
fi

next_stage=
case "$duration" in
  round100) schedule=(--rounds 100 --save-rounds 100) ;;
  round250) schedule=(--rounds 250 --save-rounds 100 250); next_stage=round400 ;;
  round400) schedule=(--rounds 400 --save-rounds 100 250 400); next_stage=epoch1 ;;
  round665) schedule=(--rounds 665 --save-rounds 100 250 400 665) ;;
  epoch1)   schedule=(--epochs 1 --save-rounds 100 250 400 665) ;;
  *) printf 'Unknown duration %s\n' "$duration" >&2; usage; exit 2 ;;
esac
if (( goal_training )); then
  schedule=(--rounds 100 --save-rounds 25 50 100)
fi

exp_root="$PWD/exp"
if (( goal_training )) && [[ "$mode" != goal_a ]]; then
  exp_root="${NAVSIM_EXP_ROOT:-$exp_root}"
fi
mkdir -p "$exp_root/logs"
stamp="$(date +%Y%m%d_%H%M%S)_$$"
if [[ -n "$checkpoint" ]]; then
  out="$(dirname "$checkpoint")"
  schedule+=(--resume-from "$checkpoint")
  log="$exp_root/logs/$(basename "$out")_to_${duration}_$stamp.log"
else
  run_id="${experiment}_${duration}_$stamp"
  out="$exp_root/ke/$run_id"
  log="$exp_root/logs/$run_id.log"
fi

nohup env GPU_IDS="${GPU_IDS:-0,1,2,3}" OUTPUT_DIR="$out" \
  bash scripts/nav1_train_fm_nft.sh "${entry_args[@]}" "${schedule[@]}" "${objective[@]}" \
  > "$log" 2>&1 < /dev/null &

printf 'PID=%s  日志=%s  权重目录=%s\n' "$!" "$log" "$out"
if [[ -n "$next_stage" ]]; then
  printf '该阶段完成后可执行\nbash %q %q %q %q\n' "$launcher" \
    "$mode" "$next_stage" "$out/round_${duration#round}.ckpt"
fi
