#!/usr/bin/env bash
set -euo pipefail
repo=/mnt/workspace/roa7sgh/DrivoR
train="$repo/exp/ke/fm_goal_nft_A_short050_navveto_round100_20261125_153213_756523"
out="$train/navtest_v1_paired"
base="$repo/exp/ke/training_drivoR_FM_Goal_Nav1_25epochs/11.23_13.45"
cd "$repo"
mkdir -p "$out"
exec 8>"$out/.full_evaluation.lock"
flock -n 8 || exit 0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$repo:$repo/nuplan-devkit${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export EVAL_DIR="$out" TRAIN_DIR="$train" GPU_IDS=0,1,2,3
stage=preflight
finish() {
    code=$?
    printf '%s\t%s\t%s\n' "$(date -Is)" "$stage" "$code" > "$out/run_status.tsv.tmp"
    mv -f "$out/run_status.tsv.tmp" "$out/run_status.tsv"
}
trap finish EXIT
for name in round_025.ckpt round_050.ckpt round_100.ckpt; do
    test -s "$train/$name"
done
printf '%s\tstarted\t%s\n' "$(date -Is)" "$$" > "$out/run_status.tsv"
python3 -u scripts/evaluation/record_goal_nft_evaluation_minutes.py --output "$out" --pid "$$" \
    8>&- </dev/null >> "$out/monitor.log" 2>&1 &
stage=rollouts
bash scripts/evaluation/eval_goal_nft_a_navtest_stages.sh
stage=check_manifests
python3 - "$out" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
rounds = (0, 25, 50, 100)
fields = ("schema", "split", "base_sha256", "config_sha256", "baseline_verification_sha256",
          "official_navtest_sha256", "tokens_sha256", "n_scenes", "metric_cache", "data_root",
          "source_sha256", "scorer_sha256", "noise_stream", "noise", "device_type", "batch_size",
          "feature_identity", "feature_layout")
base = json.loads((root / "round_000/manifest.json").read_text())
for step in rounds:
    manifest = json.loads((root / f"round_{step:03d}/manifest.json").read_text())
    if manifest["round"] != step or manifest["n_scenes"] != 12146:
        raise ValueError(f"Wrong round or navtest scene count at round {step}")
    for field in fields:
        if manifest[field] != base[field]:
            raise ValueError(f"Round {step} differs in {field}")
print("Four paired full navtest manifests verified")
PY
stage=paired_groups
echo "$(date -Is) stage=paired_groups"
python3 scripts/evaluation/summarize_goal_a_navtest.py --eval-root "$out" \
    --official-safe "$base/goal_navtest_workflow/goal_rerank/per_token_safe_count.csv" \
    --output "$out/goal_groups" --rounds 25 50 100
stage=deployment
echo "$(date -Is) stage=deployment"
python3 -m navsim.planning.script.summarize_goal_nft_navtest_deployment --eval-dir "$out"
for n in 025 050 100; do
    test -s "$out/goal_groups/round_$n/summary.json"
done
test -s "$out/deployment64/summary.json"
stage=done
