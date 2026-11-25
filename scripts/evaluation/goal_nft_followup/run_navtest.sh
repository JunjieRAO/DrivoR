#!/usr/bin/env bash
# Full NAVSIM v1 paired comparison, one new trained checkpoint versus R0 and same-round A.
set -euo pipefail
if (( $# != 2 )); then
    echo "Usage: bash run_navtest.sh CHECKPOINT NEW_OUTPUT_DIR" >&2
    exit 2
fi
bundle="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
repo="${DRIVOR_REPO:-$(cd "$bundle/../../.." && pwd -P)}"
reference="${A_EVAL_DIR:-/mnt/workspace/roa7sgh/DrivoR/exp/ke/fm_goal_nft_A_short050_navveto_round100_20261125_153213_756523/navtest_v1_paired}"
checkpoint="$(realpath -e -- "$1")"
out="$(realpath -m -- "$2")"
contract="$(realpath -e -- "${EVAL_CONTRACT:-$bundle/winner10.json}")"
round="${ROUND:-100}"
previous="${PREVIOUS_EVAL_DIR:-}"
export PYTHONPATH="$repo:$repo/nuplan-devkit${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NAVSIM_DEVKIT_ROOT="$repo" NAVSIM_EXP_ROOT="$repo/exp"
export CUDA_VISIBLE_DEVICES="${GPU_IDS:-0,1,2,3}"
IFS=, read -r -a gpus <<< "$CUDA_VISIBLE_DEVICES"
if (( ${#gpus[@]} != 4 )); then echo "Specify four GPUs through GPU_IDS" >&2; exit 2; fi
cd "$repo"
OPENSCENE_DATA_ROOT="$(python3 - "$bundle" "$out" "$reference" "$round" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from evaluate_followup import safe_paths, reference
out, ref = safe_paths(sys.argv[2],sys.argv[3])
base, _ = reference(ref,int(sys.argv[4]))
if not (ref/"official_features/ready.json").is_file():
    raise ValueError("The frozen official B16 feature cache is incomplete")
print(Path(base["data_root"]).resolve())
PY
)"
export OPENSCENE_DATA_ROOT
export NAVSIM_MAPS_ROOT="$OPENSCENE_DATA_ROOT/maps" NUPLAN_MAPS_ROOT="$OPENSCENE_DATA_ROOT/maps"
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0
mkdir -p "$out"
exec 9>"$out/.followup_evaluation.lock"
flock -n 9 || { echo "An evaluation already owns $out" >&2; exit 1; }
if [[ -f "$out/paired_evaluation.log" ]]; then
    mkdir -p "$out/attempts"
    mv -- "$out/paired_evaluation.log" "$out/attempts/$(date +%Y%m%dT%H%M%S)_$$.log"
fi
exec >>"$out/paired_evaluation.log" 2>&1
stage=preflight
recorder=""
record_status() {
    printf '%s\t%s\t%s\n' "$(date -Is)" "$1" "$2" > "$out/.run_status.$$.tmp"
    mv -f -- "$out/.run_status.$$.tmp" "$out/run_status.tsv"
}
finish() {
    rc=$?
    trap - EXIT
    if [[ -n "$recorder" ]]; then
        kill -TERM "$recorder" 2>/dev/null || true
        wait "$recorder" 2>/dev/null || true
    fi
    record_status "$stage" "$rc"
    # Persist a last snapshot synchronously; the parent job may release all children before the next minute.
    python3 -u scripts/evaluation/record_goal_nft_evaluation_minutes.py --output "$out" --pid "$$" \
        9>&- </dev/null >>"$out/monitor.log" 2>&1
    exit "$rc"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
record_status started "$$"
python3 -u scripts/evaluation/record_goal_nft_evaluation_minutes.py --output "$out" --pid "$$" \
    9>&- </dev/null >>"$out/monitor.log" 2>&1 &
recorder=$!
previous="$(python3 - "$bundle" "$contract" "$previous" "$out" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0,sys.argv[1])
from evaluate_followup import read, safe_paths
binding=read(sys.argv[2]).get("previous_evaluation",{})
folder=sys.argv[3] or binding.get("path","")
if folder:
    _, before = safe_paths(sys.argv[4],folder)
    previous=read(before/"summary.json")
    if binding and previous["checkpoint_sha256"]!=binding["checkpoint_sha256"]:
        raise ValueError("Previous model differs from this evaluation contract")
    print(before)
PY
)"
stage=rollouts
echo "$(date -Is) start navtest round=$round checkpoint=$checkpoint"
python3 -u -m torch.distributed.run --standalone --nproc-per-node=4 "$bundle/evaluate_followup.py" \
    --reference "$reference" --output "$out" --round "$round" --checkpoint "$checkpoint" \
    --workers "${REWARD_WORKERS:-4}" --contract "$contract"
echo "$(date -Is) complete navtest round=$round"
stage=summarizing
python3 -u "$bundle/summarize_followup.py" --reference "$reference" --output "$out" --round "$round" \
    --bootstrap "${BOOTSTRAP:-10000}" --seed "${BOOTSTRAP_SEED:-20261125}"
test -s "$out/summary.json"
if [[ -n "$previous" ]]; then
    stage=compare_previous
    echo "$(date -Is) stage=compare_previous"
    python3 -u "$bundle/compare_followups.py" --before "$previous" --after "$out" \
        --bootstrap "${BOOTSTRAP:-10000}" --seed "${BOOTSTRAP_SEED:-20261125}" --output "$out/followup_vs_previous.json"
fi
stage=done
echo "$(date -Is) final summary=$out/summary.json"
