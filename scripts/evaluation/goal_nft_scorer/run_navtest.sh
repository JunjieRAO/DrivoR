#!/usr/bin/env bash
# Evaluate a post-trained scorer by applying its native forward to E4's official fixed bank.
set -euo pipefail
scoring=evaluate_scorer
summary=summarize_scorer
if [[ ${1:-} == --online-ema ]]; then
    scoring=evaluate_online_ema
    summary=summarize_online_ema
    shift
fi
if (( $# != 2 )); then echo "Usage: bash run_navtest.sh R100_CKPT NEW_OUTPUT_DIR" >&2; exit 2; fi
bundle="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
repo="$(cd "$bundle/../../.." && pwd -P)"
checkpoint="$(realpath -e -- "$1")"
out="$(realpath -m -- "$2")"
round="${ROUND:-100}"
cd "$repo"
export PYTHONPATH="$repo:$repo/nuplan-devkit${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES="${GPU_IDS:-0,1,2,3}"
IFS=, read -r -a cards <<< "$CUDA_VISIBLE_DEVICES"
if (( ${#cards[@]} != 4 )); then echo "Expected four GPUs" >&2; exit 2; fi
export NAVSIM_DEVKIT_ROOT="$repo" NAVSIM_EXP_ROOT="$repo/exp"
OPENSCENE_DATA_ROOT="$(python3 - "$bundle" "$out" "$scoring" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0,sys.argv[1])
if sys.argv[3] == "evaluate_online_ema":
    from evaluate_online_ema import e5_bank
    res,m,_=e5_bank()
else:
    from evaluate_scorer import banking
    res,m,_=banking()
o=Path(sys.argv[2]).resolve()
other=Path(m["a_reference_path"]).resolve()
if any(o==p or p in o.parents or o in p.parents for p in (res,other)):
    raise ValueError("Use a separate output directory")
print(m["data_root"])
PY
)"
export OPENSCENE_DATA_ROOT
export NUPLAN_MAPS_ROOT="$OPENSCENE_DATA_ROOT/maps" NAVSIM_MAPS_ROOT="$OPENSCENE_DATA_ROOT/maps" NUPLAN_MAP_VERSION=nuplan-maps-v1.0
mkdir -p "$out"
exec 9>"$out/.scorer_evaluation.lock"
flock -n 9 || { echo "$out is already running" >&2; exit 1; }
if [[ -f "$out/paired_evaluation.log" ]]; then
    mkdir -p "$out/attempts"
    mv -- "$out/paired_evaluation.log" "$out/attempts/$(date +%Y%m%dT%H%M%S)_$$.log"
fi
exec >>"$out/paired_evaluation.log" 2>&1
stage=preflight
recorder=""
status() {
    printf '%s\t%s\t%s\n' "$(date -Is)" "$1" "$2" > "$out/.run_status.$$.tmp"
    mv -f -- "$out/.run_status.$$.tmp" "$out/run_status.tsv"
}
finish() {
    rc=$?
    trap - EXIT
    if [[ -n "$recorder" ]]; then kill -TERM "$recorder" 2>/dev/null || true; wait "$recorder" 2>/dev/null || true; fi
    status "$stage" "$rc"
    python3 -u scripts/evaluation/record_goal_nft_evaluation_minutes.py --output "$out" --pid "$$" 9>&- \
        </dev/null >>"$out/monitor.log" 2>&1
    exit "$rc"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
status started "$$"
python3 -u scripts/evaluation/record_goal_nft_evaluation_minutes.py --output "$out" --pid "$$" 9>&- \
    </dev/null >>"$out/monitor.log" 2>&1 &
recorder=$!
stage=scoring
echo "$(date -Is) start navtest round=$round checkpoint=$checkpoint"
python3 -u -m torch.distributed.run --standalone --nproc-per-node=4 "$bundle/$scoring.py" \
    --checkpoint "$checkpoint" --round "$round" --output "$out"
stage=deployment
echo "$(date -Is) stage=deployment"
python3 -u "$bundle/$summary.py" --output "$out" --round "$round" \
    --bootstrap "${BOOTSTRAP:-10000}" --seed "${BOOTSTRAP_SEED:-20261125}"
test -s "$out/summary.json"
stage=done
echo "$(date -Is) final summary=$out/summary.json"
