"""Run the E7/E8 full navtest with the frozen E5 deployment and paired reporting protocol."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from evaluate_followup import read, safe_paths
from summarize_followup import write


BUNDLE = Path(__file__).resolve().parent
E5 = Path("/mnt/workspace/roa7sgh/DrivoR/exp/ke/"
          "fm_goal_nft_winner10_random12_fork7_round100_20261126_075442/navtest_v1_paired")
E5_SHA = "3ecff8ddaa78d8b4b7eaafbc08c8a3a78fb410ef0ceb324335a70ee2103bb302"


def contract_for(stage, previous):
    base = read(BUNDLE / "random_rescue12_fork7.json")
    expected = dict(base["expected_nft"], positive_endpoint_weight=0.01,
                    winner_distance_weighting="none" if stage == "E7" else "linear_1m_2m")
    previous_summary = read(previous / "summary.json")
    if previous_summary["round"] != 100 or previous_summary["scenes"] != 12146:
        raise ValueError(f"Incomplete predecessor deployment at {previous}")
    if stage == "E7":
        if previous_summary["checkpoint_sha256"] != E5_SHA or previous_summary["followup"] != base:
            raise ValueError("The E7 comparison requires the certified E5 checkpoint and contract")
    else:
        e7_contract = contract_for("E7", E5.resolve(strict=True))
        if previous_summary["followup"] != e7_contract or previous_summary["checkpoint_sha256"] == E5_SHA:
            raise ValueError("The E8 predecessor must be E7 with the frozen E5 comparison")
    return {
        "label": "E7_positive_endpoint" if stage == "E7" else "E8_positive_endpoint_soft_winner",
        "expected_nft": expected,
        "previous_evaluation": {"path": str(previous), "checkpoint_sha256": previous_summary["checkpoint_sha256"]},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("E7", "E8"))
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--e7-eval", type=Path, help="Completed E7 navtest_v1_paired directory, required for E8")
    args = p.parse_args()
    if (args.stage == "E8") != bool(args.e7_eval):
        p.error("--e7-eval is required only for E8")
    ckpt = args.checkpoint.resolve(strict=True)
    reference = (args.e7_eval or E5).resolve(strict=True)
    out, _ = safe_paths(args.output, reference)
    safe_paths(out, E5)
    contract = contract_for(args.stage, reference)
    out.mkdir(parents=True, exist_ok=True)
    binding = out / "endpoint_training_contract.json"
    if binding.exists():
        if read(binding) != contract:
            raise ValueError(f"Existing evaluation contract differs at {binding}")
    else:
        write(binding, contract)

    repo = BUNDLE.parents[2]
    env = dict(os.environ, EVAL_CONTRACT=str(binding), PREVIOUS_EVAL_DIR=str(reference), ROUND="100",
               DRIVOR_REPO=str(repo), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(repo), str(repo / "nuplan-devkit"), env.get("PYTHONPATH"))))
    subprocess.run(["bash", str(BUNDLE / "run_navtest.sh"), str(ckpt), str(out)],
                   cwd=repo, env=env, check=True)
    if args.stage == "E8":
        # The generic comparator reserves followup_vs_previous.json within a certified evaluation.
        subprocess.run([sys.executable, str(BUNDLE / "compare_followups.py"), "--before", str(E5),
                        "--after", str(out), "--output", str(out.parent / (out.name + "_vs_E5.json")),
                        "--bootstrap", env.get("BOOTSTRAP", "10000"), "--seed", env.get("BOOTSTRAP_SEED", "20261125")],
                       cwd=repo, env=env, check=True)
    diagnostics = [str(out)]
    if args.stage == "E7":
        diagnostics.append(str(E5))
    for source in diagnostics:
        dest = out / ("endpoint_tracking.json" if source == str(out) else "endpoint_tracking_E5.json")
        subprocess.run([sys.executable, str(BUNDLE / "summarize_endpoint_tracking.py"),
                        "--eval", source, "--output", str(dest)], cwd=repo, env=env, check=True)
    print(json.dumps({"stage": args.stage, "evaluation": str(out), "previous": str(reference),
                      "E5_endpoint_stats": str((out if args.stage == "E7" else reference) / "endpoint_tracking_E5.json")},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
