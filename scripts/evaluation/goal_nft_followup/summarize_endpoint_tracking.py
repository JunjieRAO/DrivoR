"""Pooled endpoint quantiles and winner diagnostics from certified navtest scene rollouts."""
import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from compare_followups import experiment
from summarize_followup import write


FIELDS = ("plan_goal_error_m", "sim_goal_error_m", "plan_goal_heading_error_deg",
          "ade_expert_m", "safe", "ep", "pdm")
SCOPES = ("all", "0", "1-4", "5-16", "17-64")


def scene_difficulty(n):
    if not 0 <= n <= 64:
        raise ValueError(f"Invalid baseline safety count {n}")
    return "0" if n == 0 else "1-4" if n <= 4 else "5-16" if n <= 16 else "17-64"


def distance_bucket(metres):
    return "d_le_1m" if metres <= 1 else "1m_lt_d_lt_2m" if metres < 2 else "d_ge_2m"


def read_one(row, *, target_dir, base_dir, target_sha, base_sha):
    token = row["token"]
    winner_slot = int(row["scorer_selected_slot"])
    group = scene_difficulty(int(row["baseline_num_safe"]))
    with np.load(target_dir / (token + ".npz"), allow_pickle=False) as z, \
         np.load(base_dir / (token + ".npz"), allow_pickle=False) as b:
        if (str(z["token"]) != token or str(b["token"]) != token or str(z["log_name"]) != row["log"]
                or str(z["checkpoint_sha256"]) != target_sha or str(b["checkpoint_sha256"]) != base_sha
                or not np.array_equal(z["noise_sha256"], b["noise_sha256"])):
            raise ValueError(f"Changed token, log, checkpoint or draws at {token}")
        w = int(z["winner"])
        if w != int(b["winner"]) or not 0 <= w < 64 or not 0 <= winner_slot < 64:
            raise ValueError(f"Incorrect winner/selected slot at {token}")
        expert, goals = z["expert"], z["goals"]
        d = float(np.linalg.norm(goals[w, :2] - expert[-1, :2]))
        if not np.isfinite(d):
            raise ValueError(f"Nonfinite frozen goal/expert distance at {token}")
        values = np.stack([z[key] for key in FIELDS], axis=-1)
        if values.shape != (4, 64, len(FIELDS)) or not np.isfinite(values).all():
            raise ValueError(f"Invalid fixed-draw metrics at {token}")
        eligible = b["eligible"].astype(bool)
        orig_safe = b["safe"][:3].astype(bool)
        orig_positive = b["positive"][:3].astype(bool)
        mixed = eligible & orig_positive.any(axis=0) & ~orig_safe.all(axis=0)
        mixed[w] = False
        return group, distance_bucket(d), d, {
            "all64_deployment_draw0": values[0],
            "scorer_selected_draw0": values[0, winner_slot:winner_slot + 1],
            "frozen_winner_four_draws": values[:, w],
            "eligible_mixed_nonwinner_independent_draw3": values[3, mixed],
        }


def distribution(values):
    if not values:
        return {"scenes": 0, "trajectories": 0}
    a = np.concatenate(values, axis=0)
    output = dict(scenes=len(values), trajectories=len(a))
    for col, key in enumerate(FIELDS):
        v = a[:, col]
        if key in ("safe", "ep", "pdm"):
            output[key + "_0_100"] = float(100 * v.mean(dtype=np.float64))
        else:
            p50, p95 = np.quantile(v, [0.5, 0.95])
            output[key] = {"mean": float(v.mean(dtype=np.float64)), "p50": float(p50), "p95": float(p95)}
    output["plan_xy_gt_0p50m_fraction"] = float((a[:, 0] > 0.5).mean())
    return output


def summarize(root, workers):
    summary, manifest, _, _ = experiment(root)
    step = f"round_{summary['round']:03d}"
    with (root / "candidate_deployment_per_scene.csv").open(newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda row: row["token"])
    tokens = [row["token"] for row in rows]
    if (len(tokens) != summary["scenes"] or len(set(tokens)) != len(tokens)
            or any(not t or Path(t).name != t for t in tokens)
            or hashlib.sha256("\n".join(tokens).encode()).hexdigest() != manifest["tokens_sha256"]):
        raise ValueError("Deployment and rollout tokens differ")
    baseline = Path(manifest["a_reference_path"]) / "round_000" / "scenes"
    collect = partial(read_one, target_dir=root / step / "scenes", base_dir=baseline,
                      target_sha=summary["checkpoint_sha256"], base_sha=summary["baseline_sha256"])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        observations = list(pool.map(collect, rows))
    by_difficulty = {}
    for scope in SCOPES:
        selected = [o for o in observations if scope == "all" or o[0] == scope]
        if not selected:
            raise ValueError(f"Missing official difficulty group {scope}")
        metrics = {role: distribution([o[3][role] for o in selected if len(o[3][role])])
                   for role in selected[0][3]}
        distances = np.asarray([o[2] for o in selected])
        metrics["winner_goal_to_expert_endpoint_m"] = dict(
            scenes=len(selected), mean=float(distances.mean()), p50=float(np.quantile(distances, .5)),
            p95=float(np.quantile(distances, .95)))
        metrics["winner_by_frozen_goal_to_expert_distance"] = {
            key: distribution([o[3]["frozen_winner_four_draws"] for o in selected if o[1] == key])
            for key in ("d_le_1m", "1m_lt_d_lt_2m", "d_ge_2m")}
        by_difficulty[scope] = metrics
    return dict(round=summary["round"], source=str(root), scenes=summary["scenes"],
                checkpoint_sha256=summary["checkpoint_sha256"], membership_sha256=summary["membership_sha256"],
                feature_identity=summary["feature_identity"], tokens_sha256=manifest["tokens_sha256"],
                quantiles="Exact pooled trajectory percentiles; plan and LQR error relative to the frozen goal. "
                          "Draw 0 is deployment. Draw 3 is independent of the frozen R0 three-draw membership.",
                groups=by_difficulty)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    write(args.output, summarize(args.eval.resolve(strict=True), args.workers))
    print(f"Endpoint and winner diagnostics: {args.output}", flush=True)


if __name__ == "__main__":
    main()
