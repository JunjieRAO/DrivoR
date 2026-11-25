"""Paired baseline-versus-NFT forgetting diagnostics on the complete fixed NAVSIM v1 navtest."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


SHAPE = (4, 64)
FIELDS = ("safe", "ep", "pdm", "ade_expert_m", "plan_goal_error_m",
          "sim_goal_error_m", "plan_goal_heading_error_deg")
METRICS = FIELDS + ("any_failure_goal", "all_failure_goal", "any_failure_scene",
                    "failing_among_paired_base_all_safe_goals", "recovered_among_paired_base_failing_goals")
GROUPS = ("all", "0", "1-4", "5-16", "17-64")
PRIMARY = "fixed_4_eval_same_4"
HOLDOUT = "fixed_first_3_eval_independent_fourth"
ROLES = ("winner_all64", "eligible_original_all_safe", "all_slots_original_all_safe",
         "eligible_mixed_nonwinner")


def group_name(count):
    if not 0 <= count <= 64:
        raise ValueError(f"Invalid baseline safety count {count}")
    return "0" if count == 0 else "1-4" if count <= 4 else "5-16" if count <= 16 else "17-64"


def reference_table(path, expected):
    with path.open(newline="", encoding="utf-8-sig") as src:
        rows = list(csv.DictReader(src))
    tokens = {r["token"]: int(r["num_safe"]) for r in rows}
    if len(rows) != len(tokens) or len(tokens) != expected:
        raise ValueError(f"Reference has {len(rows)} rows, {len(tokens)} distinct scenes, expected {expected}")
    for token, count in tokens.items():
        if not token or Path(token).name != token:
            raise ValueError(f"Invalid token {token!r}")
        group_name(count)
    return tokens


def binary(arr, name):
    if not np.isin(arr, [0, 1]).all():
        raise ValueError(f"Invalid binary field {name}")
    return arr.astype(bool, copy=False)


def load_scene(path, round_number):
    with np.load(path, allow_pickle=False) as z:
        scene = {k: z[k] for k in FIELDS + ("positive", "eligible", "winner", "goals", "expert",
                                              "log_name", "noise_sha256", "noise_seeds", "checkpoint_sha256")}
        if str(z["token"].item()) != path.stem or int(z["round"].item()) != round_number:
            raise ValueError(f"Incorrect token or model round at {path}")
        # NC may be 0.5, so passing requires exactly one for all three metrics.
        safety = (z["nc"] == 1) & (z["dac"] == 1) & (z["ttc"] == 1)
    for k in FIELDS + ("positive",):
        if scene[k].shape != SHAPE or not np.isfinite(scene[k]).all():
            raise ValueError(f"{path}: non-finite field or incorrect shape for {k}")
    if scene["eligible"].shape != (64,) or scene["goals"].shape != (64, 4) or scene["expert"].shape != (8, 3):
        raise ValueError(f"{path}: incorrect goal bank/expert shape")
    if not np.isfinite(scene["goals"]).all() or not np.isfinite(scene["expert"]).all():
        raise ValueError(f"{path}: non-finite goal or expert")
    for k in ("safe", "positive", "eligible"):
        scene[k] = binary(scene[k], k)
    if not np.array_equal(scene["safe"], safety) or (scene["positive"] & ~scene["safe"]).any():
        raise ValueError(f"{path}: inconsistent safety/positive labels")
    for k in ("ep", "pdm"):
        if np.any((scene[k] < -1e-6) | (scene[k] > 1 + 1e-6)):
            raise ValueError(f"{path}: {k} is not scaled to [0,1]")
    scene["winner"] = int(scene["winner"].item())
    scene["log_name"] = str(scene["log_name"].item())
    scene["checkpoint_sha256"] = str(scene["checkpoint_sha256"].item())
    if not 0 <= scene["winner"] < 64 or not scene["log_name"] or len(scene["checkpoint_sha256"]) != 64:
        raise ValueError(f"{path}: invalid WTA winner, log or checkpoint identity")
    if scene["noise_seeds"].shape != (4,) or scene["noise_sha256"].shape != (4,):
        raise ValueError(f"{path}: four noise identities are required")
    if len(set(scene["noise_sha256"].tolist())) != 4:
        raise ValueError(f"{path}: repeated noise between independent draws")
    return scene


def verify_pair(token, base, target):
    for field in ("winner", "eligible", "noise_seeds", "noise_sha256", "log_name", "expert"):
        if not np.array_equal(base[field], target[field]):
            raise ValueError(f"{token}: changed {field} across checkpoints")
    if not np.allclose(base["goals"], target["goals"], rtol=0, atol=1e-5):
        raise ValueError(f"{token}: changed frozen goal bank")


def memberships(base, prefix):
    winner = np.arange(64) == base["winner"]
    safe = base["safe"][:prefix]
    all_safe = safe.all(axis=0)
    active = base["positive"][:prefix].any(axis=0) & ~all_safe
    return {"winner_all64": winner, "eligible_original_all_safe": base["eligible"] & all_safe,
            "all_slots_original_all_safe": all_safe,
            "eligible_mixed_nonwinner": base["eligible"] & active & ~winner}


def observe(base, target, goals, draws):
    """Columns are denominator, paired baseline sum, paired target sum, with exactly the same slots."""
    count = int(goals.sum())
    out = np.zeros((len(METRICS), 3), dtype=np.float64)
    if count == 0:
        return out
    baseline_safe = base["safe"][draws][:, goals].all(axis=0)
    for field_idx, field in enumerate(FIELDS):
        before, after = (s[field][draws][:, goals] for s in (base, target))
        out[field_idx] = before.size, before.sum(dtype=np.float64), after.sum(dtype=np.float64)
    old_fail = ~baseline_safe
    old_all_fail = ~base["safe"][draws][:, goals].any(axis=0)
    post_rows = target["safe"][draws][:, goals]
    post_fail = ~post_rows.all(axis=0)
    post_all_fail = ~post_rows.any(axis=0)
    out[len(FIELDS):] = ((count, old_fail.sum(), post_fail.sum()),
                         (count, old_all_fail.sum(), post_all_fail.sum()),
                         (1, old_fail.any(), post_fail.any()),
                         (baseline_safe.sum(), 0, (baseline_safe & post_fail).sum()),
                         (old_fail.sum(), 0, (old_fail & ~post_fail).sum()))
    return out


def summarize_log_sums(values, replicates, seed):
    # [log, averaging scheme, metric, (denominator, baseline, target)]
    values = np.stack(values)
    total = values.sum(axis=0)
    rng = np.random.default_rng(seed)
    if values.shape[0] > 1 and replicates:
        cluster_draws = rng.multinomial(len(values), np.full(len(values), 1 / len(values)), size=replicates)
        boot = (cluster_draws @ values.reshape(len(values), -1)).reshape((replicates,) + total.shape)
    else:
        boot = None
    result = {}
    for averaging, name in enumerate(("pooled", "equal_scene")):
        output = {}
        for i, key in enumerate(METRICS):
            n, b, p = total[averaging, i]
            valid_logs = int(np.count_nonzero(values[:, averaging, i, 0]))
            ci, valid_replicates = None, 0
            if boot is not None and valid_logs >= 2:
                den, before, after = boot[:, averaging, i, :].T
                valid = den > 0
                valid_replicates = int(valid.sum())
                if valid_replicates:
                    ci = np.quantile((after[valid] - before[valid]) / den[valid], [0.025, 0.975]).tolist()
            output[key] = dict(denominator=int(n), baseline=float(b/n) if n else None,
                               current=float(p/n) if n else None, delta=float((p-b)/n) if n else None,
                               baseline_sum=float(b), current_sum=float(p), delta_log_ci95=ci,
                               n_logs=valid_logs, valid_bootstrap_replicates=valid_replicates)
        result[name] = output
    return result


def reduce_round(args, ref, target_round):
    base_dir = args.eval_root / "round_000" / "scenes"
    target_dir = args.eval_root / f"round_{target_round:03d}" / "scenes"
    for folder in (base_dir, target_dir):
        files = {p.stem for p in folder.glob("*.npz")}
        if files != ref.keys():
            raise ValueError(f"{folder}: missing {sorted(ref.keys()-files)[:5]}, extra {sorted(files-ref.keys())[:5]}")
    outdir = args.output / f"round_{target_round:03d}"
    outdir.mkdir(parents=True, exist_ok=True)
    by_log = defaultdict(dict)
    group_counts = defaultdict(Counter)
    membership_hash = hashlib.sha256()
    checkpoints = defaultdict(set)
    group_frequencies = Counter()
    designs = {PRIMARY: (4, slice(None)), HOLDOUT: (3, slice(3, 4))}
    with TemporaryDirectory(prefix="summary-", dir=outdir) as tmpname:
        tmp = Path(tmpname)
        with gzip.open(tmp/"per_scene.csv.gz", "wt", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["token", "log", "baseline_safe64", "group", "winner", "design", "role",
                             "member_goals", "winner_overlap"] +
                            [f"{k}_{suffix}" for k in METRICS for suffix in ("n", "baseline_sum", "current_sum")])
            for token, declared_safety in sorted(ref.items()):
                base = load_scene(base_dir/f"{token}.npz", 0)
                target = load_scene(target_dir/f"{token}.npz", target_round)
                verify_pair(token, base, target)
                actual_count = int(base["safe"][0].sum())
                if actual_count != declared_safety:
                    raise ValueError(f"{token}: official baseline {declared_safety}, replay {actual_count}")
                group = group_name(declared_safety)
                group_frequencies[group] += 1
                for r, s in ((0, base), (target_round, target)):
                    checkpoints[r].add(s["checkpoint_sha256"])
                    if len(checkpoints[r]) != 1:
                        raise ValueError(f"Mixed checkpoint identities in round {r}")
                for design, (prefix, draws) in designs.items():
                    for role, mask in memberships(base, prefix).items():
                        if design == HOLDOUT and role not in ("eligible_original_all_safe", "eligible_mixed_nonwinner"):
                            continue
                        membership_hash.update(f"{token}|{design}|{role}|".encode()+np.packbits(mask).tobytes())
                        obs = observe(base, target, mask, draws)
                        nonempty = obs[:, 0] > 0
                        per_scene = np.zeros_like(obs)
                        per_scene[nonempty] = obs[nonempty] / obs[nonempty, :1]
                        stacked = np.stack((obs, per_scene))
                        count, overlap = int(mask.sum()), int(mask[base["winner"]])
                        writer.writerow([token, base["log_name"], declared_safety, group, base["winner"], design,
                                         role, count, overlap, *obs.ravel().tolist()])
                        for scope in ("all", group):
                            key = scope, design, role
                            log = base["log_name"]
                            if log not in by_log[key]:
                                by_log[key][log] = np.zeros_like(stacked)
                            by_log[key][log] += stacked
                            c = group_counts[key]
                            c["scenes"] += 1
                            c["scenes_with_members"] += int(count > 0)
                            c["goals"] += count
                            c["goals_also_winner"] += overlap
        groups = {}
        for (scope, design, role), tally in by_log.items():
            group_output = groups.setdefault(scope, {}).setdefault(design, {})
            group_output[role] = dict(group_counts[(scope, design, role)])
            # Identical resampling for all roles of a stratum and all checkpoints.
            group_output[role].update(summarize_log_sums(
                [tally[k] for k in sorted(tally)], args.bootstrap, args.seed + GROUPS.index(scope)))
        group_counts_observed = dict(sorted(group_frequencies.items()))
        summary = dict(split="NAVSIM v1 navtest", scenes=len(ref), target_round=target_round,
                       baseline_ckpt=next(iter(checkpoints[0])), target_ckpt=next(iter(checkpoints[target_round])),
                       source_safety_table=str(args.official_safe), group_scene_counts=group_counts_observed,
                       membership_sha256=membership_hash.hexdigest(), bootstrap_seed=args.seed,
                       bootstrap_replicates=args.bootstrap, groups=groups, definitions={
                           "difficulty": "Safety count across all 64 slots in the frozen official deployment (draw 0).",
                           "safety": "NC=DAC=TTC=1 across simulated trajectory; all rates and EP/PDMS in [0,1].",
                           "winner_all64": "One frozen supervised WTA winner over all 64 slots, including ineligible goals.",
                           "eligible_original_all_safe": "Eligible frozen goal with passing safety in every membership draw; can overlap winner.",
                           "all_slots_original_all_safe": "All 64 evaluated for membership, including ineligible goals.",
                           "eligible_mixed_nonwinner": "Eligible frozen non-WTA slot with both >=1 current Experiment A positive and >=1 unsafe trajectory in membership draws. A safe but off-target trajectory is neutral.",
                           PRIMARY: "Baseline draws 0..3 select groups. Models evaluated with identical draws 0..3. Transitions condition on same-noise observed baseline and are descriptive.",
                           HOLDOUT: "Auxiliary; select using frozen draws 0..2 and evaluate both models only on unused draw 3; membership differs from the primary four-draw groups.",
                           "pooled": "Numerator and denominator summed across scenes; trajectory metrics weight each goal-draw equally, any_failure_goal weights goals, any_failure_scene weights nonempty scenes.",
                           "equal_scene": "First average inside each nonempty scene, then average over scenes with a defined denominator.",
                           "cadence": "ADE is planned XY distance to expert averaged over 8 poses; plan/sim errors are 4s distances to the slot's fixed goal in metres; plan heading is absolute wrapped error in degrees.",
                           "transitions": "Conditional transition denominators refer to eval draws, not membership draws; baseline transition numerators are zero by definition.",
                           "uncertainty": "Paired 95% percentile CI of current-minus-baseline; resample whole driving logs with replacement inside each displayed stratum. No CI with <2 contributing logs."
                       })
        (tmp/"summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2)+"\n", encoding="utf-8")
        os.replace(tmp/"per_scene.csv.gz", outdir/"per_scene.csv.gz")
        os.replace(tmp/"summary.json", outdir/"summary.json")
    print(f"round={target_round} scenes={len(ref)} safety_groups={group_counts_observed} output={outdir}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-root", type=Path, required=True)
    p.add_argument("--official-safe", type=Path, required=True, help="Official deployment CSV with token,num_safe")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rounds", nargs="+", type=int, default=[25, 50, 100])
    p.add_argument("--expected-scenes", type=int, default=12146)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20261125)
    args = p.parse_args()
    if len(set(args.rounds)) != len(args.rounds) or min(args.rounds) <= 0 or min(args.bootstrap, args.seed) < 0:
        p.error("Use distinct positive checkpoint rounds and nonnegative bootstrap settings.")
    ref = reference_table(args.official_safe, args.expected_scenes)
    for r in args.rounds:
        reduce_round(args, ref, r)


if __name__ == "__main__":
    main()
