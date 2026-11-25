"""Direct paired comparisons of NFT checkpoints, using the certified per-scene navtest CSVs."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROUNDS = (25, 50, 100)
DEPLOY = ("selected_pdm", "selected_ep", "selected_safe", "candidate_safe_fraction", "safe_hit_at_64", "oracle_at_64")
PRIMARY = "fixed_4_eval_same_4"
INDEPENDENT = "fixed_first_3_eval_independent_fourth"
GOALS = {
    (PRIMARY, "winner_all64"): ("safe", "ade_expert_m"),
    (INDEPENDENT, "eligible_mixed_nonwinner"): ("safe", "plan_goal_error_m"),
    (INDEPENDENT, "eligible_original_all_safe"): ("safe",),
}
SCOPES = ("all", "0", "1-4", "5-16", "17-64")


def bucket(n):
    return "0" if n == 0 else "1-4" if n <= 4 else "5-16" if n <= 16 else "17-64"


def direct_pairs(mass, totals, log_index, draws):
    # For each resampled log, carry all its scenes and all checkpoints together.
    denom = np.bincount(log_index, weights=mass, minlength=draws.shape[1])
    numer = np.stack([np.bincount(log_index, weights=total, minlength=len(denom)) for total in totals], axis=1)
    valid = (draws @ denom) > 0
    estimate = numer.sum(axis=0) / denom.sum()
    report = {}
    for i, j in ((0, 1), (1, 2), (0, 2)):
        dtotal = numer[:, j] - numer[:, i]
        d = draws[valid] @ dtotal / (draws[valid] @ denom)
        ci = np.quantile(d, [.025, .975]).tolist() if (denom > 0).sum() >= 2 else None
        report[f"{ROUNDS[i]}_to_{ROUNDS[j]}"] = dict(delta=float(dtotal.sum() / denom.sum()), ci95=ci)
    return dict(round_mean=dict(zip(map(str, ROUNDS), estimate.tolist())), comparisons=report,
                n=int(denom.sum()), scenes=int((mass > 0).sum()), logs=int((denom > 0).sum()),
                effective_bootstrap_draws=int(valid.sum()))


def run(root, output, replicates, seed):
    deployment = root / "deployment64"
    dep_summary = json.loads((deployment / "summary.json").read_text())
    if dep_summary["scenes"] != 12146:
        raise ValueError("A full deployment report is required")
    details, reports = {}, {}
    for step in ROUNDS:
        r = f"round_{step:03d}"
        with (deployment / (r + "_per_scene.csv")).open(newline="") as f:
            rows = list(csv.DictReader(f))
        per = {s["token"]: s for s in rows}
        if len(per) != len(rows) or len(per) != 12146:
            raise ValueError(f"{r}: deployment file has duplicates or missing scenes")
        details[step] = per
        group_dir = root / "goal_groups" / r
        reports[step] = json.loads((group_dir / "summary.json").read_text())
        if reports[step]["target_round"] != step or reports[step]["scenes"] != len(rows):
            raise ValueError(f"{r}: group report mismatch")
    if len({s["membership_sha256"] for s in reports.values()}) != 1:
        raise ValueError("Checkpoint comparisons require identical frozen memberships")
    if len({s["baseline_ckpt"] for s in reports.values()}) != 1:
        raise ValueError("Checkpoint comparisons require identical baselines")
    tokens = sorted(details[25])
    tokens_set = set(tokens)
    rows_idx = {t: i for i, t in enumerate(tokens)}
    logs = np.asarray([details[25][t]["log"] for t in tokens])
    safe_counts = np.asarray([int(details[25][t]["baseline_num_safe"]) for t in tokens])
    groups = np.asarray([bucket(n) for n in safe_counts])
    kinds = {}
    for key in DEPLOY:
        kinds["deployment/" + key] = ("deployment", key)
    for (design, role), keys in GOALS.items():
        for key in keys:
            kinds[role + "/" + key] = (design, role, key)
    masses = {name: np.full(len(tokens), -1.) for name in kinds}
    targets = {name: np.full((3, len(tokens)), np.nan) for name in kinds}
    pretrain = {name: np.full(len(tokens), np.nan) for name in kinds}
    for n_stage, step in enumerate(ROUNDS):
        r = f"round_{step:03d}"
        per = details[step]
        if per.keys() != tokens_set:
            raise ValueError(f"{r}: deployment token sets differ")
        for i, t in enumerate(tokens):
            if logs[i] != per[t]["log"] or safe_counts[i] != int(per[t]["baseline_num_safe"]):
                raise ValueError(f"{r}: mismatched scene {t}")
        for key in DEPLOY:
            name = "deployment/" + key
            masses[name].fill(1)
            targets[name][n_stage] = [float(per[t][key]) for t in tokens]
        seen = defaultdict(set)
        with gzip.open(root / "goal_groups" / r / "per_scene.csv.gz", "rt", newline="") as stream:
            for row in csv.DictReader(stream):
                unit = (row["design"], row["role"])
                if unit not in GOALS:
                    continue
                token = row["token"]
                i = rows_idx[token]
                if (row["log"] != logs[i] or row["group"] != groups[i] or token in seen[unit]
                        or int(row["baseline_safe64"]) != safe_counts[i]):
                    raise ValueError(f"{r}: duplicate or inconsistent {unit} for {token}")
                seen[unit].add(token)
                for key in GOALS[unit]:
                    name = row["role"] + "/" + key
                    n = float(row[key + "_n"])
                    b = float(row[key + "_baseline_sum"])
                    if n_stage == 0:
                        masses[name][i] = n
                        pretrain[name][i] = b
                    elif masses[name][i] != n or pretrain[name][i] != b:
                        raise ValueError(f"{r}: unpaired denominator or baseline for {token} {name}")
                    targets[name][n_stage, i] = float(row[key + "_current_sum"])
        if any(seen[unit] != tokens_set for unit in GOALS):
            raise ValueError(f"{r}: incomplete group CSV")
    if any((mass < 0).any() or not np.isfinite(targets[name]).all() for name, mass in masses.items()):
        raise ValueError("Incomplete paired metric arrays")
    by_scope = {}
    for scope in SCOPES:
        mask = np.ones(len(tokens), bool) if scope == "all" else groups == scope
        unique, log_i = np.unique(logs[mask], return_inverse=True)
        rng = np.random.default_rng(seed + SCOPES.index(scope))
        draws = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=replicates)
        scope_values = {}
        for name, descriptor in kinds.items():
            denom, totals = masses[name][mask], targets[name][:, mask]
            if not denom.sum():
                continue
            metric = descriptor[-1]
            scale = 1 if metric.endswith("_m") else 100
            for scheme in ("pooled", "equal_scene"):
                if scheme == "equal_scene" and descriptor[0] == "deployment":
                    continue
                if scheme == "pooled":
                    d, y = denom, totals
                else:
                    d = (denom > 0).astype(float)
                    y = np.divide(totals, denom, out=np.zeros_like(totals), where=denom > 0)
                result = direct_pairs(d, y * scale, log_i, draws)
                for step in ROUNDS:
                    if descriptor[0] == "deployment":
                        ref = dep_summary["rounds"][f"round_{step:03d}"]["groups"][scope]["metrics_0_100"][metric]
                    else:
                        design, role, field = descriptor
                        ref = reports[step]["groups"][scope][design][role][scheme][field]["current"] * scale
                    if not np.isclose(result["round_mean"][str(step)], ref, rtol=0, atol=1e-8):
                        raise ValueError(f"Published report mean differs at round {step}, {name}, {scheme}, {scope}")
                result["unit"] = "m" if scale == 1 else "points_0_100"
                scope_values.setdefault(name, {})[scheme] = result
        by_scope[scope] = scope_values
    report = dict(rounds=ROUNDS, scenes=len(tokens), logs=int(len(set(logs))), bootstrap_replicates=replicates,
                  seed=seed, paired_unit="driving log; all three checkpoints share each draw",
                  intervals="pointwise percentile 95%, no multiple-comparison adjustment",
                  memberships=reports[25]["membership_sha256"], scopes=by_scope)
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    tmp.replace(output)
    for name, entry in by_scope["all"].items():
        stats = entry["pooled"]
        print(name, json.dumps(stats["round_mean"], separators=(",", ":")), end=" ")
        for pair, item in stats["comparisons"].items():
            print(f'{pair}={item["delta"]:+.5f}[{item["ci95"][0]:+.5f},{item["ci95"][1]:+.5f}]', end=" ")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261125)
    args = parser.parse_args()
    run(args.eval_root, args.output or args.eval_root / "round_comparisons.json", args.bootstrap, args.seed)
