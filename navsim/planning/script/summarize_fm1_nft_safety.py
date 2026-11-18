"""Compare matched expert-control and treatment FM1 checkpoints on fixed navtest safety strata."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np


ROUNDS = ("round_025", "round_050", "round_100")
K = 64
STRATA = {"1-4": (1, 4), "5-16": (5, 16), "0": (0, 0), "17-64": (17, 64), "all": (0, 64)}


def load_bank(directory, labels, *, quality=None):
    summary = json.loads((directory / "summary.json").read_text())
    cfg = summary["configuration"]
    if cfg["split"] != "navtest" or cfg["num_candidates"] != K:
        raise ValueError(f"Expected K=64 navtest results in {directory}")
    if not set(labels).issubset(cfg["policies"]):
        raise ValueError(f"Missing one of {labels} in {directory}")

    log_by_token = {}
    with gzip.open(directory / "scenes.csv.gz", "rt", newline="") as f:
        for row in csv.DictReader(f):
            if row["policy"] == "baseline":
                token = row["token"]
                if token in log_by_token:
                    raise ValueError(f"Duplicate baseline row for {token} in {directory}")
                log_by_token[token] = row["log"]
    tokens = sorted(log_by_token)
    if not tokens or len(tokens) != summary["scene_count"]:
        raise ValueError(f"Missing scene rows in {directory}")
    row_index = {token: i for i, token in enumerate(tokens)}
    counts = {label: np.empty(len(tokens), dtype=np.int16) for label in labels}
    if quality is not None:
        for label in labels:
            quality[label] = np.empty((len(tokens), 2), dtype=np.float64)
    seen = np.zeros(len(tokens), dtype=bool)
    baseline_masks = np.empty((len(tokens), K // 8), dtype=np.uint8)
    for shard in sorted(directory.glob("rank-*/candidates-*.npz")):
        with np.load(shard, allow_pickle=False) as raw:
            rows = np.array([row_index[token] for token in raw["tokens"]], dtype=np.intp)
            if len(set(rows)) != len(rows) or seen[rows].any():
                raise ValueError(f"Duplicate candidate rows in {shard}")
            seen[rows] = True
            keys = list(raw["score_keys"])
            policies = list(raw["policies"])
            if policies != cfg["policies"]:
                raise ValueError(f"Policy labels differ from the configuration in {shard}")
            scores = raw["scores"]
            if scores.shape != (len(rows), len(policies), K, len(keys)):
                raise ValueError(f"Unexpected score array shape in {shard}: {scores.shape}")
            for label in labels:
                cols = np.take(scores[:, policies.index(label)], [keys.index(k) for k in ("nc", "dac", "ttc")], axis=-1)
                if not np.isfinite(cols).all() or np.any((cols < 0) | (cols > 1)):
                    raise ValueError(f"Invalid safety scores in {shard} for {label}")
                safe = (cols == 1).all(axis=-1)
                counts[label][rows] = safe.sum(axis=-1)
                if quality is not None:
                    values = np.take(scores[:, policies.index(label)], [keys.index("ep"), keys.index("score")], axis=-1)
                    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
                        raise ValueError(f"Invalid EP or PDMS in {shard} for {label}")
                    quality[label][rows] = values.mean(axis=1, dtype=np.float64)
                if label == "baseline":
                    baseline_masks[rows] = np.packbits(safe, axis=-1)
    if not seen.all():
        raise ValueError(f"Missing candidate rows for {(~seen).sum()} scenes in {directory}")
    return cfg, log_by_token, counts, baseline_masks


def rates(count):
    return {"safe_fraction_pct": float(count.mean() * 100 / K),
            "safe_hit_at_64_pct": float((count > 0).mean() * 100)}


def paired_changes(control, treatment, log_index, bootstrap_weights):
    fraction = (treatment - control) * (100.0 / K)
    hit = ((treatment > 0).astype(int) - (control > 0)) * 100.0
    ci = {}
    if bootstrap_weights is not None:
        log_sums = np.column_stack([np.bincount(log_index, weights=d) for d in (fraction, hit)])
        sample_sizes = bootstrap_weights @ np.bincount(log_index)
        draws = (bootstrap_weights @ log_sums) / sample_sizes[:, None]
        bounds = np.quantile(draws, [0.025, 0.975], axis=0)
        ci = dict(zip(("safe_fraction_pp", "safe_hit_at_64_pp"), bounds.T.tolist()))
    return {"safe_fraction_pp": float(fraction.mean()), "safe_hit_at_64_pp": float(hit.mean()),
            "ci95_paired_by_log_pp": ci, "gained_safe_hit_scenes": int((hit > 0).sum()),
            "lost_safe_hit_scenes": int((hit < 0).sum()),
            "more_safe_candidates_scenes": int((fraction > 0).sum()),
            "fewer_safe_candidates_scenes": int((fraction < 0).sum())}


def summarize(grouping_dir, control_dir, treatment_dir, bootstrap_samples, rounds=ROUNDS, treatment_label="safety25",
              control_label="expert", include_quality=False):
    if not control_label.strip() or not treatment_label.strip() or control_label == treatment_label:
        raise ValueError("Control and treatment labels must be nonempty and distinct")
    g, logs, group, _ = load_bank(grouping_dir, ("baseline",))
    policies = ("baseline", *rounds)
    control_quality = {} if include_quality else None
    treatment_quality = {} if include_quality else None
    c, control_logs, control, base_c = load_bank(control_dir, policies, quality=control_quality)
    t, treatment_logs, treatment, base_t = load_bank(treatment_dir, policies, quality=treatment_quality)
    for key in ("base_checkpoint", "agent_config", "data_root", "metric_cache", "inference_steps", "noise_std"):
        if not (g[key] == c[key] == t[key]):
            raise ValueError(f"Different {key} across evaluation runs")
    if g["seed"] == c["seed"] or c["seed"] != t["seed"]:
        raise ValueError("Grouping needs a separate seed; control and treatment must share their measurement seed")
    if logs != control_logs or logs != treatment_logs:
        raise ValueError("Evaluation directories differ in scene tokens or driving-log IDs")
    if not np.array_equal(base_c, base_t):
        raise ValueError("Baseline candidate safety flags differ in the two same-seed measurement runs")
    log_names = np.array([logs[token] for token in sorted(logs)])
    report = {"grouping_dir": str(grouping_dir.resolve()), "control_dir": str(control_dir.resolve()),
              "treatment_dir": str(treatment_dir.resolve()), "grouping_seed": g["seed"], "evaluation_seed": c["seed"],
              "K": K, "safety": "NC == 1 and DAC == 1 and TTC == 1",
              "grouping": "Count of safe candidates among the 64 original FM1 draws from the independent grouping seed",
              "bootstrap": {"unit": "driving log within stratum", "samples": bootstrap_samples, "seed": 19},
              "strata": {}}
    if include_quality:
        report["quality"] = "EP and PDMS on [0,1], averaged over all 64 candidates per scene and then over the fixed stratum. Baseline uses the control measurement run."
    for name, (lo, hi) in STRATA.items():
        mask = (group["baseline"] >= lo) & (group["baseline"] <= hi)
        names, idx = np.unique(log_names[mask], return_inverse=True)
        entry = {"scenes": int(mask.sum()), "driving_logs": len(names), "rounds": {}}
        report["strata"][name] = entry
        if not mask.any():
            continue
        entry["baseline"] = rates(control["baseline"][mask])
        if include_quality:
            entry["baseline"]["mean_ep"], entry["baseline"]["mean_pdms"] = control_quality["baseline"][mask].mean(axis=0).tolist()
        n = len(names)
        weights = None
        if n >= 2 and bootstrap_samples:
            weights = np.random.default_rng(19).multinomial(n, np.full(n, 1 / n), size=bootstrap_samples)
        for round_name in rounds:
            a, b = control[round_name][mask], treatment[round_name][mask]
            delta_label = f"{treatment_label}_minus_{control_label}"
            row = entry["rounds"][round_name] = {
                control_label: rates(a),
                treatment_label: rates(b),
                delta_label: paired_changes(a, b, idx, weights),
            }
            if include_quality:
                qa = control_quality[round_name][mask]
                qb = treatment_quality[round_name][mask]
                for label, values in ((control_label, qa), (treatment_label, qb), (delta_label, qb - qa)):
                    row[label]["mean_ep"], row[label]["mean_pdms"] = values.mean(axis=0).tolist()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("grouping-dir", "control-dir", "treatment-dir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--rounds", nargs="+", choices=ROUNDS, default=ROUNDS,
                        help="Compare the specified checkpoint rounds in both measurement runs")
    parser.add_argument("--treatment-label", default="safety25",
                        help="Name for the treatment in the JSON report and table")
    parser.add_argument("--control-label", default="expert", help="Name for the control in the JSON report and table")
    parser.add_argument("--include-quality", action="store_true",
                        help="Report mean EP and PDMS on [0,1] over all 64 candidates in each fixed stratum")
    args = parser.parse_args()
    if not args.treatment_label.strip() or not args.control_label.strip() or args.treatment_label == args.control_label:
        parser.error("--treatment-label and --control-label must be nonempty and distinct")
    if args.bootstrap_samples < 0:
        parser.error("--bootstrap-samples must be nonnegative")
    report = summarize(args.grouping_dir, args.control_dir, args.treatment_dir, args.bootstrap_samples,
                       rounds=args.rounds, treatment_label=args.treatment_label, control_label=args.control_label,
                       include_quality=args.include_quality)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.output)
    pair = f"({args.control_label} -> {args.treatment_label}, delta pp)"
    print(f"stratum  scenes  round      safe % {pair}    SafeHit@64 % {pair}    gained/lost hits")
    for name, entry in report["strata"].items():
        for round_name, row in entry["rounds"].items():
            a, b = row[args.control_label], row[args.treatment_label]
            d = row[f"{args.treatment_label}_minus_{args.control_label}"]
            print(f"{name:>7} {entry['scenes']:7d}  {round_name}     "
                  f"{a['safe_fraction_pct']:6.2f} -> {b['safe_fraction_pct']:6.2f} ({d['safe_fraction_pp']:+.2f})"
                  f"                   {a['safe_hit_at_64_pct']:6.2f} -> {b['safe_hit_at_64_pct']:6.2f} "
                  f"({d['safe_hit_at_64_pp']:+.2f})         {d['gained_safe_hit_scenes']}/{d['lost_safe_hit_scenes']}")
    if args.include_quality:
        trio = f"(FM1 / {args.control_label} / {args.treatment_label})"
        print(f"stratum  scenes  round      mean EP {trio}    mean PDMS {trio}    [0,1], all 64")
        for name, entry in report["strata"].items():
            for round_name, row in entry["rounds"].items():
                models = (entry["baseline"], row[args.control_label], row[args.treatment_label])
                ep = " / ".join(f"{m['mean_ep']:.4f}" for m in models)
                pdms = " / ".join(f"{m['mean_pdms']:.4f}" for m in models)
                print(f"{name:>7} {entry['scenes']:7d}  {round_name}     {ep}    {pdms}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
