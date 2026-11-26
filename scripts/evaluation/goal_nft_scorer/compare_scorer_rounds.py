"""Compute log-paired intervals for E6 scorer checkpoints on identical archived E4 trajectories."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

METRICS = ("selected_pdm", "selected_ep", "selected_safe", "selected_nc", "selected_dac", "selected_ttc")
FROZEN = ("log", "baseline_num_safe", "plans_sha256", "noise_sha256", "slot_E4_archived",
          "candidate_safe_fraction", "safe_hit_at_64", "oracle_at_64")
PAIRS = ((25, 50), (25, 100), (50, 100))


def load_verified(directory, other):
    summary = json.loads((directory / "summary.json").read_bytes())
    if summary["diagnostic"] or (summary["scenes"], summary["driving_logs"]) != (12146, 136):
        raise ValueError("Expected the full official navtest set")
    with (directory / "per_scene.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    records = {row["token"]: row for row in rows}
    if len(records) != len(rows) or len(records) != 12146:
        raise ValueError("Incomplete or duplicate scene tokens")
    keys = sorted(records)
    if other is not None:
        if keys != sorted(other) or any(records[t][k] != other[t][k] for t in keys for k in FROZEN):
            raise ValueError("The three checkpoints used different candidates, official metrics, scenes or noise")
    matrix = np.array([[float(records[t][k]) for k in METRICS] for t in keys])
    if (not np.isfinite(matrix).all() or matrix.min() < 0 or matrix.max() > 1.00001
            or not np.allclose(100 * matrix.mean(0), [summary["deployment"]["E4"]["all"]["candidate"][k] for k in METRICS], atol=1e-9, rtol=0)):
        raise ValueError("Per-scene selections do not reproduce the certified summary")
    return records, matrix, summary


def calculate(root):
    matrices = {}
    reference = None
    provenance = {}
    for rnd in (25, 50, 100):
        directory = root / ("navtest_v1_paired" if rnd == 100 else f"navtest_v1_paired_r{rnd:03}")
        records, matrices[rnd], s = load_verified(directory, reference)
        if reference is None:
            reference = records
        assert s["round"] == rnd
        provenance[rnd] = {"checkpoint_sha256": s["checkpoint_sha256"],
                           "per_scene_sha256": hashlib.sha256((directory / "per_scene.csv").read_bytes()).hexdigest()}
    keys = sorted(reference)
    logs = np.array([reference[t]["log"] for t in keys])
    safe = np.array([int(reference[t]["baseline_num_safe"]) for t in keys])
    groups = {"all": safe >= 0, "0": safe == 0, "1-4": (safe >= 1) & (safe <= 4),
              "5-16": (safe >= 5) & (safe <= 16), "17-64": safe >= 17}
    result = {f"R{before}_to_R{after}": {} for before, after in PAIRS}
    for group_i, (group, mask) in enumerate(groups.items()):
        group_logs, inverse, sizes = np.unique(logs[mask], return_inverse=True, return_counts=True)
        rng = np.random.default_rng(20261125 + group_i)
        weights = rng.multinomial(len(group_logs), np.full(len(group_logs), 1 / len(group_logs)), size=10000)
        for before, after in PAIRS:
            differences = 100 * (matrices[after][mask] - matrices[before][mask])
            totals = np.zeros((len(group_logs), len(METRICS)))
            np.add.at(totals, inverse, differences)
            quantiles = np.quantile((weights @ totals) / (weights @ sizes)[:, None], [.025, .975], axis=0)
            result[f"R{before}_to_R{after}"][group] = dict(scenes=len(differences), driving_logs=len(group_logs),
                before=dict(zip(METRICS, (100*matrices[before][mask].mean(0)).tolist())),
                after=dict(zip(METRICS, (100*matrices[after][mask].mean(0)).tolist())),
                delta_points=dict(zip(METRICS, differences.mean(0).tolist())),
                ci95_points=dict(zip(METRICS, quantiles.T.tolist())))
    return dict(scenes=len(keys), driving_logs=len(set(logs)), bootstrap=10000,
                method="Matched driving-log resampling with replacement within each group; scene-weighted means, percentile 95% intervals.",
                checkpoint_provenance=provenance, comparisons=result)


if __name__ == "__main__":
    print(json.dumps(calculate(Path(sys.argv[1])), allow_nan=False, separators=(",",":")))
