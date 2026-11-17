"""Paired NAVSIM-v1 metrics for fixed banks of FM1 proposals."""

import numpy as np
from scipy.spatial.distance import pdist


_COMPONENTS = ("score", "nc", "dac", "ep", "ttc", "comfort")
_PRIMARY = ("k1_pdm", "mean_pdm", "good_fraction", "hit_at_64", "oracle_at_64",
            "selected_pdm", "oracle_minus_selected", "pair_ade_m", "pair_fde_m")


def scene_metrics(scores, trajectories, selected_index):
    """Measure raw PDMS in [0,1] and pairwise XY distances in metres for one scene."""
    poses = np.asarray(trajectories, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[0] < 1 or poses.shape[1] < 1 or poses.shape[2] != 3:
        raise ValueError(f"Expected trajectories [K,T,3], got {poses.shape}")
    if not np.isfinite(poses).all():
        raise ValueError("Nonfinite candidate trajectories")
    k = poses.shape[0]
    i = int(selected_index)
    if not 0 <= i < k:
        raise ValueError(f"Selected index {i} outside candidate bank of size {k}")
    values = {key: np.asarray(scores[key]) for key in _COMPONENTS}
    if any(v.shape != (k,) or not np.isfinite(v).all() or (v < 0).any() or (v > 1).any()
           for v in values.values()):
        raise ValueError("Expected one finite NAVSIM-v1 score in [0,1] per candidate and component")
    pdm = values["score"]
    good = (pdm >= 0.90) & (values["nc"] == 1) & (values["dac"] == 1)
    xy = poses[..., :2]
    # scipy.pdist lists each unordered pair exactly once. Average over times for ADE.
    distances = [pdist(step).mean() for step in xy.transpose(1, 0, 2)] if k >= 2 else None
    row = {
        "selected_index": i, "k1_pdm": float(pdm[0]), "mean_pdm": float(pdm.mean(dtype=np.float64)),
        "selected_pdm": float(pdm[i]), "oracle_minus_selected": float(pdm.max()) - float(pdm[i]),
        "selected_good": int(good[i]), "n_good": int(good.sum()), "good_fraction": float(good.mean()),
        "all_low": int(pdm.max() < 0.60), "all_zero": int(pdm.max() == 0),
        "pdm_std": float(pdm.std(dtype=np.float64)), "pdm_range": float(pdm.max()) - float(pdm.min()),
        "pair_ade_m": float(np.mean(distances)) if distances is not None else None,
        "pair_fde_m": float(distances[-1]) if distances is not None else None,
    }
    for metric in _COMPONENTS[1:]:
        v = values[metric]
        row[f"k1_{metric}"] = float(v[0])
        row[f"selected_{metric}"] = float(v[i])
        row[f"mean_{metric}"] = float(v.mean(dtype=np.float64))
    for prefix in sorted({n for n in (1, 4, 16, 64, k) if n <= k}):
        row[f"hit_at_{prefix}"] = int(good[:prefix].any())
        row[f"oracle_at_{prefix}"] = float(pdm[:prefix].max())
    return row


def summarize_policies(rows, *, bootstrap_samples=10000, bootstrap_seed=19):
    """Aggregate scenes equally and bootstrap paired NFT-minus-baseline changes by driving log."""
    if bootstrap_samples < 0 or not rows.get("baseline"):
        raise ValueError("Expected baseline scene rows and a nonnegative bootstrap sample count")
    tokens = [row["token"] for row in rows["baseline"]]
    logs = [row["log"] for row in rows["baseline"]]
    if len(set(tokens)) != len(tokens):
        raise ValueError("Duplicate baseline scene tokens")
    fields = [key for key in rows["baseline"][0] if key not in {"token", "log", "policy", "selected_index"}]
    _, log_idx = np.unique(logs, return_inverse=True)
    n_logs = int(log_idx.max()) + 1
    count_per_log = np.bincount(log_idx, minlength=n_logs)
    # Same bootstrap draws for every policy and metric. Each sampled log contributes
    # all its scenes, preserving scene weighting even when log lengths differ.
    if bootstrap_samples:
        rng = np.random.default_rng(bootstrap_seed)
        log_weights = rng.multinomial(n_logs, np.full(n_logs, 1 / n_logs), size=bootstrap_samples)
        boot_sizes = log_weights @ count_per_log

    summary, arrays = {}, {}
    for label, items in rows.items():
        keyed = {r["token"]: r for r in items}
        if len(keyed) != len(items) or keyed.keys() != set(tokens):
            raise ValueError(f"Mismatched or duplicate scene tokens for {label}")
        ordered = [keyed[t] for t in tokens]
        if any(r["policy"] != label or r["log"] != log for r, log in zip(ordered, logs)):
            raise ValueError(f"Scene log or policy mismatch for {label}")
        data = {k: np.array([np.nan if r[k] in (None, "") else float(r[k]) for r in ordered])
                for k in fields}
        arrays[label] = data
        summary[label] = {k: float(v.mean()) if np.isfinite(v).all() else None for k, v in data.items()}
        summary[label]["good_candidate_count"] = int(data["n_good"].sum())
        summary[label]["scenes_with_any_good"] = int(np.count_nonzero(data["n_good"]))
        summary[label]["scenes_all_low"] = int(data["all_low"].sum())
        summary[label]["scenes_all_zero"] = int(data["all_zero"].sum())
    baseline = arrays["baseline"]
    paired = {}
    for label, policy_data in arrays.items():
        if label == "baseline":
            continue
        differences = {k: v - baseline[k] for k, v in policy_data.items()}
        intervals = {}
        if bootstrap_samples:
            for k in _PRIMARY:
                if k not in differences or not np.isfinite(differences[k]).all():
                    continue
                log_sums = np.bincount(log_idx, weights=differences[k], minlength=n_logs)
                bootstrap_means = (log_weights @ log_sums) / boot_sizes
                intervals[k] = np.quantile(bootstrap_means, [0.025, 0.975]).tolist()
        paired[label] = {
            "n_scenes": len(tokens), "n_logs": n_logs,
            "delta_nft_minus_baseline": {k: float(d.mean()) if np.isfinite(d).all() else None
                                         for k, d in differences.items()},
            "ci95_log_bootstrap": intervals,
            "gained_any_good_scenes": int(((baseline["n_good"] == 0) & (policy_data["n_good"] > 0)).sum()),
            "lost_all_good_scenes": int(((baseline["n_good"] > 0) & (policy_data["n_good"] == 0)).sum()),
        }
    return {**summary, "paired": paired, "bootstrap": {"unit": "log", "samples": bootstrap_samples,
                                                       "seed": bootstrap_seed, "n_logs": n_logs}}
