"""Summarize the ordinary native 64-goal deployment draw on complete NAVSIM v1 navtest."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


OFFICIAL = {
    "pdm": "score", "ep": "ego_progress", "nc": "no_at_fault_collisions",
    "dac": "drivable_area_compliance", "ttc": "time_to_collision_within_bound",
}
METRICS = [*("selected_" + k for k in OFFICIAL), "selected_safe", "candidate_mean_pdm",
           "candidate_mean_ep", "candidate_safe_fraction", "safe_hit_at_64", "all_unsafe_at_64",
           "high_pdm_fraction", "high_pdm_hit_at_64", "oracle_at_64", "oracle_minus_selected"]
GROUPS = ("all", "0", "1-4", "5-16", "17-64")
REPLAY_KINDS = ("e2e", "archived")
GEOMETRY_COUNTS = ("replay_xy_over_5mm_candidates", "replay_xy_over_original_tolerance_candidates",
                   "replay_yaw_over_007rad_candidates", "replay_raw_yaw_wrap_count")
GEOMETRY_MAXIMA = ("replay_max_xy_error_m", "replay_max_raw_yaw_error_rad",
                   "replay_max_circular_yaw_error_rad")
DEFAULT_WORK = (Path("/mnt/workspace/roa7sgh/DrivoR/exp/ke/training_drivoR_FM_Goal_Nav1_25epochs")
                / "11.23_13.45/goal_navtest_workflow")


def read_csv_index(path, official=False):
    with path.open(newline="", encoding="utf-8-sig") as src:
        rows = [r for r in csv.DictReader(src) if not official or r["token"] != "average"]
    index = {r["token"]: r for r in rows}
    if len(index) != len(rows) or not rows:
        raise ValueError(f"Empty or duplicated token index at {path}")
    if official and any(r["valid"].lower() not in {"true", "1"} for r in rows):
        raise ValueError(f"Invalid official result in {path}")
    return index


def replay_rows(file, rank, selected, metrics):
    """Evaluate only the choice of slot: physics outcomes are held at their archived values."""
    geom = {key: int(file[key].item()) for key in GEOMETRY_COUNTS}
    for key, value in geom.items():
        bound = 64 * 8 if key == "replay_raw_yaw_wrap_count" else 64
        if not 0 <= value <= bound:
            raise ValueError(f"Invalid {key} in {file['token']}")
    for key in GEOMETRY_MAXIMA:
        geom[key] = float(file[key].item())
        if not np.isfinite(geom[key]) or geom[key] < 0:
            raise ValueError(f"Invalid {key} in {file['token']}")
    rows = {"geometry": geom}
    for kind in REPLAY_KINDS:
        scores = file["replay_rank_" + kind]
        picked = int(file["replay_selected_" + kind].item())
        if (scores.shape != (64,) or np.isnan(scores).any() or np.isposinf(scores).any()
                or picked != int(scores.argmax())):
            raise ValueError(f"Invalid {kind} replay ranks or argmax in {file['token']}")
        finite = np.isfinite(rank) & np.isfinite(scores)
        close = np.isclose(scores, rank, rtol=4e-4, atol=.01)
        gap = float(rank[selected]) - float(rank[picked]) if np.isfinite(rank[picked]) else None
        rows[kind] = {
            "replay_slot": picked, "changed": picked != selected,
            "delta_pdm": metrics["pdm"][picked] - metrics["pdm"][selected],
            "delta_ep": metrics["ep"][picked] - metrics["ep"][selected],
            "max_abs_finite_rank_error": (np.max(np.abs(rank[finite].astype(np.float64) - scores[finite]))
                                          if finite.any() else None),
            "ranks_outside_previous_tolerance": int((~close).sum()),
            "negative_infinity_mismatches": int(np.count_nonzero(np.isneginf(rank) != np.isneginf(scores))),
            "archived_rank_gap": gap,
        }
    return rows


def summarize_replay(rows):
    result = {"trajectory_replay": {
        "scenes": len(rows), "candidates": 64 * len(rows), "trajectory_poses": 8 * 64 * len(rows),
        "exceedances": {k: {"total": sum(r["geometry"][k] for r in rows),
                             "scenes_affected": sum(r["geometry"][k] > 0 for r in rows),
                             "denominator": (8 if k == "replay_raw_yaw_wrap_count" else 1) * 64 * len(rows)}
                        for k in GEOMETRY_COUNTS},
        "maxima": {k: max(r["geometry"][k] for r in rows) for k in GEOMETRY_MAXIMA},
    }}
    for kind in REPLAY_KINDS:
        sample = [r[kind] for r in rows]
        changed = np.array([r["changed"] for r in sample])
        detail = {
            "scenes": len(rows), "same_selected_slot": int((~changed).sum()),
            "same_selected_slot_fraction": float((~changed).mean()), "switched_scenes": int(changed.sum()),
            "ranks_outside_previous_tolerance": sum(r["ranks_outside_previous_tolerance"] for r in sample),
            "scenes_outside_previous_tolerance": sum(r["ranks_outside_previous_tolerance"] > 0 for r in sample),
            "negative_infinity_mismatches": sum(r["negative_infinity_mismatches"] for r in sample),
            "max_abs_finite_rank_error": max((float(r["max_abs_finite_rank_error"]) for r in sample
                                              if r["max_abs_finite_rank_error"] is not None), default=None),
        }
        for metric in ("pdm", "ep"):
            delta = 100 * np.array([r["delta_" + metric] for r in sample])
            switched = delta[changed]
            detail[metric + "_delta_points"] = {
                "all_mean": float(delta.mean()), "all_mean_absolute": float(np.abs(delta).mean()),
                "switched_mean": float(switched.mean()) if len(switched) else None,
                "switched_mean_absolute": float(np.abs(switched).mean()) if len(switched) else None,
                "switched_min": float(switched.min()) if len(switched) else None,
                "switched_max": float(switched.max()) if len(switched) else None,
                "switched_abs_delta_over_one_point": int((np.abs(switched) > 1).sum()),
            }
        result[kind] = detail
    return result


def scene_row(path, round_id):
    with np.load(path, allow_pickle=False) as f:
        if str(f["token"].item()) != path.stem or int(f["round"].item()) != round_id:
            raise ValueError(f"Incorrect candidate file identity at {path}")
        rank = f["rank_scores"]
        if rank.shape != (4, 64) or np.isnan(rank[0]).any() or np.isposinf(rank[0]).any():
            raise ValueError(f"Invalid scorer ranks in {path}")
        # Same first-maximum rule as torch.argmax, including ties at -inf.
        picked = int(np.argmax(rank[0]))
        values = {}
        for key in OFFICIAL:
            metric = f[key]
            if (metric.shape != rank.shape or not np.isfinite(metric[0]).all()
                    or (metric[0] < -1e-6).any() or (metric[0] > 1.000001).any()):
                raise ValueError(f"Invalid {key} in {path}")
            values[key] = metric[0].astype(np.float64)
        safe = (values["nc"] == 1) & (values["dac"] == 1) & (values["ttc"] == 1)
        if not np.array_equal(safe, f["safe"][0]):
            raise ValueError(f"Safety definition mismatch in {path}")
        replay = replay_rows(f, rank[0], picked, values) if round_id == 0 else None
        log, noise, ckpt = str(f["log_name"].item()), str(f["noise_sha256"][0]), str(f["checkpoint_sha256"].item())
        if not log or any(len(s) != 64 for s in (noise, ckpt)):
            raise ValueError(f"Incomplete provenance in {path}")
    pdms = values["pdm"]
    high = pdms >= .9
    row = [*(values[k][picked] for k in OFFICIAL), safe[picked], pdms.mean(), values["ep"].mean(),
           safe.mean(), safe.any(), not safe.any(), high.mean(), high.any(), pdms.max(), pdms.max() - pdms[picked]]
    return row, picked, int(safe.sum()), log, noise, ckpt, replay


def report_group(metrics, base, ids, rng, replicates):
    log_names, clusters = np.unique(ids, return_inverse=True)
    diff = metrics - base
    sizes = np.bincount(clusters)
    boot = None
    if len(log_names) > 1 and replicates:
        sums = np.zeros((len(log_names), len(METRICS)))
        np.add.at(sums, clusters, diff)
        probs = np.full(len(log_names), 1 / len(log_names))
        boot = np.empty((replicates, len(METRICS)))
        for start in range(0, replicates, 250):
            draws = rng.multinomial(len(log_names), probs, min(250, replicates - start))
            boot[start:start + len(draws)] = (draws @ sums) / (draws @ sizes)[:, None]
        boot = np.quantile(boot * 100, [.025, .975], axis=0)
    return {
        "scenes": len(ids), "driving_logs": len(log_names),
        "metrics_0_100": dict(zip(METRICS, (metrics.mean(axis=0) * 100).tolist())),
        "delta_vs_round_000_points": dict(zip(METRICS, (diff.mean(axis=0) * 100).tolist())),
        "paired_log_bootstrap_95ci_points": None if boot is None else dict(zip(METRICS, boot.T.tolist())),
    }


def write_json(path, value):
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
        tmp = f.name
    os.replace(tmp, path)


def summarize(args):
    cert = json.loads((args.workflow / "baseline_verified.json").read_text())
    csv_path = Path(cert["official_csv"])
    if (not cert["verified"] or cert["valid_scenes"] != args.expected_scenes
            or hashlib.sha256(csv_path.read_bytes()).hexdigest() != cert["official_csv_sha256"]):
        raise ValueError("Official baseline certification or CSV checksum failed")
    official = read_csv_index(csv_path, True)
    rerank = args.workflow / "goal_rerank"
    counts = read_csv_index(rerank / "per_token_safe_count.csv")
    archive = read_csv_index(rerank / "per_scene.csv")
    tokens = sorted(official)
    if (len(tokens) != args.expected_scenes or set(tokens) != counts.keys()
            or set(tokens) != archive.keys()):
        raise ValueError("Official navtest and baseline candidate token tables differ")
    count = np.array([int(counts[t]["num_safe"]) for t in tokens])
    if ((count < 0) | (count > 64)).any():
        raise ValueError("Invalid baseline native candidate safety count")
    logs = np.array([archive[t]["log"] for t in tokens])
    stages = [0, *args.rounds]
    if len(set(stages)) != len(stages) or any(i < 0 for i in stages):
        raise ValueError("--rounds must contain distinct positive round numbers")
    output = {
        "split": "navtest", "scenes": len(tokens), "draw": 0, "candidates_per_scene": 64,
        "reference_csv": str(csv_path), "official_checkpoint_sha256": cert["checkpoint"]["sha256"],
        "definitions": {"selected": "highest frozen scorer output over all 64 original slots",
                        "safe": "NC == DAC == TTC == 1", "high_pdm": "PDMS >= 0.9 on the [0,1] scale",
                        "oracle": "best true per-candidate reference-paired PDMS among the 64",
                        "groups": "safe count of the archived baseline on this same deployment noise draw",
                        "ci": "percentile 95% bootstrap over paired driving logs; scene-weighted estimate"},
        "bootstrap_replicates": args.bootstrap, "bootstrap_seed": args.bootstrap_seed, "rounds": {},
    }
    base = None
    base_noise = []
    baseline_replay = []
    target = args.output_dir or args.eval_dir / "deployment64"
    target.mkdir(parents=True, exist_ok=True)
    group_masks = (np.ones(len(count), dtype=bool), count == 0, (count >= 1) & (count <= 4),
                   (count >= 5) & (count <= 16), count >= 17)
    for round_id in stages:
        label = f"round_{round_id:03d}"
        scene_dir = args.eval_dir / label / "scenes"
        if {p.stem for p in scene_dir.glob("*.npz")} != set(tokens):
            raise ValueError(f"{scene_dir} token set differs from the full {len(tokens)} navtest scenes")
        mat = np.empty((len(tokens), len(METRICS)))
        selected = np.empty(len(tokens), dtype=int)
        ckpts = set()
        for i, token in enumerate(tokens):
            row, j, n_safe, log, noise, ckpt, audit = scene_row(scene_dir / (token + ".npz"), round_id)
            if log != logs[i]:
                raise ValueError(f"{label} {token} log name differs from the official archive")
            mat[i], selected[i] = row, j
            ckpts.add(ckpt)
            if round_id == 0:
                oracle_error = abs(row[METRICS.index("oracle_at_64")]
                                   - float(archive[token]["original_oracle_with_fallback"]))
                if n_safe != count[i] or j != int(archive[token]["source_selected_index"]) or oracle_error > 1e-5:
                    raise ValueError(f"{token} baseline first draw differs from certified 64-candidate results")
                base_noise.append(noise)
                baseline_replay.append(audit)
            elif noise != base_noise[i]:
                raise ValueError(f"First draw noise differs for {token} at {label}")
        if len(ckpts) != 1:
            raise ValueError(f"{label} contains more than one checkpoint")
        if round_id == 0:
            if ckpts != {cert["checkpoint"]["sha256"]}:
                raise ValueError("Round 000 source checkpoint differs from certified baseline")
            ref = np.array([[float(official[t][c]) for c in OFFICIAL.values()] for t in tokens])
            error = np.max(np.abs(mat[:, :len(OFFICIAL)] - ref), axis=0)
            if np.any(error > 1e-5):
                raise ValueError(f"Round 000 selected metric error vs official CSV exceeds tolerance: {error}")
            output["baseline_verified"] = {"scenes": len(tokens), "selected_index_matches": len(tokens),
                                           "safe_count_and_oracle_matches": len(tokens),
                                           "max_absolute_metric_error_0_1": dict(zip(OFFICIAL, error.tolist()))}
            output["baseline_scorer_replay"] = {
                "reference": "archived official argmax over 64; switched slots scored on the same archived bank",
                "e2e": "scorer applied to replayed proposals and replayed scene/ego features",
                "archived": "scorer applied to exact archived proposals and replayed scene/ego features",
                "results": summarize_replay(baseline_replay),
            }
            with NamedTemporaryFile("w", dir=target, newline="", delete=False, encoding="utf-8") as f:
                writer = csv.writer(f)
                audit_fields = list(baseline_replay[0]["e2e"])
                writer.writerow(["token", "log", "official_slot", "method", *audit_fields])
                for i, token in enumerate(tokens):
                    for kind in REPLAY_KINDS:
                        writer.writerow([token, logs[i], int(selected[i]), kind,
                                         *(baseline_replay[i][kind][k] for k in audit_fields)])
                tmp = f.name
            os.replace(tmp, target / "round_000_scorer_replay.csv")
            base = mat
        by_group = {}
        for group, mask in zip(GROUPS, group_masks):
            if mask.any():
                by_group[group] = report_group(mat[mask], base[mask], logs[mask],
                                               np.random.default_rng(args.bootstrap_seed), args.bootstrap)
        output["rounds"][label] = {"checkpoint_sha256": ckpts.pop(), "groups": by_group}
        with NamedTemporaryFile("w", dir=target, newline="", delete=False, encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["token", "log", "baseline_num_safe", "scorer_selected_slot", *METRICS])
            for i, token in enumerate(tokens):
                writer.writerow([token, logs[i], int(count[i]), int(selected[i]), *mat[i].tolist()])
            tmp = f.name
        os.replace(tmp, target / f"{label}_per_scene.csv")
        print(f"{label}: scored {len(tokens)} deployment selections", flush=True)
    write_json(target / "summary.json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--workflow", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--rounds", type=int, nargs="*", default=[25, 50, 100])
    parser.add_argument("--expected-scenes", type=int, default=12146)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261125)
    parser.add_argument("--output-dir", type=Path)
    summarize(parser.parse_args())
