"""Measure distinct target coverage and deployment quality by the original difficulty group."""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from evaluate_multigoal_validation import ROOT
from evaluate_scorer import digest, read
from summarize_scorer import bucket, deploy, from_slot, put, stats


def goal_metrics(pred, data, row):
    xy = pred[:, :2].astype(float)
    pair = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    upper = np.triu_indices(len(xy), 1)
    pair_xy = pair[upper].mean()
    np.fill_diagonal(pair, np.inf)
    result = dict(mean_pair_distance_m=float(pair_xy), near_duplicate_slot_fraction=float((pair.min(1) < .25).mean()))
    if row is None:
        return result
    idx = data["selected_idx"][row]
    indices = idx[idx >= 0]
    goals = data["goals"][row]
    eligible = data["qualified"][row]
    result["available_targets"] = len(indices)
    if not len(indices):
        return result
    xy_targets = goals[indices,:2].astype(float)
    distance = np.linalg.norm(xy_targets[:,None] - xy[None],axis=-1)
    for threshold in (.5, 1.):
        # Reward one covered distinct target before using distance to break a tie.
        cost = np.where(distance <= threshold, distance/(1+threshold), 1+len(indices))
        i,j = linear_sum_assignment(cost)
        hit = np.zeros(len(indices),bool)
        hit[i] = distance[i,j] <= threshold
        suffix = "05m" if threshold == .5 else "1m"
        result["distinct_recall_"+suffix] = float(hit.mean())
        result["all_targets_hit_"+suffix] = float(hit.all())
        if len(hit) >= 2:
            # Primary mode is qualified expert, or best EP when the expert fails.
            result["extra_mode_recall_"+suffix] = float(hit[1:].mean())
    result["target_min_distance_m"] = float(distance.min(1).mean())
    result["pred_slots_within_1m_of_any_qualified"] = float((np.linalg.norm(
        goals[eligible,None,:2].astype(float) - xy[None], axis=-1).min(0) <= 1.).mean())
    return result


def load_index(lib):
    if not (lib/"summary.json").is_file():
        raise ValueError("Finalized offline library required")
    with (lib/"index.csv").open() as f:
        rows = {r["token"]:(r["log_name"],int(r["row_index"]) if r["status"]=="ok" else None)
                for r in csv.DictReader(f)}
    return rows


def summarize(args):
    manifest = read(args.out/"manifest.json")
    identity = digest(args.out/"manifest.json")
    library = load_index(args.bank)
    tokens = sorted(p.stem for p in (args.out/"scenes").glob("*.npz"))
    if len(tokens) != manifest["n_scenes"] or hashlib.sha256("\n".join(tokens).encode()).hexdigest() != manifest["tokens_sha256"]:
        raise ValueError("Unfinished validation bank")
    group_by_log = defaultdict(list)
    for token in tokens:
        group_by_log[library[token][0]].append(token)
    with (ROOT/"cohort.csv").open() as fp:
        cohort = {r["token"]:int(r["baseline_safe"]) for r in csv.DictReader(fp)}
    rows = []
    for log, batch in group_by_log.items():
        with np.load(args.bank/"shards"/(log+".npz"),allow_pickle=False) as shard:
            data = {k:shard[k] for k in ("tokens","selected_idx","goals","qualified")}
        for token in batch:
            row = library[token][1]
            if row is not None and data["tokens"][row] != token:
                raise ValueError(f"Wrong goal labels: {token}")
            with np.load(args.out/"scenes"/(token+".npz"),allow_pickle=False) as z:
                if (str(z["identity"]) != identity or str(z["log"]) != log or str(z["token"]) != token
                        or cohort[token] != int(z["base_safe"])):
                    raise ValueError(f"Wrong validation record: {token}")
                idx = int(z["selected"])
                if idx != z["ranks"].argmax():
                    raise ValueError(f"Wrong deployed selection: {token}")
                values = {k:z[k] for k in deploy.OFFICIAL}
                safe = (values["nc"]==1)&(values["dac"]==1)&(values["ttc"]==1)
                if not np.array_equal(safe,z["safe"]):
                    raise ValueError(f"Inconsistent simulated safety: {token}")
                measures = dict(zip(deploy.METRICS,from_slot(values,safe,idx).tolist()))
                measures.update(goal_occupied=float((~z["goal_unoccupied"]).mean()),
                                goal_dac_failure=float((~z["goal_dac"]).mean()),
                                goal_route_outside=float(z["goal_outside_route"].mean()),
                                goal_navigation_veto=float(z["navigation_veto"].mean()),
                                trajectory_ddc_failure=float((z["ddc"]<1).mean()),
                                expert_displacement_m=float(np.linalg.norm(z["expert"][-1,:2])))
                measures.update(goal_metrics(z["goals"],data,row))
                rows.append(dict(token=token,log=log,group=bucket(cohort[token]),noise=str(z["noise_sha256"]),**measures))
    rows.sort(key=lambda r:r["token"])
    keys = sorted(set().union(*(r.keys() for r in rows)) - {"token","log","group","noise"})
    with (args.out/"per_scene.csv.tmp").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=["token","log","group","noise",*keys])
        w.writeheader()
        w.writerows(rows)
    (args.out/"per_scene.csv.tmp").replace(args.out/"per_scene.csv")
    ref = None
    if args.reference:
        with (args.reference/"per_scene.csv").open() as f:
            ref={r["token"]:r for r in csv.DictReader(f)}
        if set(ref)!=set(tokens) or any(ref[r["token"]]["noise"]!=r["noise"] for r in rows):
            raise ValueError("Validation changes did not use matching noise")
    results = {}
    for i,group in enumerate(("all","0","1-4","5-16","17-64","0-16","expert_stop_lt05m","expert_slow_05_to_2m")):
        def member(r):
            if group=="all": return True
            if group=="0-16": return r["group"]!="17-64"
            if group=="expert_stop_lt05m": return r["expert_displacement_m"] < .5
            if group=="expert_slow_05_to_2m": return .5 <= r["expert_displacement_m"] < 2
            return r["group"]==group
        subset = [r for r in rows if member(r)]
        if not subset:
            continue
        result = dict(scenes=len(subset), logs=len({r["log"] for r in subset}), metrics={})
        for k in keys:
            values = np.array([r[k] for r in subset if k in r],float)
            if len(values):
                result["metrics"][k] = {"mean":float(values.mean()), "scenes":len(values)}
        if ref:
            new = np.array([[r[k] for k in deploy.METRICS] for r in subset])
            old = np.array([[float(ref[r["token"]][k]) for k in deploy.METRICS] for r in subset])
            result["paired_vs_e10"] = stats(new,old,np.array([r["log"] for r in subset]),args,i)
        results[group]=result
    out = dict(manifest=manifest, library_signature=read(args.bank/"summary.json")["signature"],
               metric_scale="unit fractions; distances in metres; paired deployment deltas in percentage points",
               groups=results)
    put(args.out/"summary.json", (json.dumps(out,indent=2,allow_nan=False)+"\n").encode())
    print(json.dumps(results["all"]["metrics"],indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--bank",type=Path,required=True)
    p.add_argument("--reference",type=Path)
    p.add_argument("--bootstrap",type=int,default=5000)
    p.add_argument("--seed",type=int,default=20261127)
    summarize(p.parse_args())

