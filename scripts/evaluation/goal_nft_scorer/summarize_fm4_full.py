"""Compare E10 and four-step deployment; isolate selection changes on the four-step bank."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from evaluate_fm4_full import E10_EVAL, FIELDS, VARIANTS
from evaluate_scorer import OFFICIAL_SIZE, array_digest, digest, read
from summarize_online_ema import selection_transitions
from summarize_scorer import bucket, from_slot, miss, put, stats
from navsim.planning.script import summarize_goal_nft_navtest_deployment as deploy


def summarize(args):
    root = args.output
    manifest = read(root/"manifest.json")
    if manifest["schema"] != "four-step-full-scorer-vs-e10-v1" or tuple(manifest["variants"]) != VARIANTS:
        raise ValueError("Unexpected evaluation manifest")
    ref_file = E10_EVAL/"per_scene.csv"
    if digest(ref_file) != manifest["e10_reference_sha256"]:
        raise ValueError("E10 comparison reference changed")
    with ref_file.open() as stream:
        reference = {r["token"]: r for r in csv.DictReader(stream)}
    tokens = sorted(p.stem for p in (root/"scenes").glob("*.npz"))
    token_sha = hashlib.sha256("\n".join(tokens).encode()).hexdigest()
    if (len(tokens) != manifest["n_scenes"] or token_sha != manifest["tokens_sha256"]
            or not manifest["diagnostic"] and (len(tokens) != OFFICIAL_SIZE or set(tokens) != set(reference))):
        raise ValueError("Incomplete or unexpected set of official tokens")
    names = ("e10_8step", *VARIANTS)
    values = np.empty((len(names), len(tokens), len(deploy.METRICS)))
    slots = np.zeros((len(names),len(tokens)), dtype=int)
    missed = np.zeros((len(VARIANTS),len(tokens)), dtype=bool)
    groups, logs = [], []
    temporary = root/"per_scene.csv.tmp"
    identity = digest(root/"manifest.json")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        w = csv.writer(handle)
        w.writerow(["token","log","baseline_num_safe","noise_sha256","new_plans_sha256",
                    *("slot_"+n for n in names), *(n+"_"+k for n in names for k in deploy.METRICS)])
        for i,t in enumerate(tokens):
            ref = reference[t]
            values[0,i] = [float(ref["online_"+k]) for k in deploy.METRICS]
            slots[0,i] = int(ref["slot_online"])
            with np.load(root/"scenes"/(t+".npz"), allow_pickle=False) as z:
                if str(z["token"]) != t or str(z["identity"]) != identity or str(z["noise_sha256"]) != ref["noise_sha256"]:
                    raise ValueError(f"Unpaired eval row {t}")
                ranks = z["ranks"]
                metrics = {k:z[k].astype(np.float64) for k in FIELDS}
                if (ranks.shape != (len(VARIANTS),64) or np.isnan(ranks).any() or np.isposinf(ranks).any()
                        or not np.isfinite(ranks).any(1).all() or any(v.shape != (64,) or not np.isfinite(v).all()
                        or (v<0).any() or (v>1.000001).any() for v in metrics.values())):
                    raise ValueError(f"Invalid scores or closed-loop labels in {t}")
                signature = array_digest(z["plans"])
                safe = (metrics["nc"]==1) & (metrics["dac"]==1) & (metrics["ttc"]==1)
                for j,slot in enumerate(ranks.argmax(1)):
                    slots[j+1,i] = slot
                    values[j+1,i] = from_slot(metrics,safe,slot)
                    missed[j,i] = miss(metrics,safe,slot)
            n = int(ref["baseline_num_safe"])
            groups.append(bucket(n))
            logs.append(ref["log"])
            w.writerow([t,ref["log"],n,ref["noise_sha256"],signature,*slots[:,i],*values[:,i].ravel()])
    os.replace(temporary,root/"per_scene.csv")
    groups, logs = np.array(groups), np.array(logs)
    results, transitions = {}, {}
    for gi,group in enumerate(("all","0","1-4","5-16","17-64","0-16")):
        mask = np.ones(len(tokens),bool) if group=="all" else (groups!="17-64" if group=="0-16" else groups==group)
        if not mask.any():
            continue
        for ia,ib in ((2,0),(1,0),(2,1)):
            key = names[ia]+"_vs_"+names[ib]
            results.setdefault(key,{})[group] = stats(values[ia,mask],values[ib,mask],logs[mask],args,gi)
        transitions[group] = selection_transitions(values[2,mask],values[1,mask],slots[2,mask],slots[1,mask],logs[mask],args,gi)
        transitions[group]["missed_strictly_higher_pdms_safe"] = dict(zip(VARIANTS,missed[:,mask].sum(1).tolist()))
    if not manifest["diagnostic"]:
        pub = read(E10_EVAL/"summary.json")["deployment"]["online_vs_frozen"]
        if len(set(logs)) != 136:
            raise ValueError("Expected 136 navtest driving logs")
        for group, row in results["full_scorer_4step_vs_e10_8step"].items():
            archived = pub[group]["candidate"]
            np.testing.assert_allclose([row["reference"][k] for k in deploy.METRICS],
                                       [archived[k] for k in deploy.METRICS], atol=1e-8, rtol=0)
    summary = dict(scenes=len(tokens), driving_logs=len(set(logs)), round=manifest["round"],
                   diagnostic=manifest["diagnostic"], comparisons=results, same_bank_selection=transitions,
                   paired_log_bootstrap_replicates=args.bootstrap, seed=args.seed, manifest=manifest)
    put(root/"summary.json", (json.dumps(summary, indent=2, allow_nan=False)+"\n").encode())
    print(json.dumps(results["full_scorer_4step_vs_e10_8step"]["all"], indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20261125)
    summarize(p.parse_args())
