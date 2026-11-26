"""Report paired deployment and safe-to-safe EP on identical E5 trajectory and outcome arrays."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from evaluate_online_ema import E5_SHA, VARIANTS, e5_bank
from evaluate_scorer import OFFICIAL_SIZE, array_digest, digest, read
from summarize_scorer import bucket, from_slot, put, stats
from navsim.planning.script import summarize_goal_nft_navtest_deployment as deploy


def selection_transitions(after, before, after_slots, before_slots, logs, args, seed_offset):
    safe = deploy.METRICS.index("selected_safe")
    ep = deploy.METRICS.index("selected_ep")
    pdm = deploy.METRICS.index("selected_pdm")
    a, b = after[:, safe].astype(bool), before[:, safe].astype(bool)
    switch = after_slots != before_slots
    both = a & b & switch
    info = dict(scenes=len(a), changed_slot=int(switch.sum()), safe_to_unsafe=int((~a & b).sum()),
                unsafe_to_safe=int((a & ~b).sum()), changed_and_both_unsafe=int((switch & ~a & ~b).sum()),
                changed_and_both_safe=int(both.sum()))
    if both.any():
        ss = stats(after[both], before[both], logs[both], args, seed_offset)
        delta = ss["delta_points"]
        ci = ss["ci95_points"]
        info["safe_to_safe_changed"] = dict(
            scenes=int(both.sum()), logs=ss["logs"], reference_ep=ss["reference"]["selected_ep"],
            candidate_ep=ss["candidate"]["selected_ep"], delta_ep=delta["selected_ep"],
            delta_ep_ci95=None if ci is None else ci["selected_ep"],
            delta_selected_pdm=delta["selected_pdm"], n_ep_up=int((after[both,ep]>before[both,ep]).sum()),
            n_ep_down=int((after[both,ep]<before[both,ep]).sum()),
            delta_pdm_contribution_to_group=float(100*(after[both,pdm]-before[both,pdm]).sum()/len(a)))
    else:
        info["safe_to_safe_changed"] = None
    return info


def summarize(args):
    bank, bank_manifest, baseline_summary = e5_bank()
    ev = args.output / f"round_{args.round:03d}"
    manifest = read(ev/"manifest.json")
    names = tuple(manifest["variants"])
    if (manifest["schema"] != "e5-fixed-bank-three-scorers-v1" or manifest["generator_sha256"] != E5_SHA
            or manifest["bank_identity"] != digest(bank/"round_100/manifest.json")
            or manifest["feature_identity"] != bank_manifest["feature_identity"]
            or manifest["round"] != args.round or manifest["draw"] != 0 or manifest["candidates"] != 64
            or (names != VARIANTS and not (manifest["replay_only"] and names == ("frozen",)))
            or manifest["diagnostic"] != args.diagnostic):
        raise ValueError("Manifest differs from declared scorer experiment")
    order = sorted(p.stem for p in (ev/"scenes").glob("*.npz"))
    id_sha = hashlib.sha256("\n".join(order).encode()).hexdigest()
    if (len(order) != manifest["n_scenes"] or id_sha != manifest["tokens_sha256"]
            or not args.diagnostic and (len(order) != OFFICIAL_SIZE or id_sha != bank_manifest["tokens_sha256"])):
        raise ValueError("Incomplete or mixed evaluation token set")
    table = deploy.read_csv_index(bank/"candidate_deployment_per_scene.csv")
    if not set(order) <= table.keys():
        raise ValueError("Missing frozen control rows")
    rows = np.empty((len(names),len(order),len(deploy.METRICS)))
    slots = np.empty((len(names),len(order)), dtype=int)
    frozen_identity = digest(ev/"manifest.json")
    groups, logs = [], []
    worst = 0.
    bit_exact = 0
    plans_hash, noises_hash = hashlib.sha256(), hashlib.sha256()
    tmp = args.output/"per_scene.csv.tmp"
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["token","log","baseline_num_safe","plans_sha256","noise_sha256",
                         *("slot_"+name for name in names), *(name+"_"+k for name in names for k in deploy.METRICS)])
        for i,t in enumerate(order):
            with np.load(ev/"scenes"/(t+".npz"),allow_pickle=False) as row, np.load(bank/"round_100/scenes"/(t+".npz"),allow_pickle=False) as source:
                if (str(row["token"]) != t or str(row["identity"]) != frozen_identity or str(source["token"]) != t
                        or str(source["identity"]) != manifest["bank_identity"] or str(source["checkpoint_sha256"]) != E5_SHA):
                    raise ValueError(f"Wrong eval or bank identity for {t}")
                signature = array_digest(source["plans"][0]); noise = str(source["noise_sha256"][0])
                if signature != str(row["plans_sha256"]) or noise != str(row["noise_sha256"]):
                    raise ValueError(f"Proposals or deployment draw changed for {t}")
                original = source["rank_scores"][0]
                ranks = row["ranks"]
                if (original.shape != (64,) or ranks.shape != (len(names),64) or np.isnan(ranks).any()
                        or np.isposinf(ranks).any() or not np.all(np.isfinite(ranks).any(axis=1))):
                    raise ValueError(f"Invalid native ranks for {t}")
                slots[:,i] = ranks.argmax(axis=1)
                archive_slot = int(original.argmax())
                if (not np.array_equal(slots[:,i],row["slots"]) or slots[0,i] != archive_slot
                        or not np.allclose(ranks[0],original,rtol=1e-5,atol=1e-5)):
                    raise ValueError(f"Original scorer replay mismatch at {t}")
                finite = np.isfinite(original)
                worst = max(worst,float(np.abs(ranks[0,finite]-original[finite]).max()))
                bit_exact += int(np.array_equal(ranks[0],original))
                v = {k: source[k][0].astype(float) for k in deploy.OFFICIAL}
                if any(x.shape!=(64,) or not np.isfinite(x).all() or np.any((x<0)|(x>1.000001)) for x in v.values()):
                    raise ValueError(f"Invalid cached physical outcomes at {t}")
                safe = (v["nc"]==1)&(v["dac"]==1)&(v["ttc"]==1)
                if not np.array_equal(safe,source["safe"][0]):
                    raise ValueError(f"Cached NC/DAC/TTC safety mismatch at {t}")
                rows[:,i] = [from_slot(v,safe,index) for index in slots[:,i]]
                log = str(source["log_name"])
            ctl = table[t]
            if (ctl["log"] != log or int(ctl["scorer_selected_slot"]) != archive_slot
                    or not np.allclose(rows[0,i],[float(ctl[k]) for k in deploy.METRICS],atol=1e-10,rtol=0)
                    or not np.all(rows[:,i,6:-1]==rows[0,i,6:-1])):
                raise ValueError(f"Frozen control or Oracle differs at {t}")
            n = int(ctl["baseline_num_safe"])
            groups.append(bucket(n)); logs.append(log)
            plans_hash.update(f"{t}|{signature}\n".encode()); noises_hash.update(f"{t}|{noise}\n".encode())
            writer.writerow([t,log,n,signature,noise,*slots[:,i],*rows[:,i].ravel()])
    os.replace(tmp,args.output/"per_scene.csv")
    logs = np.array(logs)
    groups = np.array(groups)
    results, changes = {}, {}
    for gi,group in enumerate((*deploy.GROUPS,"0-16")):
        mask = (np.ones(len(order),bool) if group=="all" else groups!="17-64" if group=="0-16" else groups==group)
        if not mask.any():
            continue
        if not args.diagnostic and group in deploy.GROUPS:
            published = baseline_summary["deployment"]["baseline"][group]["candidate"]
            if not np.allclose(100*rows[0,mask].mean(0), [published[k] for k in deploy.METRICS],atol=1e-9,rtol=0):
                raise ValueError(f"Frozen scorer differs from E5 published means for {group}")
        for a,b in ((1,0),(2,0),(2,1))[:3 if len(names)==3 else 0]:
            key = names[a]+"_vs_"+names[b]
            results.setdefault(key,{})[group] = stats(rows[a,mask], rows[b,mask], logs[mask], args, gi)
            changes.setdefault(key,{})[group] = selection_transitions(
                rows[a,mask],rows[b,mask],slots[a,mask],slots[b,mask],logs[mask],args,gi)
    output = dict(split="navtest", scenes=len(order), logs=len(set(logs)), round=args.round,
                  diagnostic=args.diagnostic, scorer_checkpoint_sha256=manifest["checkpoint_sha256"],
                  e5_generator_sha256=E5_SHA, scorer_training=manifest["training"], deployment=results,
                  selection_transitions=changes, frozen_replay=dict(same_slot=len(order),bit_exact_ranks=bit_exact,
                                                                   max_abs_finite_error=worst),
                  fixed_bank=dict(candidates_per_scene=64,draw=0,token_sha256=id_sha,plans_sha256=plans_hash.hexdigest(),
                                  noise_sha256=noises_hash.hexdigest(),feature_identity=manifest["feature_identity"],
                                  same_candidate_metrics_and_oracle=True),
                  bootstrap=dict(replicates=args.bootstrap,seed=args.seed,method="paired driving logs; percentile CI",
                                 unit="0–100 points; transitions in scenes"))
    put(args.output/"summary.json",(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode())
    print(f"Verified identical E5 selections for all {len(order)} scenes and all {len(order)*64} candidates.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--round", type=int, default=100)
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20261125)
    p.add_argument("--diagnostic", action="store_true")
    options = p.parse_args()
    if options.bootstrap < 100:
        p.error("At least 100 bootstrap replicates are required")
    summarize(options)
