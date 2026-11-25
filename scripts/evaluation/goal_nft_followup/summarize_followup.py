"""Pair one learned checkpoint with the frozen A baseline and with A at the same round."""
import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from evaluate_followup import read, reference, safe_paths, NAVTEST_SCENES, REF_FIELDS


def native_modules():
    from navsim.planning.script import summarize_goal_nft_navtest_deployment as deploy
    repo = Path(deploy.__file__).resolve().parents[3]
    sys.path.insert(0,str(repo / "scripts/evaluation"))
    import summarize_goal_a_navtest as groups
    return deploy, groups


def write(path, data):
    t = path.with_suffix(".tmp")
    t.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    t.replace(path)


def certified_target(root, ref, step):
    base, old = reference(ref,step)
    target = read(root/f"round_{step:03d}/manifest.json")
    if (target["round"] != step or any(target[k] != base[k] for k in REF_FIELDS)
            or Path(target["a_reference_path"]).resolve()!=ref or target["a_reference_checkpoint_sha256"]!=old["checkpoint_sha256"]
            or target["checkpoint_sha256"] in (base["checkpoint_sha256"],old["checkpoint_sha256"])):
        raise ValueError("Candidate manifest is not aligned with its recorded A control")
    return base, old, target


def comparison_deploy(args, root, ref, old, target, group, native):
    label = f"round_{args.round:03d}"
    # Historical R0 and A control already have certified per-scene official-scorer aggregations.
    controls = {}
    for tag, rnd in (("baseline",0),("A_same_round",args.round)):
        file = ref/"deployment64"/f"round_{rnd:03d}_per_scene.csv"
        controls[tag] = native.read_csv_index(file)
    a,b = controls.values()
    tokens = sorted(a)
    folder = root/label/"scenes"
    if len(tokens)!=NAVTEST_SCENES or set(tokens)!=b.keys() or set(tokens)!={p.stem for p in folder.glob("*.npz")}:
        raise ValueError("Deployment comparison is incomplete")
    logs = np.array([a[t]["log"] for t in tokens])
    nsafe = np.array([int(a[t]["baseline_num_safe"]) for t in tokens])
    by = np.array([group.group_name(n) for n in nsafe])
    mats = {tag: np.array([[float(rows[t][k]) for k in native.METRICS] for t in tokens]) for tag,rows in controls.items()}
    out = np.empty_like(mats["baseline"])
    ident = hashlib.sha256((root/label/"manifest.json").read_bytes()).hexdigest()
    tmp = root/"candidate_deployment_per_scene.tmp"
    with tmp.open("w",newline="",encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["token","log","baseline_num_safe","scorer_selected_slot",*native.METRICS])
        for i,t in enumerate(tokens):
            file = folder/(t+".npz")
            row, selected, _, log, _, sha, _ = native.scene_row(file,args.round)
            if (sha!=target["checkpoint_sha256"] or log!=logs[i] or b[t]["log"]!=log
                    or int(b[t]["baseline_num_safe"])!=nsafe[i]):
                raise ValueError(f"Deployment provenance mismatch for {t}")
            with np.load(file,allow_pickle=False) as z:
                if str(z["identity"])!=ident or str(z["feature_identity"])!=target["feature_identity"]:
                    raise ValueError(f"Experiment manifest or features changed for {t}")
            out[i]=row
            writer.writerow([t,log,int(nsafe[i]),selected,*np.asarray(row).tolist()])
    tmp.replace(root/"candidate_deployment_per_scene.csv")
    results = {}
    for tag, before in mats.items():
        results[tag]={}
        for i,scope in enumerate(group.GROUPS):
            mask = np.ones(len(tokens),bool) if scope=="all" else by==scope
            if not mask.any():
                continue
            d = native.report_group(out[mask],before[mask],logs[mask],np.random.default_rng(args.seed+i),args.bootstrap)
            results[tag][scope]=dict(scenes=d["scenes"],logs=d["driving_logs"], candidate=d["metrics_0_100"],
                reference=dict(zip(native.METRICS,(100*before[mask].mean(0)).tolist())),
                delta_points=d["delta_vs_round_000_points"], ci95_points=d["paired_log_bootstrap_95ci_points"])
    return results


def link_stage(view, label, path):
    alias=view/label
    if alias.is_symlink() and alias.resolve(strict=True)==path.resolve(strict=True):
        return
    if alias.exists() or alias.is_symlink():
        raise ValueError(f"Unexpected existing group-input directory: {alias}")
    alias.symlink_to(path.resolve(strict=True),target_is_directory=True)


def group_summary(args, root, ref, old, target, group, native):
    label = f"round_{args.round:03d}"
    view = root/".group_inputs"
    view.mkdir(exist_ok=True)
    # Only read these links. reduce_round writes its independent --output directory.
    link_stage(view,"round_000",ref/"round_000")
    link_stage(view,label,root/label)
    table = native.DEFAULT_WORK/"goal_rerank/per_token_safe_count.csv"
    safe = group.reference_table(table,NAVTEST_SCENES)
    gargs=SimpleNamespace(eval_root=view,output=root/"goal_groups",official_safe=table,bootstrap=args.bootstrap,seed=args.seed)
    hist=read(ref/"goal_groups"/label/"summary.json")
    group.reduce_round(gargs,safe,args.round)
    new=read(gargs.output/label/"summary.json")
    if (hist["membership_sha256"]!=new["membership_sha256"] or hist["baseline_ckpt"]!=new["baseline_ckpt"]
            or hist["target_ckpt"]!=old["checkpoint_sha256"] or new["target_ckpt"]!=target["checkpoint_sha256"]):
        raise ValueError("Per-goal comparisons use different baseline, fixed memberships or target checkpoint")
    direct=paired_goal_stats(ref/"goal_groups"/label, gargs.output/label, hist, new, args, group)
    return new["membership_sha256"],direct


def paired_goal_stats(before_dir, after_dir, hist, new, args, group):
    sums=defaultdict(dict)
    keys=("token","log","baseline_safe64","group","winner","design","role","member_goals","winner_overlap")
    counts=defaultdict(int)
    with gzip.open(before_dir/"per_scene.csv.gz","rt",newline="") as f0, \
            gzip.open(after_dir/"per_scene.csv.gz","rt",newline="") as f1:
        for a,b in zip(csv.DictReader(f0), csv.DictReader(f1),strict=True):
            if any(a[k]!=b[k] for k in keys):
                raise ValueError(f"Unpaired scene or membership in goal metrics: {a['token']}")
            counts[(a["design"],a["role"])]+=1
            obs=[]
            for met in group.METRICS:
                if a[met+"_n"]!=b[met+"_n"] or a[met+"_baseline_sum"]!=b[met+"_baseline_sum"]:
                    raise ValueError(f"Unpaired {met} for {a['token']}")
                obs.append([float(b[met+"_n"]),float(a[met+"_current_sum"]),float(b[met+"_current_sum"])])
            obs=np.array(obs)
            equal=np.divide(obs,obs[:,:1],out=np.zeros_like(obs),where=obs[:,:1]>0)
            arr=np.stack((obs,equal))
            for scope in ("all",a["group"]):
                key=(scope,a["design"],a["role"])
                if a["log"] not in sums[key]:
                    sums[key][a["log"]]=np.zeros_like(arr)
                sums[key][a["log"]]+=arr
    expected_roles = {(group.PRIMARY, role) for role in group.ROLES}
    expected_roles.update((group.HOLDOUT,role) for role in ("eligible_original_all_safe","eligible_mixed_nonwinner"))
    if counts.keys()!=expected_roles or any(v!=NAVTEST_SCENES for v in counts.values()):
        raise ValueError("Goal metrics do not include every navtest scene")
    direct={}
    for (scope,design,role), data in sums.items():
        stats=group.summarize_log_sums([data[k] for k in sorted(data)],args.bootstrap,args.seed+group.GROUPS.index(scope))
        # Check independently against both separately archived baseline-vs-checkpoint reports.
        for scheme, entries in stats.items():
            for key,v in entries.items():
                for name, orig in (("baseline",hist),("current",new)):
                    expected=orig["groups"][scope][design][role][scheme][key]["current"]
                    value=v[name]
                    if (value is None)!=(expected is None) or value is not None and not np.isclose(expected,value,rtol=0,atol=1e-9):
                        raise ValueError(f"Published {name} mean differs for {scope}/{design}/{role}/{key}")
        direct.setdefault(scope,{}).setdefault(design,{})[role]=stats
    return direct


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--reference",required=True,type=Path)
    p.add_argument("--round",type=int,default=100)
    p.add_argument("--bootstrap",type=int,default=10000)
    p.add_argument("--seed",type=int,default=20261125)
    args=p.parse_args()
    root,ref=safe_paths(args.output,args.reference)
    if args.bootstrap<100:
        p.error("At least 100 paired resamples are needed")
    base,old,target=certified_target(root,ref,args.round)
    deploy,group=native_modules()
    print("stage=paired_groups",flush=True)
    membership,direct=group_summary(args,root,ref,old,target,group,deploy)
    print("stage=deployment",flush=True)
    d=comparison_deploy(args,root,ref,old,target,group,deploy)
    write(root/"goal_groups_vs_A_same_round.json",dict(reference=f"A round {args.round}",candidate=target["followup"]["label"],
        membership_sha256=membership, definitions="baseline=A same round; current=new checkpoint; delta=current-baseline. Safety units 0..1; errors in metres or degrees.",
        groups=direct))
    write(root/"summary.json",dict(scenes=NAVTEST_SCENES,split="navtest",round=args.round,followup=target["followup"],
        checkpoint_sha256=target["checkpoint_sha256"], baseline_sha256=base["base_sha256"],
        a_reference_sha256=old["checkpoint_sha256"],source_sha256=sha_self(),feature_identity=base["feature_identity"],
        new_vs_baseline_goals=f"goal_groups/round_{args.round:03d}/summary.json",
        new_vs_same_round_A_goals="goal_groups_vs_A_same_round.json",membership_sha256=membership,
        deployment=d,bootstrap_replicates=args.bootstrap,seed=args.seed,
        confidence="Paired driving-log percentile intervals, pointwise 95%; deployment units are points on [0,100]."))


def sha_self():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


if __name__=="__main__":
    main()
