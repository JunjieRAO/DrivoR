"""Look up the physical outcomes of deployed native scorer selections, using E4's fixed bank."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from evaluate_scorer import OFFICIAL_SIZE, E4_SHA, array_digest, banking, digest, read
from navsim.planning.script import summarize_goal_nft_navtest_deployment as deploy


def put(path,data):
    with NamedTemporaryFile("wb",dir=path.parent,delete=False) as f:
        scratch=Path(f.name)
        f.write(data)
    os.replace(scratch,path)


def bucket(n):
    if not 0<=n<=64:
        raise ValueError("Invalid native R0 safe count")
    return "0" if n==0 else "1-4" if n<=4 else "5-16" if n<=16 else "17-64"


def from_slot(v,safe,idx):
    p=v["pdm"]; high=p>=.9
    return np.asarray([*(v[k][idx] for k in deploy.OFFICIAL),safe[idx],p.mean(),v["ep"].mean(),
        safe.mean(),safe.any(),not safe.any(),high.mean(),high.any(),p.max(),p.max()-p[idx]],dtype=np.float64)


def miss(v,safe,i):
    return bool(not safe[i] and (safe & (v["pdm"]>v["pdm"][i])).any())


def scene(path,bank,token,row_identity,manifest_id):
    with np.load(path,allow_pickle=False) as z, np.load(bank,allow_pickle=False) as g:
        if (str(z["identity"])!=row_identity or str(z["token"])!=token or str(g["token"])!=token
                or str(g["identity"])!=manifest_id or str(g["checkpoint_sha256"])!=E4_SHA):
            raise ValueError(f"Evaluation provenance changed at {token}")
        poses=g["plans"][0]
        signature=array_digest(poses)
        noise=str(g["noise_sha256"][0])
        if signature!=str(z["bank_sha256"]) or noise!=str(z["noise_sha256"]):
            raise ValueError(f"Candidate bank or actual draw differs for {token}")
        archived=g["rank_scores"][0]
        replay=z["rank_base"]; new=z["rank_model"]
        if any(x.shape!=(64,) or np.isnan(x).any() or np.isposinf(x).any() or not np.isfinite(x).any()
               for x in (archived,replay,new)):
            raise ValueError(f"Invalid ranking in scene {token}")
        oi,bi,ni=[int(np.argmax(x)) for x in (archived,replay,new)]
        if (int(z["slot_model"])!=ni or int(z["slot_base"])!=bi
                or str(z["selected_model_sha256"])!=array_digest(poses[ni])
                or str(z["selected_base_sha256"])!=array_digest(poses[bi])):
            raise ValueError(f"Reported returned trajectory differs from selected slot at {token}")
        v={key:g[key][0].astype(np.float64) for key in deploy.OFFICIAL}
        if any(x.shape!=(64,) or not np.isfinite(x).all() or np.any((x<0)|(x>1.000001)) for x in v.values()):
            raise ValueError(f"Invalid simulated candidate metrics in {token}")
        safe=(v["nc"]==1)&(v["dac"]==1)&(v["ttc"]==1)
        if not np.array_equal(safe,g["safe"][0]):
            raise ValueError(f"Safety label changed in {token}")
        log=str(g["log_name"])
    finite=np.isfinite(archived)&np.isfinite(replay)
    maxerr=float(np.max(np.abs(archived[finite].astype(float)-replay[finite]))) if finite.any() else 0.
    infmask=int(np.count_nonzero(np.isneginf(archived)!=np.isneginf(replay)))
    return ([from_slot(v,safe,i) for i in (oi,bi,ni)],(oi,bi,ni),log,signature,noise,
            (miss(v,safe,oi),miss(v,safe,ni)),maxerr,infmask)


def stats(new,control,logs,args,group_i):
    d=deploy.report_group(new,control,logs,np.random.default_rng(args.seed+group_i),args.bootstrap)
    return dict(scenes=d["scenes"],logs=d["driving_logs"],candidate=d["metrics_0_100"],
                reference=dict(zip(deploy.METRICS,(100*control.mean(0)).tolist())),
                delta_points=d["delta_vs_round_000_points"],ci95_points=d["paired_log_bootstrap_95ci_points"])


def evaluate(args):
    root=args.output.resolve()
    bank,m,s4=banking()
    aroot=Path(m["a_reference_path"])
    modeldir=root/f"round_{args.round:03d}"
    e=read(modeldir/"manifest.json")
    if (e["schema"]!="frozen-bank-native-scorer-v1" or e["base_sha256"]!=E4_SHA
            or e["e4_manifest_sha256"]!=digest(bank/"round_100/manifest.json")
            or e["feature_identity"]!=m["feature_identity"] or e["tokens_sha256"]!=m["tokens_sha256"]
            or e["input_draw"]!=0 or e["proposals_per_scene"]!=64):
        raise ValueError("Manifest is not bound to E4 proposals and encodings")
    ri=digest(modeldir/"manifest.json")
    ids=sorted(p.stem for p in (modeldir/"scenes").glob("*.npz"))
    if (len(ids)!=e["n_scenes"] or hashlib.sha256("\n".join(ids).encode()).hexdigest()!=e["subset_sha256"]
            or not args.diagnostic and (len(ids)!=OFFICIAL_SIZE or e["replay_only"])):
        raise ValueError("Official full navtest is incomplete or includes diagnostic predictions")
    controls=[deploy.read_csv_index(p) for p in [aroot/"deployment64/round_000_per_scene.csv",
                                                bank/"candidate_deployment_per_scene.csv"]]
    if controls[0].keys()!=controls[1].keys() or not set(ids)<=controls[0].keys():
        raise ValueError("Historical deployment coverage differs")
    shape=(len(ids),len(deploy.METRICS))
    r0,before,replay,new=[np.zeros(shape) for _ in range(4)]
    slots=np.zeros((len(ids),3),dtype=int)
    logs=[]; difficulty=[]; bank_all=hashlib.sha256(); noise_all=hashlib.sha256()
    misses=np.zeros((len(ids),2),bool); errors=np.zeros(len(ids)); infinities=np.zeros(len(ids),int)
    tmp=root/"per_scene.csv.tmp"
    with tmp.open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["token","log","baseline_num_safe","slot_E4_archived","slot_E4_replay","slot_E6",
                         "plans_sha256","noise_sha256","E4_unsafe_higher_safe_available","E6_unsafe_higher_safe_available",
                         "rank_replay_max_abs_finite","rank_replay_inf_differences",*deploy.METRICS])
        for i,t in enumerate(ids):
            result=scene(modeldir/"scenes"/(t+".npz"),bank/"round_100/scenes"/(t+".npz"),t,ri,e["e4_manifest_sha256"])
            (before[i],replay[i],new[i]),slots[i],log,p_hash,n_hash,misses[i],errors[i],infinities[i]=result
            r0[i]=[float(controls[0][t][k]) for k in deploy.METRICS]
            expected_ref=np.array([float(controls[1][t][k]) for k in deploy.METRICS])
            n=int(controls[0][t]["baseline_num_safe"])
            if (int(controls[1][t]["baseline_num_safe"])!=n or int(controls[1][t]["scorer_selected_slot"])!=slots[i,0]
                    or log!=controls[0][t]["log"] or log!=controls[1][t]["log"]
                    or not np.allclose(before[i],expected_ref,rtol=0,atol=1e-10)):
                raise ValueError(f"Certified E4 scorer and deployment CSV differ for {t}")
            # The bank/threshold metrics and Oracle must be equal by construction. Oracle minus selected can change.
            if not np.array_equal(before[i,6:-1],new[i,6:-1]):
                raise ValueError("A fixed generator changed candidate statistics")
            bank_all.update(f"{t}|{p_hash}\n".encode());noise_all.update(f"{t}|{n_hash}\n".encode())
            difficulty.append(bucket(n));logs.append(log)
            writer.writerow([t,log,n,*slots[i].tolist(),p_hash,n_hash,*misses[i].astype(int).tolist(),errors[i],infinities[i],*new[i]])
    os.replace(tmp,root/"per_scene.csv")
    logs=np.array(logs); difficulty=np.array(difficulty)
    safeidx=deploy.METRICS.index("selected_safe")
    hitidx=deploy.METRICS.index("safe_hit_at_64")
    published=read(aroot/"deployment64/summary.json")
    results={name:{} for name in ("E4","baseline","E4_replay")}
    transitions={}; audit={}
    for j,group in enumerate(deploy.GROUPS):
        mask=np.ones(len(ids),bool) if group=="all" else difficulty==group
        if not mask.any():
            continue
        for label,reference in (("E4",before),("baseline",r0),("E4_replay",replay)):
            results[label][group]=stats(new[mask],reference[mask],logs[mask],args,j)
        if not args.diagnostic:
            for rows,stats_table in ((before,s4["deployment"]["baseline"][group]["candidate"]),
                                     (r0,published["rounds"]["round_000"]["groups"][group]["metrics_0_100"])):
                if not np.allclose(100*rows[mask].mean(0),[stats_table[k] for k in deploy.METRICS],rtol=0,atol=1e-9):
                    raise ValueError(f"Published control means differ for {group}")
        sb=before[mask,safeidx].astype(bool); sn=new[mask,safeidx].astype(bool); hit=new[mask,hitidx].astype(bool)
        u=slots[mask]; matches=u[:,0]==u[:,1]
        transitions[group]=dict(scenes=len(sb),switched_slots=int((u[:,0]!=u[:,2]).sum()),
            E4_unsafe_to_E6_safe=int((~sb & sn).sum()), E4_safe_to_E6_unsafe=int((sb & ~sn).sum()),
            both_unsafe=int((~sb & ~sn).sum()),both_safe=int((sb & sn).sum()),
            E4_unsafe_selected=int((~sb).sum()), E6_unsafe_selected=int((~sn).sum()),
            E4_unsafe_with_safe_available=int((~sb & hit).sum()), E6_unsafe_with_safe_available=int((~sn & hit).sum()),
            E4_unsafe_with_higher_pdms_safe=int(misses[mask,0].sum()),E6_unsafe_with_higher_pdms_safe=int(misses[mask,1].sum()))
        audit[group]=dict(scenes=int(mask.sum()),E4_same_selected_slot=int(matches.sum()),
            E4_selection_agreement=float(matches.mean()),E4_rank_max_finite_error=float(errors[mask].max()),
            E4_rank_inf_mask_differences=int(infinities[mask].sum()),
            E4_replay_minus_archived_points=dict(zip(deploy.METRICS, (100*(replay[mask]-before[mask]).mean(0)).tolist())))
    goal_path=bank/"goal_groups/round_100/summary.json"
    goal=read(goal_path)
    if goal["target_ckpt"]!=E4_SHA or goal["membership_sha256"]!=s4["membership_sha256"]:
        raise ValueError("Inherited E4 diagnostic identities differ")
    put(root/"fixed_generator_goal_groups.json",goal_path.read_bytes())
    result=dict(schema=e["schema"],checkpoint_sha256=e["checkpoint_sha256"],E4_sha256=E4_SHA,
                split="navtest",scenes=len(ids),driving_logs=len(set(logs)),round=args.round,diagnostic=args.diagnostic,
                scorer_training=e["training"],changed_parameters=len(e["changed_parameters"]),
                deployment=results,selection_transitions=transitions,E4_scorer_replay_audit=audit,
                fixed_bank=dict(plans_sha256=bank_all.hexdigest(),noise_sha256=noise_all.hexdigest(),
                    freeze_provenance=e["e4_manifest_sha256"],visual_feature_identity=e["feature_identity"],
                    draw=0,confirmed_scenes=len(ids),candidates_per_scene=64),
                fixed_goal_diagnostics=dict(source=str(goal_path),copy="fixed_generator_goal_groups.json",
                    sha256=digest(goal_path),membership_sha256=goal["membership_sha256"],
                    interpretation="Inherited E4 generator-vs-R0 four-draw and independent-fourth results. "
                                   "The scorer never enters these fixed-goal generator or membership metrics."),
                bootstrap=dict(samples=args.bootstrap,seed=args.seed,method="Matched driving-log percentile 95% intervals within each stratum.",
                               units="Metrics and differences in 0..100 points; transitions are scene counts."),
                note="Native scorer forward selects without labels. Physical NC, DAC, TTC, EP and PDMS are looked up afterwards on exact draw-0 archived proposals.")
    put(root/"summary.json",(json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
    all_audit=audit["all"]
    print(f"Scored {len(ids)} navtest selections, E4 original scorer slot replay {all_audit['E4_same_selected_slot']}/{len(ids)}.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--round",type=int,default=100)
    p.add_argument("--bootstrap",type=int,default=10000)
    p.add_argument("--seed",type=int,default=20261125)
    p.add_argument("--diagnostic",action="store_true")
    a=p.parse_args()
    if a.bootstrap<100:
        p.error("At least 100 bootstrap resamples required")
    evaluate(a)
