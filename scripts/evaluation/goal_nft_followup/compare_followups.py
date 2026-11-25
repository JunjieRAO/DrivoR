"""Compare two full navtest runs on identical frozen goal memberships and deployment draws."""
import argparse
from pathlib import Path

import numpy as np

from evaluate_followup import NAVTEST_SCENES, REF_FIELDS, read
from summarize_followup import certified_target, native_modules, paired_goal_stats, write


def experiment(root):
    summary=read(root/"summary.json")
    step=summary["round"]
    stage=f"round_{step:03d}"
    manifest=read(root/stage/"manifest.json")
    reference=Path(manifest["a_reference_path"]).resolve(strict=True)
    _, _, manifest=certified_target(root,reference,step)
    groups=root/"goal_groups"/stage
    goals=read(groups/"summary.json")
    if (summary["scenes"]!=NAVTEST_SCENES or goals["scenes"]!=NAVTEST_SCENES
            or summary["membership_sha256"]!=goals["membership_sha256"]
            or summary["checkpoint_sha256"]!=manifest["checkpoint_sha256"]
            or summary["checkpoint_sha256"]!=goals["target_ckpt"]
            or summary["baseline_sha256"]!=goals["baseline_ckpt"]
            or summary["baseline_sha256"]!=manifest["base_sha256"]
            or summary["feature_identity"]!=manifest["feature_identity"]):
        raise ValueError(f"Uncertified source rollouts or summary at {root}")
    return summary,manifest,groups,goals


def deployment(before,after,s0,s1,source,group,args):
    indices=[source.read_csv_index(root/"candidate_deployment_per_scene.csv") for root in (before,after)]
    a,b=indices
    if len(a)!=NAVTEST_SCENES or a.keys()!=b.keys():
        raise ValueError("Full deployment scene lists differ")
    tokens=sorted(a)
    for t in tokens:
        if any(a[t][k]!=b[t][k] for k in ("log","baseline_num_safe")):
            raise ValueError(f"Changed log or frozen scene difficulty for {t}")
    ids=np.array([a[t]["log"] for t in tokens])
    strata=np.array([group.group_name(int(a[t]["baseline_num_safe"])) for t in tokens])
    arrays=[np.array([[float(index[t][k]) for k in source.METRICS] for t in tokens]) for index in indices]
    out={}
    for i,scope in enumerate(group.GROUPS):
        mask=np.ones(len(tokens),bool) if scope=="all" else strata==scope
        stats=source.report_group(arrays[1][mask], arrays[0][mask], ids[mask], np.random.default_rng(args.seed+i), args.bootstrap)
        values=[dict(zip(source.METRICS,(100*mat[mask].mean(0)).tolist())) for mat in arrays]
        for value,expected in zip(values,(s0,s1)):
            published=expected["deployment"]["baseline"][scope]
            if (stats["scenes"]!=published["scenes"] or
                    any(not np.isclose(v,published["candidate"][k],rtol=0,atol=1e-9) for k,v in value.items())):
                raise ValueError(f"Deployment values differ from published full report for group {scope}")
        out[scope]=dict(scenes=stats["scenes"],logs=stats["driving_logs"],reference=values[0],candidate=values[1],
                        delta_points=stats["delta_vs_round_000_points"],ci95_points=stats["paired_log_bootstrap_95ci_points"])
    return out


def assert_null(deploy,groups):
    def zero(value):
        return value is None or bool(np.equal(value,0).all())
    for scope,data in deploy.items():
        if (not all(zero(v) for v in data["delta_points"].values())
                or not all(zero(v) for v in (data["ci95_points"] or {}).values())):
            raise ValueError(f"Nonzero deployment self-contrast for {scope}")
    for designs in groups.values():
        for roles in designs.values():
            for schemes in roles.values():
                for metrics in schemes.values():
                    if any(not zero(m["delta"]) or not zero(m["delta_log_ci95"]) for m in metrics.values()):
                        raise ValueError("Nonzero goal self-contrast")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before",type=Path,required=True)
    p.add_argument("--after",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--bootstrap",type=int,default=10000)
    p.add_argument("--seed",type=int,default=20261125)
    p.add_argument("--require-zero",action="store_true")
    args=p.parse_args()
    before,after=args.before.resolve(strict=True),args.after.resolve(strict=True)
    output=args.output.resolve()
    if (args.require_zero and before!=after) or (not args.require_zero and before==after):
        p.error("An intentional self-comparison requires --require-zero")
    if args.bootstrap<100:
        p.error("At least 100 paired resamples are needed")
    s0,m0,d0,g0=experiment(before)
    s1,m1,d1,g1=experiment(after)
    if any(m0[k]!=m1[k] for k in REF_FIELDS) or s0["membership_sha256"]!=s1["membership_sha256"]:
        raise ValueError("Cannot compare different deployment inputs or frozen goal memberships")
    if not args.require_zero and s0["checkpoint_sha256"]==s1["checkpoint_sha256"]:
        raise ValueError("Repeated checkpoint identity")
    allowed_report=after/"followup_vs_previous.json"
    if (output.suffix!=".json" or
            any(root in output.parents for root in (before,after)) and (output!=allowed_report or args.require_zero)):
        p.error("Use a separate output file, or followup_vs_previous.json directly under the new run")
    native,group=native_modules()
    dep=deployment(before,after,s0,s1,native,group,args)
    goals=paired_goal_stats(d0,d1,g0,g1,args,group)
    if args.require_zero:
        assert_null(dep,goals)
    output.parent.mkdir(parents=True,exist_ok=True)
    stages=[dict(path=str(r),round=s["round"],label=s["followup"]["label"],checkpoint_sha256=s["checkpoint_sha256"])
            for r,s in ((before,s0),(after,s1))]
    write(output,dict(scenes=NAVTEST_SCENES,split="navtest",before=stages[0],after=stages[1],
          coefficients="delta = after - before; baseline in each goal statistic is before",
          deployment=dep,groups=goals,membership_sha256=s0["membership_sha256"],base_sha256=m0["base_sha256"],
          feature_identity=m0["feature_identity"],tokens_sha256=m0["tokens_sha256"],bootstrap_replicates=args.bootstrap,
          bootstrap_seed=args.seed,self_test=args.require_zero,
          units="Deployment on 0..100, safety, EP and PDMS in goal groups on 0..1, distance in m, angle in deg."))
    print(f"{len(dep)} deployment strata; frozen goal sets paired; self_test={args.require_zero}; report={output}")


if __name__=="__main__":
    main()
