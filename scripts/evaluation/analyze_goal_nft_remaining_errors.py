"""One-core descriptive audit of four already evaluated fixed-goal NAVSIM rounds."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


ROUNDS = (0, 25, 50, 100)
GROUPS = ("all", "0", "1-4", "5-16", "17-64")
COMBOS = tuple("+".join(k for i,k in enumerate(("NC", "DAC", "TTC")) if mask & (1 << i)) or "safe"
               for mask in range(8))


def group(num):
    return "0" if num == 0 else "1-4" if num < 5 else "5-16" if num < 17 else "17-64"


def read(path, round_id):
    with np.load(path, allow_pickle=False) as inp:
        if str(inp["token"]) != path.stem or int(inp["round"]) != round_id:
            raise ValueError(f"Scene identity mismatch at {path}")
        source = {name: inp[name] for name in ("safe","rank_scores","pdm","nc","dac","ttc","eligible","noise_sha256","feature_identity")}
    if any(source[name].shape != (4,64) for name in ("safe","rank_scores","pdm","nc","dac","ttc")) or source["eligible"].shape != (64,):
        raise ValueError(f"Invalid array shape at {path}")
    if not np.array_equal(source["safe"], (source["nc"]==1) & (source["dac"]==1) & (source["ttc"]==1)):
        raise ValueError(f"Invalid safety at {path}")
    if not np.isfinite(source["pdm"]).all():
        raise ValueError(f"Invalid PDM at {path}")
    return source


def metrics(data, base_zero):
    d0 = data["safe"][0].astype(bool)
    eligible = data["eligible"].astype(bool)
    zero = eligible & ~data["safe"].any(axis=0)
    scores = data["rank_scores"][0]
    if np.isnan(scores).any() or np.isposinf(scores).any() or not np.isfinite(scores).any():
        raise ValueError("Nonfinite deployment scorer")
    sel = int(np.argmax(scores))
    bad = [data[k][0,sel] != 1 for k in ("nc","dac","ttc")]
    mask = sum((int(f) << bit) for bit,f in enumerate(bad))
    pdm = data["pdm"][0]
    safe_best = float(pdm[d0].max()) if d0.any() else None
    delta = max(0.,safe_best - float(pdm[sel])) if safe_best is not None else 0.
    return dict(scenes=1,selected_safe=int(d0[sel]),selected_unsafe=int(not d0[sel]),nc_fail=int(bad[0]),
                dac_fail=int(bad[1]),ttc_fail=int(bad[2]),first_draw_any_safe=int(d0.any()),
                first_draw_no_safe=int(not d0.any()),unsafe_selection_has_safe_choice=int(not d0[sel] and d0.any()),
                safe_higher=int(delta>0), safe_higher_gt1e8=int(delta>1e-8), safe_higher_at_least_one_point=int(delta >= .01),
                unsafe_selection_safe_higher=int(not d0[sel] and delta>0), safe_selection_safe_higher=int(d0[sel] and delta>0),
                sum_positive_safe_oracle_pdm_gain=delta, scenes_eligible=int(eligible.any()),
                no_eligible=int(not eligible.any()), eligible_goals=int(eligible.sum()),
                zero_of_four_eligible_goals=int(zero.sum()), any_zero_of_four_eligible=int(zero.any()),
                all_eligible_zero_of_four=int(eligible.any() and zero.sum()==eligible.sum()),
                base_zero_eligible_now_some_safe=int((base_zero & ~zero).sum()),
                base_some_safe_eligible_now_zero=int((~base_zero & zero).sum()),
                **{"combination_"+label:int(mask==i) for i,label in enumerate(COMBOS)})


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--eval",type=Path,required=True)
    p.add_argument("--official",type=Path,required=True)
    args=p.parse_args()
    with args.official.open(encoding="utf-8-sig", newline="") as f:
        official={r["token"]:int(r["num_safe"]) for r in csv.DictReader(f)}
    if len(official)!=12146:
        raise ValueError("Expected full official navtest")
    store=args.eval/"diagnostics"/"scorer_failure_residual_goals"
    store.mkdir(parents=True,exist_ok=True)
    manifests={}
    for n in ROUNDS:
        folder = args.eval/f"round_{n:03d}"
        manifests[n] = json.loads((folder/"manifest.json").read_text())
        if {p.stem for p in (folder/"scenes").glob("*.npz")} != official.keys():
            raise ValueError(f"Round {n} differs from the official navtest set")
        if n and any(manifests[n][k]!=manifests[0][k] for k in
                     ("feature_identity","tokens_sha256","source_sha256","base_sha256","config_sha256","scorer_sha256","noise_stream")):
            raise ValueError("Nonpaired evaluation manifests")
    summary={str(n):{name:{} for name in GROUPS} for n in ROUNDS}
    with TemporaryDirectory(dir=store) as folder:
        tmp=Path(folder)
        with gzip.open(tmp/"per_scene.csv.gz","wt",encoding="utf-8",newline="") as f:
            writer=None
            for token,count in sorted(official.items()):
                for n in ROUNDS:
                    data=read(args.eval/f"round_{n:03d}"/"scenes"/f"{token}.npz", n)
                    if not n:
                        if data["safe"][0].sum()!=count:
                            raise ValueError(f"Frozen deployment count mismatch at {token}")
                        anchor=data
                        base_zero=data["eligible"] & ~data["safe"].any(axis=0)
                    elif any(not np.array_equal(anchor[k],data[k]) for k in ("eligible","noise_sha256","feature_identity")):
                        raise ValueError(f"Unpaired goal bank/noise at {token}")
                    obs=metrics(data,base_zero)
                    if writer is None:
                        writer=csv.DictWriter(f,fieldnames=("token","group","round",*obs.keys()))
                        writer.writeheader()
                    writer.writerow(dict(token=token,group=group(count),round=n,**obs))
                    for bucket in ("all",group(count)):
                        acc=summary[str(n)][bucket]
                        for k,v in obs.items():
                            acc[k]=acc.get(k,0)+v
        for record in summary.values():
            for d in record.values():
                assert d["selected_safe"]+d["selected_unsafe"]==d["scenes"]
                assert sum(d["combination_"+label] for label in COMBOS[1:])==d["selected_unsafe"]
                assert d["no_eligible"]+d["scenes_eligible"]==d["scenes"]
                d["fraction_zero_of_four_over_eligible_goals"]=d["zero_of_four_eligible_goals"]/max(d["eligible_goals"],1)
                d["fraction_any_zero_of_four_over_eligible_scenes"]=d["any_zero_of_four_eligible"]/max(d["scenes_eligible"],1)
                d["fraction_all_eligible_zero_over_eligible_scenes"]=d["all_eligible_zero_of_four"]/max(d["scenes_eligible"],1)
                d["mean_gain_points_among_missed"]=100*d["sum_positive_safe_oracle_pdm_gain"]/max(d["safe_higher"],1)
        identity=hashlib.sha256(args.official.read_bytes()).hexdigest()
        bundle=dict(definitions=dict(split="NAVSIM v1 navtest; 12,146 scenes, fixed round-0 difficulty bins",
                          select="Argmax of frozen scorer rank_scores[0] over the native 64; true NC/DAC/TTC require == 1",
                          candidate="All 64 first-draw slots, regardless of endpoint screen; safe=NC=DAC=TTC=1",
                          safe_higher="True PDMS strictly greater than the selected candidate; includes both safe and unsafe selected cases",
                          residual="Eligible fixed native goal under endpoint/navigation screen, all 4 observed draws unsafe; this is a sample outcome",
                          residual_scene="All requires >=1 eligible goal. Overlapping at-least-one group includes all-eligible-zero scenes.",
                          events="NC, DAC, TTC failure counts can overlap; combination_* are exclusive",
                          transition="Compare fixed eligible goal to round 0 (4 paired native draws)."),
                    official_table_sha256=identity,checkpoint_sha256={str(n):m["checkpoint_sha256"] for n,m in manifests.items()},
                    results=summary)
        (tmp/"summary.json").write_text(json.dumps(bundle,indent=2,allow_nan=False)+"\n")
        for name in ("per_scene.csv.gz","summary.json"):
            os.replace(tmp/name,store/name)
    print("Wrote", store,flush=True)


if __name__=="__main__":
    main()
