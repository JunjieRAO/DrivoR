"""Compare full adaptive R100 + online scorer against the archived E5 + online scorer."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from evaluate_followup import NAVTEST_SCENES, read
from summarize_followup import native_modules, write


E10 = Path("/mnt/workspace/roa7sgh/DrivoR/exp/ke/fm_goal_nft_e5_online_scorer_ema095_round100_20261126_164637/navtest_v1_online_ema")
E10_CSV_SHA = "678a76a252a951888fab7a433d21744bacf5c277cfe109ea42b24c7acea0f893"
E10_SCORER_SHA = "d7b92aa442cb2d7ebba1bd1c2ba1bf028ccbb264d434a7f69bfeb95491fa7668"


def load_rows(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_token = {r["token"]: r for r in rows}
    if len(rows) != NAVTEST_SCENES or len(by_token) != len(rows):
        raise ValueError(f"Incomplete or repeated navtest scenes in {path}")
    return by_token


def compare(root):
    native, groups = native_modules()
    reference = read(E10 / "summary.json")
    ref_csv = E10 / "per_scene.csv"
    if (reference["scorer_checkpoint_sha256"] != E10_SCORER_SHA or
            hashlib.sha256(ref_csv.read_bytes()).hexdigest() != E10_CSV_SHA):
        raise ValueError("The control differs from the completed E5 + online scorer evaluation")
    manifest = read(root / "round_100/manifest.json")
    summary = read(root / "summary.json")
    if (manifest["round"] != 100 or manifest["followup"].get("deployment_scorer") != "online"
            or manifest["followup"]["expected_nft"]["rescue_strategy"] != "adaptive"
            or manifest["feature_identity"] != reference["fixed_bank"]["feature_identity"]
            or manifest["tokens_sha256"] != reference["fixed_bank"]["token_sha256"]
            or summary["checkpoint_sha256"] != manifest["checkpoint_sha256"]):
        raise ValueError("Candidate rollout differs from the requested experiment or control inputs")
    before, after = load_rows(ref_csv), load_rows(root / "candidate_deployment_per_scene.csv")
    if before.keys() != after.keys():
        raise ValueError("Navtest token sets differ")
    tokens = sorted(before)
    for token in tokens:
        if any(before[token][k] != after[token][k] for k in ("log", "baseline_num_safe")):
            raise ValueError(f"Different driving log or difficulty group for {token}")
        with np.load(root / "round_100/scenes" / f"{token}.npz", allow_pickle=False) as row:
            if str(row["noise_sha256"][0]) != before[token]["noise_sha256"]:
                raise ValueError(f"Native deployment noise differs for {token}")
    labels = np.array([int(before[t]["baseline_num_safe"]) for t in tokens])
    logs = np.array([before[t]["log"] for t in tokens])
    b, a = [np.array([[float(entries[t][prefix + m]) for m in native.METRICS] for t in tokens])
            for entries,prefix in ((before,"online_"), (after,""))]
    strata = np.array([groups.group_name(i) for i in labels])
    report = {}
    for i, name in enumerate((*groups.GROUPS, "0-16")):
        mask = np.ones(len(labels), bool) if name == "all" else labels <= 16 if name == "0-16" else strata == name
        observed = native.report_group(a[mask], b[mask], logs[mask], np.random.default_rng(20261125+i), 10000)
        av, bv = [{k: float(v) for k, v in zip(native.METRICS, 100*x[mask].mean(axis=0), strict=True)} for x in (a,b)]
        for k in native.METRICS:
            known = reference["deployment"]["online_vs_frozen"][name]["candidate"][k]
            if not np.isclose(known, bv[k], atol=1e-7, rtol=0):
                raise ValueError(f"Failed to reproduce reference metric {name}/{k}")
        transitions = {}
        for m in ("selected_safe","safe_hit_at_64"):
            col = native.METRICS.index(m)
            delta = (a[mask]-b[mask])[:,col]
            transitions[m] = dict(gained=int((delta>0).sum()),lost=int((delta<0).sum()))
        report[name] = dict(scenes=int(mask.sum()), logs=int(len(set(logs[mask]))), E5_online=bv, adaptive_online=av,
                            delta=observed["delta_vs_round_000_points"], ci95=observed["paired_log_bootstrap_95ci_points"],
                            transitions=transitions)
    write(root / "vs_e5_online.json", dict(navtest_scenes=len(tokens), bootstrap_driving_logs=10000,
          deployment_scorer="online", candidate_checkpoint_sha256=manifest["checkpoint_sha256"],
          control_scorer_sha256=E10_SCORER_SHA, all_deployment_noise_matched=True, groups=report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    compare(parser.parse_args().output.resolve(strict=True))
