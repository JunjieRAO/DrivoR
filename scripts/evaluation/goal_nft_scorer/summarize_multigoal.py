"""Aggregate paired native-goal deployment metrics by fixed pretraining difficulty."""

import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np
from evaluate_multigoal import E10_CSV_SHA, E10_EVAL, FIELDS, SCHEMA
from evaluate_scorer import OFFICIAL_SIZE, array_digest, digest, read
from summarize_online_ema import selection_transitions
from summarize_scorer import bucket, from_slot, miss, put, stats

from navsim.planning.script import summarize_goal_nft_navtest_deployment as deploy


def summarize(args):
    output = args.output
    manifest_file = output / "manifest.json"
    manifest = read(manifest_file)
    variants = tuple(manifest["variants"])
    if manifest["schema"] != SCHEMA or variants not in (
        ("e10_online", "arm_online"),
        ("e10_online", "arm_online", "winner_heads"),
    ):
        raise ValueError("Unexpected evaluator or scorer comparison")
    if (
        digest(E10_EVAL / "per_scene.csv") != manifest["e10_csv_sha256"]
        or manifest["e10_csv_sha256"] != E10_CSV_SHA
    ):
        raise ValueError("E10 deployment archive changed")
    with (E10_EVAL / "per_scene.csv").open() as stream:
        reference = {row["token"]: row for row in csv.DictReader(stream)}
    tokens = sorted(p.stem for p in (output / "scenes").glob("*.npz"))
    if (
        len(tokens) != manifest["n_scenes"]
        or not tokens
        or hashlib.sha256("\n".join(tokens).encode()).hexdigest() != manifest["tokens_sha256"]
        or not manifest["diagnostic"]
        and (len(tokens) != OFFICIAL_SIZE or set(tokens) != set(reference))
    ):
        raise ValueError("Missing or unexpected evaluation tokens")
    names = ("e10_deployed", *variants)
    identity = digest(manifest_file)
    values = np.empty((len(names), len(tokens), len(deploy.METRICS)))
    slots = np.empty((len(names), len(tokens)), dtype=np.int32)
    misses = np.empty((len(variants), len(tokens)), dtype=bool)
    groups, logs = [], []
    tmp = output / "per_scene.csv.tmp"
    with tmp.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "token",
                "log",
                "baseline_num_safe",
                "noise_sha256",
                "new_goals_sha256",
                "new_plans_sha256",
                *("slot_" + n for n in names),
                *(n + "_" + k for n in names for k in deploy.METRICS),
            ]
        )
        for i, token in enumerate(tokens):
            ref = reference[token]
            values[0, i] = [float(ref["online_" + k]) for k in deploy.METRICS]
            slots[0, i] = int(ref["slot_online"])
            with np.load(output / "scenes" / (token + ".npz"), allow_pickle=False) as row:
                if (
                    str(row["identity"]) != identity
                    or str(row["token"]) != token
                    or str(row["noise_sha256"]) != ref["noise_sha256"]
                ):
                    raise ValueError(f"Unpaired scene {token}")
                goals, plans, ranks = row["goals"], row["plans"], row["ranks"]
                labels = {k: row[k].astype(np.float64) for k in FIELDS}
                if (
                    goals.shape != (64, 4)
                    or plans.shape != (64, 8, 3)
                    or not np.isfinite(goals).all()
                    or not np.isfinite(plans).all()
                    or ranks.shape != (len(variants), 64)
                    or np.isnan(ranks).any()
                    or np.isposinf(ranks).any()
                    or not np.isfinite(ranks).any(axis=1).all()
                    or any(
                        v.shape != (64,) or not np.isfinite(v).all() or v.min() < 0 or v.max() > 1.000001
                        for v in labels.values()
                    )
                ):
                    raise ValueError(f"Invalid physical bank or scores at {token}")
                goals_id, plans_id = array_digest(goals), array_digest(plans)
                safe = (labels["nc"] == 1) & (labels["dac"] == 1) & (labels["ttc"] == 1)
                for j, slot in enumerate(ranks.argmax(1)):
                    slots[j + 1, i] = slot
                    values[j + 1, i] = from_slot(labels, safe, slot)
                    misses[j, i] = miss(labels, safe, slot)
            count = int(ref["baseline_num_safe"])
            groups.append(bucket(count))
            logs.append(ref["log"])
            writer.writerow(
                [
                    token,
                    ref["log"],
                    count,
                    ref["noise_sha256"],
                    goals_id,
                    plans_id,
                    *slots[:, i].tolist(),
                    *values[:, i].ravel().tolist(),
                ]
            )
    os.replace(tmp, output / "per_scene.csv")
    groups, logs = np.asarray(groups), np.asarray(logs)
    by_group, changes = {}, {}
    for gi, group in enumerate(("all", "0", "1-4", "5-16", "17-64", "0-16")):
        mask = (
            np.ones(len(tokens), bool)
            if group == "all"
            else (groups != "17-64" if group == "0-16" else groups == group)
        )
        if not mask.any():
            continue
        pairs = list(itertools.combinations(range(len(names)), 2))
        for b, a in pairs:
            if names[a] == "winner_heads" and names[b] == "arm_online":
                # Orient the final comparison as full scorer minus winner heads.
                a, b = b, a
            key = f"{names[a]}_vs_{names[b]}"
            by_group.setdefault(key, {})[group] = stats(
                values[a, mask], values[b, mask], logs[mask], args, gi
            )
            if a and b:
                result = selection_transitions(
                    values[a, mask], values[b, mask], slots[a, mask], slots[b, mask], logs[mask], args, gi
                )
                result["missed_higher_pdms_safe"] = {names[j]: int(misses[j - 1, mask].sum()) for j in (b, a)}
                changes.setdefault(key, {})[group] = result
    if not manifest["diagnostic"]:
        published = read(E10_EVAL / "summary.json")["deployment"]["online_vs_frozen"]
        if len(set(logs)) != 136:
            raise ValueError("Expected 136 official driving logs")
        for group, row in by_group["arm_online_vs_e10_deployed"].items():
            np.testing.assert_allclose(
                [row["reference"][k] for k in deploy.METRICS],
                [published[group]["candidate"][k] for k in deploy.METRICS],
                atol=1e-8,
                rtol=0,
            )
    data = {
        "scenes": len(tokens),
        "driving_logs": len(set(logs)),
        "round": manifest["round"],
        "diagnostic": manifest["diagnostic"],
        "comparisons": by_group,
        "same_bank_selection": changes,
        "paired_log_bootstrap_replicates": args.bootstrap,
        "seed": args.seed,
        "manifest": manifest,
    }
    put(output / "summary.json", (json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
    print(json.dumps(by_group["arm_online_vs_e10_deployed"]["all"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261125)
    summarize(parser.parse_args())
