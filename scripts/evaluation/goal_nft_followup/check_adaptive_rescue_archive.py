"""Replay the production adaptive search against the frozen validation experiment's per-draw labels."""
import argparse
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from navsim.agents.drivoR.fm_generator import FlowMatchingGenerator
from navsim.agents.drivoR.fm_goal_adaptive_rescue import SCORE_FIELDS, search_adaptive
from navsim.agents.drivoR.fm_goal_planning_rescue import sample_with_fork
from navsim.agents.drivoR.fm_goal_training_scorer import TrainingFMGoalNFTScorer


SOURCE = Path("/mnt/workspace/roa7sgh/DrivoR/exp/ke/training_drivoR_FM_Goal_Nav1_25epochs/11.23_13.45")
DEFAULT_TOKENS = ("b25bde4ed9545d13", "a92e733e0f1b5098", "1e1d14980ebe5c75")


def check_scene(row, work, model, scorer, noise_for, totals, *, mixed_only=False):
    token = row["token"]
    expected = {item["slot"]: item for item in row["goals"]}
    with np.load(work / "baseline_raw" / (token + ".npz")) as raw:
        scene = torch.from_numpy(raw["scene_features"])[None]
        ego = torch.from_numpy(raw["ego_history"])[None]
        goals = raw["goals"]
    with np.load(work / "followup_raw" / (token + ".npz")) as data:
        plans = data["native"].transpose(1, 0, 2, 3)
    g = torch.from_numpy(goals)[None]
    screen = scorer.screen([token], [goals], [ego[0, -1, -4:].numpy()])[0]
    slots = np.flatnonzero(screen["eligible"])
    if not len(slots):
        if expected:
            raise ValueError(f"Empty eligible set for archived case {token}")
        return
    native = scorer.score([token], [plans[slots].reshape(-1, 8, 3)], [goals], [np.repeat(slots, 4)])[0]
    labels = {k: np.asarray(native[k]).reshape((len(slots), 4, *np.shape(native[k])[1:])) for k in SCORE_FIELDS}
    unsafe = labels["negative"].astype(bool)
    active = unsafe.any(axis=1) & ~labels["positive"].any(axis=1)
    all_negative = unsafe.all(axis=1)
    if set(slots[all_negative]) != expected.keys():
        raise ValueError(f"Native four-draw labels disagree with frozen archive at {token}")
    # Batch the original all-negative slots in the archive's order before checking new mixed triggers.
    noise = torch.stack([noise_for([token], f"holdout/{i}", 64, torch.device("cpu"))[0] for i in range(4)], dim=1)
    for mixed, selected_rows in ((False, np.flatnonzero(all_negative)), (True, np.flatnonzero(active & ~all_negative))):
        if mixed_only and not mixed:
            continue
        tag = "mixed" if mixed else "all_negative"
        for offset in range(0, len(selected_rows), 8):
            idx = selected_rows[offset:offset+8]
            ids = slots[idx]
            repeated = np.repeat(ids, 4)
            term, predicted, mid = sample_with_fork(model, scene, ego, g[:, repeated], noise[ids].reshape(1, -1, 8, 4), fork_step=7)
            src = torch.from_numpy(plans[ids].copy())
            if (predicted.reshape_as(src)[..., :2]-src[..., :2]).abs().max() >= .015:
                raise ValueError(f"Unexpected validation noise or base generator for {token}")
            fields = {k: values[idx] for k, values in labels.items()}
            got_slots, ends, scores, modes = search_adaptive(
                model, scene, ego, g, ids, mid.reshape(-1, 4, 8, 4), term.reshape(-1, 4, 8, 4),
                src, fields, scorer, 0, 1, token)
            if set(got_slots) != set(ids) or len(ends) != len(got_slots) or not torch.isfinite(ends).all():
                raise ValueError(f"Missing, invalid, or unaligned adaptive candidates at {token}")
            for slot in ids:
                which = np.flatnonzero(got_slots == slot)
                marks = np.stack([scores["safe"][which], scores["positive"][which]], axis=1).astype(int).tolist()
                draws = np.asarray(modes)[which]
                if len(marks) not in (4, 8, 12, 16, 20) or any(p for _, p in marks[:-4]):
                    raise ValueError(f"Unexpected search budget or early stop: {token}:{slot}")
                if len(marks) < 20 and not any(p for _, p in marks[-4:]):
                    raise ValueError(f"Search stopped before complete positive: {token}:{slot}")
                for b in range(0, len(marks), 4):
                    observed_safe = mixed or any(s for s, _ in marks[:b])
                    need = "directed" if observed_safe else "random1" if b == 0 else "random2"
                    if (draws[b:b+4] != need).any():
                        raise ValueError(f"Unexpected branch {token}:{slot} batch {b//4+1}")
                    totals[tag + "_" + need + "_batches"] += 1
                if not mixed:
                    reference = expected[int(slot)]["two"]
                    if marks != reference:
                        raise ValueError(f"Archive label mismatch at {token}:{slot}: got {marks}, expected {reference}")
                totals[tag + "_goals"] += 1
                totals[tag + "_draws"] += len(marks)
                totals[tag + "_positive_hits"] += int(any(p for _, p in marks))
    totals["scenes"] += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all-scenes", action="store_true")
    group.add_argument("--tokens", nargs="+", default=DEFAULT_TOKENS)
    args = parser.parse_args()
    work = args.source / "goal_ablation_val_20261125"
    archive = work / "paired_20_random_scale_ablation_20261126_v1/paired.json.gz"
    with gzip.open(archive, "rt") as file:
        rows = json.load(file)
    mixed_tokens = set()
    if not args.all_scenes:
        by_token = {r["token"]: r for r in rows}
        rows = [by_token[t] for t in args.tokens]
        if tuple(args.tokens) == DEFAULT_TOKENS:
            # These extra scenes exercise the expanded trigger. The first three alone
            # reproduce the 145 all-negative goals and 2,004 published draws.
            mixed_tokens = {"c76b489f3e6e5473", "b600e145caf35f51", "8328170107755e97"}
            rows.extend(by_token[t] for t in sorted(mixed_tokens))
    sys.path.insert(0, str(work / "tools"))
    from infer import noise_for  # Frozen validation noise used to build the archive.

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = FlowMatchingGenerator(OmegaConf.load(args.source / "code/hydra/config.yaml").agent.config)
    checkpoint = args.source / "lightning_logs/version_0/checkpoints/last.ckpt"
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)["state_dict"]
    prefix = "agent._drivor_model.fm_generator."
    model.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}, strict=True)
    model.eval().requires_grad_(False)
    del state
    manifest = json.loads((work / "manifest.json").read_text())
    scorer = TrainingFMGoalNFTScorer(Path(manifest["metric_cache_path"]), num_workers=0)
    scorer.track_rescue_endpoints = True
    totals = Counter()
    try:
        with torch.inference_mode():
            for row in rows:
                check_scene(row, work, model, scorer, noise_for, totals, mixed_only=row["token"] in mixed_tokens)
    finally:
        scorer.close()
    if not args.all_scenes and tuple(args.tokens) == DEFAULT_TOKENS and not totals["mixed_goals"]:
        raise ValueError("Diagnostics did not exercise an initially mixed eligible goal")
    print(json.dumps(totals, sort_keys=True))


if __name__ == "__main__":
    main()
