"""Recompute native goals and 64 closed-loop rollouts on the held-out NAVSIM trainval logs."""
import argparse
import csv
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from evaluate_online_ema import E5_SHA, E5_TRAIN
from evaluate_scorer import array_digest, digest, read, select
from navsim.agents.drivoR import fm_goal_nft_scoring as scoring
from navsim.agents.drivoR.fm_goal_online_scorer import scorer_parameters
from navsim.planning.script import evaluate_drivor_goal_nft_fixed as native


ROOT = native.RUN / "goal_ablation_val_20261125"
BASE = native.RUN / "lightning_logs/version_0/checkpoints/last.ckpt"
BASE_SHA = "0627a41ed0335c8c5b5b1ae83c467e1fa5c4b23cf66bfb243112d8d7fd586a13"
FIELDS = ("safe", "nc", "dac", "ttc", "ep", "comfort", "pdm", "ddc", "goal_pass", "eligible",
          "goal_unoccupied", "goal_dac", "goal_outside_route", "navigation_veto")


class GoalDiagnosticScorer(scoring.FMGoalNFTScorer):
    def _run(self, data):
        labels = super()._run(data)
        _, token, goals, _, _, _ = data
        scorer = self.workers.scorer
        # DDC requires progress over a time interval. At a single goal, report route occupancy separately.
        labels["ddc"] = scorer._weighted_metrics[scoring.WeightedMetricIndex.DRIVING_DIRECTION, 1:].copy()
        cache = self.load_cache(token)
        coords = scoring.state_array_to_coords_array(scoring._global_goal_states(cache, goals), scorer._vehicle_parameters)
        area = cache.drivable_area_map
        lanes = area.get_indices_of_map_type([scoring.Layer.LANE, scoring.Layer.LANE_CONNECTOR])
        route = set(cache.route_lane_ids)
        ids = [i for i in lanes if area.tokens[i] in route]
        in_route = area.points_in_polygons(coords[:, :, -1:])[ids, :, 0, 0].any(0)
        labels["goal_outside_route"] = ~in_route
        return labels


def load_online(model, side_path):
    state = torch.load(side_path, map_location="cpu", weights_only=False)
    if state.get("version") not in (1, 2) or state.get("round") != 100 or state.get("pair_weight") != 0:
        raise ValueError("Expected a round 100 online scorer without total-score rank")
    if state.get("component_rank_weight", 0) != 0:
        raise ValueError("Unexpected component-ranking supervision")
    named = scorer_parameters(model, full=state["version"] == 2)
    if set(named) != set(state["online"]):
        raise ValueError("Incompatible scorer state")
    for name, param in named.items():
        value = state["online"][name]
        if value.dtype != param.dtype or value.shape != param.shape or not torch.isfinite(value).all():
            raise ValueError(f"Invalid scorer parameter {name}")
        param.copy_(value)


def holdout():
    meta = read(ROOT / "manifest.json")
    audit = read(ROOT / "manifest_audit.json")
    rows = {r["token"]:r["log_name"] for r in meta["rows"]}
    if (len(rows) != 18179 or len(meta["rows"]) != len(rows) or len(set(rows.values())) != 214
            or any(audit[k] != 0 for k in ("val_train_shared_tokens", "val_test_shared_tokens",
                                             "val_train_shared_drive_names", "val_test_shared_drive_names"))):
        raise ValueError("Validation split identity mismatch")
    with (ROOT / "cohort.csv").open() as f:
        safe = {r["token"]:int(r["baseline_safe"]) for r in csv.DictReader(f)}
    if set(rows) != set(safe):
        raise ValueError("Incomplete difficulty assignments")
    return rows, safe, Path(meta["metric_cache_path"])


def inputs(batch, device):
    values = {k:[] for k in ("scene_features", "ego_history", "noise", "goals", "expert")}
    for token in batch:
        with np.load(ROOT/"baseline_raw"/(token+".npz"), allow_pickle=False) as f:
            if str(f["token"]) != token or str(f["checkpoint_sha256"]) != BASE_SHA:
                raise ValueError(f"Wrong cached encoder or scene for {token}")
            for k in values:
                values[k].append(f[k])
    return [torch.as_tensor(np.stack(v), device=device) for v in values.values()]


@torch.inference_mode()
def evaluate(args):
    rank, world = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    device = torch.device("cuda", int(os.getenv("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    logs, safe, metric_cache = holdout()
    tokens = sorted(logs, key=lambda t:(logs[t], t))
    if args.smoke:
        # Draw from multiple difficulty groups and cache logs even for a short smoke.
        groups = [[t for t in tokens if lo <= safe[t] <= hi] for lo, hi in ((0,0),(1,4),(5,16),(17,64))]
        tokens = [group[i] for i in range(args.smoke) for group in groups if i < len(group)]
    cfg = read(args.train/"config.json")
    if Path(cfg["base_checkpoint"]).resolve() != BASE.resolve() or cfg["sampling_steps"] != 8:
        raise ValueError("Expected the eight-step FM_GOAL-last family")
    checkpoint = args.train/"round_100.ckpt"
    side_file = args.train/"scorer_round_100.pt"
    if digest(BASE) != BASE_SHA:
        raise ValueError("FM_GOAL supervised checkpoint changed")
    agent = native.load_agent(native.RUN/"code/hydra/config.yaml", checkpoint, device)
    model = agent._drivor_model.eval()
    load_online(model, side_file)
    # E10 froze its goal head. Test its goal replay only on that historical arm.
    historical = args.train.name == "fm_goal_nft_e5_online_scorer_ema095_round100_20261126_164637"
    scene_dir = args.out/"scenes"
    scene_dir.mkdir(parents=True, exist_ok=True)
    identity = native.run_manifest(args.out/"manifest.json", dict(schema=1, stage="native_goal_val",
        split="navtrain.val_logs", baseline_sha256=BASE_SHA, checkpoint_sha256=digest(checkpoint),
        scorer_sha256=digest(side_file), val_manifest=digest(ROOT/"manifest.json"),
        cohort_sha256=digest(ROOT/"cohort.csv"), evaluator_sha256=digest(__file__),
        n_scenes=len(tokens), tokens_sha256=hashlib.sha256("\n".join(sorted(tokens)).encode()).hexdigest(),
        metric_cache=str(metric_cache), smoke_per_group=args.smoke, sampler_steps=8))
    sim = GoalDiagnosticScorer(metric_cache, args.workers)
    pending = [t for t in tokens[rank::world] if not (scene_dir/(t+".npz")).is_file()]
    try:
        for offset in range(0, len(pending), args.batch_size):
            batch = pending[offset:offset+args.batch_size]
            scene, history, noise, archived_goals, experts = inputs(batch, device)
            ego = history[:, -1]
            goals = native.get_native_goals(model.fm_generator, scene, ego)
            if historical:
                native.audit_goals(goals, archived_goals, batch)
            _, plans = native.sample_fixed_goals(model.fm_generator, scene, ego, goals, noise)
            if plans.shape != (len(batch),64,8,3) or not plans.isfinite().all() or not goals.isfinite().all():
                raise ValueError("Invalid goal or trajectory")
            ranks, slots, _ = select(model, plans, scene, history)
            rows = sim.baseline(batch, plans.cpu().numpy(), goals.cpu().numpy(), ego[:, -4:].cpu().numpy())
            for i, (t,row) in enumerate(zip(batch, rows, strict=True)):
                payload = {k:row[k] for k in FIELDS}
                if any(v.shape != (64,) or not np.isfinite(v).all() for v in payload.values()):
                    raise ValueError(f"Invalid label for {t}")
                payload.update(identity=identity, token=t, log=logs[t], base_safe=safe[t],
                               ranks=ranks[i], selected=slots[i], goals=goals[i].cpu().numpy(),
                               plans=plans[i].cpu().numpy(), expert=experts[i].cpu().numpy(),
                               noise_sha256=array_digest(noise[i].cpu().numpy()))
                native.atomic(scene_dir/(t+".npz"), lambda f:np.savez_compressed(f, **payload))
            if offset == 0 or offset//args.batch_size % 50 == 0:
                print(f"val rank {rank}: {min(offset+len(batch),len(pending))}/{len(pending)}",flush=True)
    finally:
        sim.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", type=int, default=0)
    evaluate(parser.parse_args())

