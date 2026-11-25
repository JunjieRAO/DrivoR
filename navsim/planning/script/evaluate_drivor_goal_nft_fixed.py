"""Paired NAVSIM v1 navtest evaluation of a frozen-goal A checkpoint, in physical candidate-slot order."""
import argparse
import csv
import fcntl
import hashlib
import inspect
import json
import os
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from navsim.agents.drivoR import fm_goal_nft_scoring as scoring
from navsim.agents.drivoR.fm_goal_nft_model import get_native_goals, sample_fixed_goals
from navsim.agents.drivoR.fm_nft_runtime import expert_poses_batch, index_metric_scenes, load_agent


RUN = Path("/mnt/workspace/roa7sgh/DrivoR/exp/ke/training_drivoR_FM_Goal_Nav1_25epochs/11.23_13.45")
DATA = Path("/mnt/workspace/hru4sgh/NAVSIM/dataset")
K, DRAWS = 64, 4
FIELDS = ("safe", "positive", "nc", "dac", "ttc", "ep", "pdm", "comfort", "progress_m",
          "plan_goal_error_m", "sim_goal_error_m", "plan_goal_heading_error_deg", "goal_progress_m", "route_ok")
SHAPES = dict(plans=(4,64,8,3), rank_scores=(4,64), goals=(64,4), expert=(8,3), eligible=(64,),
              noise_seeds=(4,), noise_sha256=(4,), ade_expert_m=(4,64), winner=(), round=(),
              feature_identity=(), capture_rank=(), capture_batch=(), capture_row=(),
              goal_replay_max_xy_m=(), goal_replay_max_heading_deg=(), goal_replay_over_old_tolerance=(),
              log_name=(), token=(), checkpoint_sha256=(), identity=(), **{k:(4,64) for k in FIELDS})
REPLAY_SHAPES = {
    "replay_rank_e2e": (64,), "replay_rank_archived": (64,),
    "replay_selected_e2e": (), "replay_selected_archived": (),
    "replay_top2_margin": (3,), "replay_max_abs_finite_score_error": (2,),
    "replay_inf_mismatch_count": (2,), "replay_max_xy_error_m": (),
    "replay_max_raw_yaw_error_rad": (), "replay_max_circular_yaw_error_rad": (),
    "replay_raw_yaw_wrap_count": (), "replay_xy_over_5mm_candidates": (),
    "replay_xy_over_original_tolerance_candidates": (), "replay_yaw_over_007rad_candidates": (),
}


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(8 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def atomic(path, write):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        partial = Path(tmp.name)
        try:
            write(tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
    try:
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def validate_checkpoint(args, verified):
    base = Path(verified["checkpoint"]["path"]).resolve()
    path = (args.checkpoint or base).resolve()
    sha = digest(path)
    base_sha = verified["checkpoint"]["sha256"]
    if args.round == 0:
        if sha != base_sha:
            raise ValueError("Round zero must have the verified original checkpoint SHA256")
    else:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        nft = checkpoint.get("nft", {})
        if (checkpoint.get("global_step") != args.round or nft.get("round") != args.round
                or nft.get("training_scheme") != "goal-nft-experiment-a-v1"
                or nft.get("trainable") != "fm_generator.dit"
                or Path(nft["base_checkpoint"]).resolve() != base):
            raise ValueError("Wrong NFT scheme, base or completed round")
        if digest(base) != base_sha:
            raise ValueError("Base file no longer matches verified checkpoint")
        source = torch.load(base, map_location="cpu", weights_only=False, mmap=True)["state_dict"]
        weights = checkpoint["state_dict"]
        if weights.keys() != source.keys():
            raise ValueError("Original and NFT checkpoint parameter sets differ")
        for name, param in weights.items():
            if not name.startswith("agent._drivor_model.fm_generator.dit.") and not torch.equal(param, source[name]):
                raise ValueError(f"Unexpected change to frozen weights: {name}")
    return path, sha


def capture_index(verified):
    capture = Path(verified["capture_dir"])
    files = sorted(capture.glob("rank_*/batch_*.npz"))
    if len(files) != verified["shards"] or list(capture.glob("rank_*/*.partial")):
        raise ValueError("Invalid or incomplete official capture file set")
    loc = {}
    for path in files:
        with np.load(path, allow_pickle=False) as batch:
            for key, expected in (("checkpoint_path", "path"), ("checkpoint_size", "size"),
                                  ("checkpoint_mtime_ns", "mtime_ns")):
                if batch[key].item() != verified["checkpoint"][expected]:
                    raise ValueError(f"Capture metadata mismatch in {path}: {key}")
            for i, token in enumerate(batch["tokens"].tolist()):
                if token in loc or Path(token).name != token:
                    raise ValueError(f"Duplicate or invalid navtest token {token}")
                loc[token] = (path, i)
    csv_path = Path(verified["official_csv"])
    if digest(csv_path) != verified["official_csv_sha256"]:
        raise ValueError("Official navtest CSV differs from verified baseline")
    with csv_path.open(encoding="utf-8-sig") as f:
        official = {r["token"] for r in csv.DictReader(f) if r["token"] != "average"}
    if len(loc) != 12146 or loc.keys() != official or verified["valid_scenes"] != len(loc):
        raise ValueError("Capture and full official navtest token lists differ")
    return loc


@lru_cache(maxsize=4)
def capture_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {k:data[k] for k in ("tokens", "goals", "noise", "proposals", "rank_scores")}


def seeded_noise(token, rep, stream):
    key = f"drivor-goal-nft-navtest-v1/{stream}/{token}/{rep}".encode()
    seed = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") % (2**63 - 1)
    return seed, torch.randn((K, 8, 4), generator=torch.Generator(device="cpu").manual_seed(seed))


def check_resume(path, token, identity):
    if not path.exists():
        return False
    with np.load(path, allow_pickle=False) as stored:
        if str(stored["identity"]) != identity or str(stored["token"]) != token:
            raise ValueError(f"Cannot resume from another run or token: {path}")
        required = SHAPES | (REPLAY_SHAPES if int(stored["round"]) == 0 else {})
        if any(key not in stored or stored[key].shape != shape for key, shape in required.items()):
            raise ValueError(f"Incomplete scene file: {path}")
    return True


def run_manifest(path, values):
    payload = json.dumps(values, sort_keys=True, indent=2).encode()
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            if path.read_bytes() != payload:
                raise ValueError(f"Output directory belongs to a different experiment: {path}")
        else:
            atomic(path, lambda f:f.write(payload))
    return hashlib.sha256(payload).hexdigest()


def replay_diagnostics(poses, archive, end_to_end, on_archived_poses, recorded):
    """Record paired raw scorer outputs. The archive is the official deployment observation."""
    if not torch.isfinite(poses).all() or not torch.isfinite(archive).all():
        raise ValueError("Nonfinite trajectory during baseline replay")
    rank_rows = torch.stack((recorded, end_to_end, on_archived_poses), dim=1)
    if (torch.isnan(rank_rows).any() or torch.isposinf(rank_rows).any()
            or not torch.isfinite(rank_rows).any(dim=-1).all()):
        raise ValueError("Invalid native rank scores during baseline replay")
    top2 = rank_rows.topk(2, dim=-1).values
    # A single finite option has +inf margin. -inf on both sides is a matched mask.
    reference = recorded[:, None]
    compared = rank_rows[:, 1:]
    finite_pair = torch.isfinite(reference) & torch.isfinite(compared)
    differences = torch.where(finite_pair, (reference - compared).abs(), 0.)
    delta = poses - archive
    yaw = delta[..., 2]
    xy_error = torch.linalg.vector_norm(delta[..., :2], dim=-1)
    yaw_error = torch.atan2(yaw.sin(), yaw.cos()).abs()
    original_xy_outside = delta[..., :2].abs() > .005 + 2e-4 * archive[..., :2].abs()
    data = dict(replay_rank_e2e=end_to_end, replay_rank_archived=on_archived_poses,
                replay_selected_e2e=end_to_end.argmax(1), replay_selected_archived=on_archived_poses.argmax(1),
                replay_top2_margin=top2[..., 0] - top2[..., 1],
                replay_max_abs_finite_score_error=differences.amax(-1),
                replay_inf_mismatch_count=(torch.isneginf(reference) != torch.isneginf(compared)).sum(-1),
                replay_max_xy_error_m=xy_error.amax((1, 2)),
                replay_max_raw_yaw_error_rad=yaw.abs().amax((1, 2)),
                replay_max_circular_yaw_error_rad=yaw_error.amax((1, 2)),
                replay_raw_yaw_wrap_count=(yaw.abs() > torch.pi).sum((1, 2)),
                replay_xy_over_5mm_candidates=(xy_error > .005).any(-1).sum(-1),
                replay_xy_over_original_tolerance_candidates=original_xy_outside.any(-1).any(-1).sum(-1),
                replay_yaw_over_007rad_candidates=(yaw_error > .007).any(-1).sum(-1))
    return {key:value.cpu().numpy() for key, value in data.items()}


def audit_goals(actual, archived, tokens):
    if actual.shape != archived.shape or not torch.isfinite(actual).all() or not torch.isfinite(archived).all():
        raise ValueError(f"Invalid fixed physical goal bank for {tokens}")
    error = (actual.float() - archived).abs()
    xy = error[..., :2].norm(dim=-1)
    yaw = torch.atan2(actual[..., 3], actual[..., 2]) - torch.atan2(archived[..., 3], archived[..., 2])
    yaw = torch.rad2deg(torch.atan2(yaw.sin(), yaw.cos()).abs())
    # The actual sampler always receives the identified archive, never this diagnostic re-prediction.
    # Detect gross permutations or a wrong scene without making millimetre replay variation fatal.
    gross = ((xy > .25) | (yaw > 15)).sum(dim=-1)
    for i in torch.where(gross >= K // 2)[0].tolist():
        raise ValueError(f"Gross frozen goal bank disagreement for {tokens[i]}: {int(gross[i])}/64 slots")
    return dict(goal_replay_max_xy_m=xy.amax(-1).cpu().numpy(), goal_replay_max_heading_deg=yaw.amax(-1).cpu().numpy(),
                goal_replay_over_old_tolerance=(error > .005 + 2e-4*archived.abs()).any(-1).sum(-1).cpu().numpy())


def assigned_batches(loc, tokens, rank, world, batch_size):
    # Capture rank 0..3 stays on that evaluation rank for a four-GPU run. Preserve rows even on
    # a partial restart, so neighbors and the tail microbatch have exactly the same inference shape.
    by_path = {}
    for token, (path, row) in loc.items():
        by_path.setdefault(path, []).append((row, token))
    desired = set(tokens)
    paths = sorted(by_path, key=lambda p:(int(p.stem.split("_")[-1]), int(p.parent.name.split("_")[-1])))
    batches = []
    for path in paths[rank::world]:
        rows = sorted(by_path[path])
        if [i for i, _ in rows] != list(range(len(rows))):
            raise ValueError(f"Missing official batch rows in {path}")
        for start in range(0, len(rows), batch_size):
            batch = [t for _, t in rows[start:start+batch_size]]
            if desired.intersection(batch):
                batches.append(batch)
    return batches


@torch.inference_mode()
def evaluate_batch(agent, scorer, cache, index, loc, tokens, save_tokens, args, device, output, identity, sha):
    model, gen = agent._drivor_model, agent._drivor_model.fm_generator
    arrs = []
    for token in tokens:
        path, row = loc[token]
        batch = capture_arrays(path)
        if batch["tokens"][row] != token:
            raise ValueError(f"Capture token order mismatch: {token}")
        arrs.append({k:batch[k][row] for k in ("goals", "noise", "proposals", "rank_scores")})
    def captured(key):
        return torch.from_numpy(np.stack([a[key] for a in arrs])).to(device)
    scene, history = cache.batch(tokens, loc, device)
    if not torch.isfinite(scene).all() or not torch.isfinite(history).all():
        raise ValueError(f"Nonfinite official frozen scene or ego features: {tokens}")
    status = history[:, -1]
    ego_token = model.encode_ego(history)
    expert = expert_poses_batch(index, tokens).to(device)
    goals = captured("goals")
    native_goals = get_native_goals(gen, scene, status)
    goal_audit = audit_goals(native_goals, goals, tokens)
    winner, _ = gen._select_winner_and_goal_loss(goals, gen.initial_state(status), expert[:, -1])
    seeds = np.full((len(tokens), DRAWS), -1, dtype=np.int64)
    noise_ids, plans, ranks = [], [], []
    replay = {}
    for rep in range(DRAWS):
        if rep == 0:
            noise = np.stack([a["noise"] for a in arrs])
        else:
            generated = [seeded_noise(t, rep, args.noise_stream) for t in tokens]
            seeds[:, rep] = [seed for seed, _ in generated]
            noise = torch.stack([n for _, n in generated]).numpy()
        noise_ids.append([hashlib.sha256(np.ascontiguousarray(n).tobytes()).hexdigest() for n in noise])
        _, poses = sample_fixed_goals(gen, scene, status, goals, torch.from_numpy(noise).to(device))
        scores = model.score_proposals(poses, ego_token, scene)["pdm_score"]
        if rep == 0 and args.round == 0:
            # Replay and historical inference use different batch shapes. The learned scorer
            # consumes raw poses so small generator errors can alter its logits. Rescore
            # the identical archived poses to isolate this effect. Keep deployment's
            # observed trajectories/ranks together, and independently verify their PDM below.
            official = captured("proposals")
            recorded = captured("rank_scores")
            on_official = model.score_proposals(official, ego_token, scene)["pdm_score"]
            replay = replay_diagnostics(poses, official, scores, on_official, recorded)
            poses, scores = official, recorded
        if not torch.isfinite(poses).all() or torch.isnan(scores).any() or torch.isposinf(scores).any():
            raise ValueError("Invalid rollout or scorer values")
        plans.append(poses.cpu().numpy())
        ranks.append(scores.cpu().numpy())
    plans = np.stack(plans, axis=1)
    ranks = np.stack(ranks, axis=1)
    goals, expert = goals.cpu().numpy(), expert.cpu().numpy()
    checks = scorer.screen(tokens, goals, status[:, -4:].cpu().numpy())
    slots = np.tile(np.arange(K), DRAWS)
    labels = scorer.score(tokens, plans.reshape((-1, DRAWS*K, 8, 3)), goals, [slots] * len(tokens))
    for i, (token, fields, check) in enumerate(zip(tokens, labels, checks, strict=True)):
        if token not in save_tokens:
            continue
        vals = {k:fields[k].reshape(DRAWS, K) for k in FIELDS}
        if args.round == 0:
            with np.load(args.verified.parent/"scene_scores"/f"{token}.npz", allow_pickle=False) as official:
                for k in ("nc", "dac", "ttc", "ep", "pdm", "comfort"):
                    np.testing.assert_allclose(vals[k][0], official[k], atol=2e-6, rtol=0,
                                               err_msg=f"{token} official K=1 {k}")
        vals.update(goals=goals[i], expert=expert[i], plans=plans[i], rank_scores=ranks[i],
                    eligible=check["eligible"], winner=int(winner[i]), token=token, round=args.round,
                    log_name=index[token].log_path.stem, checkpoint_sha256=sha, identity=identity,
                    noise_seeds=seeds[i], noise_sha256=np.asarray(noise_ids)[:, i],
                    ade_expert_m=np.linalg.norm(plans[i,...,:2]-expert[i,:,:2], axis=-1).mean(axis=-1))
        capture_path, capture_row = loc[token]
        vals.update(feature_identity=cache.identity, capture_rank=int(capture_path.parent.name.split("_")[-1]),
                    capture_batch=int(capture_path.stem.split("_")[-1]), capture_row=capture_row)
        vals.update({key:value[i] for key, value in (goal_audit | replay).items()})
        atomic(output/f"{token}.npz", lambda f:np.savez_compressed(f, **vals))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--round", type=int, choices=(0,25,50,100), required=True)
    p.add_argument("--checkpoint", type=Path, help="Required for NFT rounds; defaults to the verified base at round 0")
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--feature-cache", type=Path, required=True, help="Frozen features computed at official capture batch shape")
    p.add_argument("--config", type=Path, default=RUN/"code/hydra/config.yaml")
    p.add_argument("--verified", type=Path, default=RUN/"goal_navtest_workflow/baseline_verified.json")
    p.add_argument("--data-root", type=Path, default=DATA)
    p.add_argument("--metric-cache", type=Path, default=DATA/"metric_cache/metric_cache_navtest")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--noise-stream", default="main")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--limit", type=int, help="Ordered subset for isolated smoke-test output roots")
    p.add_argument("--tokens-file", type=Path, help="Explicit ordered navtest subset for replay diagnosis")
    args = p.parse_args()
    rank, world = int(os.environ.get("RANK","0")), int(os.environ.get("WORLD_SIZE","1"))
    if (not 0 <= rank < world or args.batch_size < 1 or args.workers < 0
            or args.round and not args.checkpoint or args.limit is not None and args.limit < 1):
        p.error("Invalid rank, batch, worker count, checkpoint, or limit")
    cv2.setNumThreads(0)
    torch.set_num_threads(1)
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0"))) if args.device == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    verified = json.loads(args.verified.read_text())
    if not verified.get("verified") or verified["duplicate_rows"] != 0:
        raise ValueError("Expected previously verified, duplicate-free NAVSIM v1 capture")
    path, sha = validate_checkpoint(args, verified)
    loc = capture_index(verified)
    official_filter = Path(__file__).resolve().parent/"config/common/train_test_split/scene_filter/navtest.yaml"
    import yaml
    split = yaml.safe_load(official_filter.read_text())
    if set(split["tokens"]) != loc.keys():
        raise ValueError("Official navtest scene-filter and verified capture token sets differ")
    index = index_metric_scenes(args.data_root, args.metric_cache, "test", set(split["log_names"]),
                                set(loc), split["num_history_frames"])
    if index.keys() != loc.keys():
        raise ValueError("Missing navtest raw or metric data")
    tokens = sorted(loc)
    if args.tokens_file:
        tokens = args.tokens_file.read_text().split()
        if not tokens or len(tokens) != len(set(tokens)) or not set(tokens) <= loc.keys():
            raise ValueError("Diagnostic subset contains duplicate or unknown navtest tokens")
    tokens = tokens[:args.limit]
    from navsim.planning.script.cache_goal_nft_navtest_features import OfficialFeatureCache
    cache = OfficialFeatureCache(args.feature_cache, verified, args.config, args.data_root,
                                 allow_partial=args.tokens_file is not None)
    output = args.output_root/f"round_{args.round:03d}"/"scenes"
    output.mkdir(parents=True, exist_ok=True)
    meta = dict(schema="paired-goal-nft-navtest-v3", round=args.round, split="navtest", checkpoint_sha256=sha,
                feature_identity=cache.identity, feature_layout="official capture shard and row order",
                base_sha256=verified["checkpoint"]["sha256"], config_sha256=digest(args.config),
                baseline_verification_sha256=digest(args.verified), official_navtest_sha256=digest(official_filter),
                tokens_sha256=hashlib.sha256("\n".join(tokens).encode()).hexdigest(), n_scenes=len(tokens),
                metric_cache=str(args.metric_cache.resolve()), data_root=str(args.data_root.resolve()),
                source_sha256=digest(__file__), scorer_sha256=digest(inspect.getfile(scoring)),
                noise_stream=args.noise_stream, noise="Official captured first draw; three token-keyed CPU draws",
                device_type=device.type, batch_size=args.batch_size)
    identity = run_manifest(output.parent/"manifest.json", meta)
    batches = assigned_batches(loc, tokens, rank, world, args.batch_size)
    desired = set(tokens)
    owned = [t for batch in batches for t in batch if t in desired]
    pending = {t for t in owned if not check_resume(output/f"{t}.npz", t, identity)}
    if not pending:
        print(f"rank={rank} verified complete shard of {len(owned)} scenes", flush=True)
        return
    agent = load_agent(args.config, path, device)
    learned_weights = [agent._drivor_model._config[k] for k in ("noc","dac","ddc","ttc","ep","comfort")]
    if learned_weights != [1,1,0,5,5,2]:
        raise ValueError(f"Learned scorer differs from official evaluation: {learned_weights}")
    scorer = scoring.FMGoalNFTScorer(args.metric_cache, args.workers)
    start = time.monotonic()
    try:
        complete = 0
        for batch in batches:
            save_tokens = pending.intersection(batch)
            if not save_tokens:
                continue
            evaluate_batch(agent, scorer, cache, index, loc, batch, save_tokens, args, device, output, identity, sha)
            previous = complete
            complete += len(save_tokens)
            if not previous or previous//100 != complete//100 or complete == len(pending):
                print(f"round={args.round} rank={rank} complete={complete}/{len(pending)} "
                      f"resumed={len(owned)-len(pending)} elapsed_s={time.monotonic()-start:.1f}", flush=True)
    finally:
        scorer.close()


if __name__ == "__main__":
    main()
