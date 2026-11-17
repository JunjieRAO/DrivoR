"""Paired native FM1 K=64 navtest evaluation of several generator checkpoints."""
import argparse
import csv
from datetime import timedelta
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from navsim.agents.drivoR.fm_nft_eval_metrics import scene_metrics, summarize_policies
from navsim.agents.drivoR.fm_nft_eval_runtime import (
    load_policies, load_test_index, predict_batch, select_test_tokens,
)
from navsim.agents.drivoR.fm_eval_pdm_workers import EvaluationRewardPool


K = 64
STEPS = 8
CHUNK_SCENES = 64
SCORE_KEYS = ("score", "nc", "dac", "ep", "ttc", "comfort")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base-checkpoint", "agent-config", "data-root", "metric-cache", "output-dir"):
        p.add_argument("--" + name, required=True, type=Path)
    policies = p.add_mutually_exclusive_group(required=True)
    policies.add_argument("--nft-checkpoints", nargs="+", type=Path, default=[])
    policies.add_argument("--baseline-only", action="store_true",
                          help="Evaluate only the frozen FM1 baseline, e.g. to define independent safety strata")
    p.add_argument("--batch-size", type=int, default=2, help="Scenes per device per batch")
    p.add_argument("--reward-workers", type=int, default=2, help="Independent PDM scene workers per process")
    p.add_argument("--max-scenes", type=int, default=0, help="Stable seed-defined subset; 0 evaluates all navtest")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="Continue a matching incomplete output directory")
    args = p.parse_args()
    if args.max_scenes < 0 or args.batch_size < 1 or args.reward_workers < 0:
        p.error("Expected nonnegative limits and a positive batch size")
    labels = [p.stem for p in args.nft_checkpoints]
    if "baseline" in labels or len(set(labels)) != len(labels):
        p.error("Checkpoints must have unique filenames distinct from baseline")
    return args


def checkpoint_info(path):
    info = path.stat()
    return {"path": str(path.resolve()), "bytes": info.st_size, "mtime_ns": info.st_mtime_ns}


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def prepare_directory(output, config, resume):
    output.mkdir(parents=True, exist_ok=resume)
    lock = (output / ".eval.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = output / "config.json"
        if resume:
            if (output / "summary.json").exists():
                raise ValueError(f"Evaluation already complete in {output}")
            if not path.is_file() or json.loads(path.read_text()) != config:
                raise ValueError("Cannot resume with a different configuration, checkpoint, scene set or world size")
        else:
            save_json(path, config)
    except BaseException:
        lock.close()
        raise
    return lock


def policy_shards(tokens, index, workers, batch_size):
    # Scene selection and noise are per token. Group nearby reads to reuse raw log pickles.
    order = sorted(tokens, key=lambda t: (index[t].log_path.name, t))
    batches = (len(order) + batch_size - 1) // batch_size
    return [order[(rank*batches//workers)*batch_size:((rank+1)*batches//workers)*batch_size]
            for rank in range(workers)]


def paths_for_chunk(output, rank, chunk):
    folder = output / f"rank-{rank:02d}"
    return folder / f"scenes-{chunk:04d}.csv.gz", folder / f"candidates-{chunk:04d}.npz"


@torch.inference_mode()
def evaluate_chunk(agent, generators, reward, index, tokens, device, args, scene_path, candidate_path):
    rows = []
    tracks = []
    indices = []
    pending = []
    labels = tuple(generators)
    for start in range(0, len(tokens), args.batch_size):
        batch = tokens[start:start + args.batch_size]
        predictions = predict_batch(agent, generators, index, batch, device, args.seed)
        poses = torch.stack([predictions[name][0] for name in labels], dim=1)
        picks = torch.stack([predictions[name][1] for name in labels], dim=1)
        if poses.shape != (len(batch), len(labels), K, 8, 3) or not poses.isfinite().all():
            raise ValueError(f"Invalid candidate trajectories for batch {batch}")
        if picks.shape != (len(batch), len(labels)) or (picks < 0).any() or (picks >= K).any():
            raise ValueError(f"Invalid scorer-selected candidate indices for batch {batch}")
        # Reference-paired scoring has an independent progress denominator per proposal.
        # Sharing one simulator run among variants does not change the individual scores.
        poses, picks = poses.numpy(), picks.numpy()
        for i, token in enumerate(batch):
            pending.append(reward.submit(token, poses[i].reshape(-1, 8, 3)))
        tracks.append(poses)
        indices.append(picks)

    # GPU forward and CPU simulation overlap. At most CHUNK_SCENES scene results
    # are outstanding and each row is written in the deterministic input order.
    poses = np.concatenate(tracks)
    picks = np.concatenate(indices)
    raw_metrics = np.empty((len(tokens), len(labels), K, len(SCORE_KEYS)), dtype=np.float32)
    for i, (token, future) in enumerate(zip(tokens, pending, strict=True)):
        result = np.asarray(future.result(), dtype=np.float32)
        if (result.shape != (len(SCORE_KEYS), len(labels)*K) or not np.isfinite(result).all()
                or (result < 0).any() or (result > 1).any()):
            raise ValueError(f"Invalid native PDM components for scene {token}")
        raw_metrics[i] = result.T.reshape(len(labels), K, len(SCORE_KEYS))
        for j, name in enumerate(labels):
            candidate_scores = {key: raw_metrics[i, j, :, m] for m, key in enumerate(SCORE_KEYS)}
            metrics = scene_metrics(candidate_scores, poses[i, j], int(picks[i, j]))
            rows.append({"token": token, "log": index[token].log_path.stem, "policy": name, **metrics})

    candidate_tmp = candidate_path.with_suffix(".npz.tmp")
    with candidate_tmp.open("wb") as out:
        np.savez_compressed(out, tokens=tokens, policies=labels, score_keys=SCORE_KEYS,
                            poses=poses, selected_indices=picks, scores=raw_metrics)
    scene_tmp = scene_path.with_suffix(".gz.tmp")
    with gzip.open(scene_tmp, "wt", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    candidate_tmp.replace(candidate_path)
    # The per-chunk CSV is the commit marker; incomplete chunks are safe to repeat.
    scene_tmp.replace(scene_path)


def merge_results(output, config, canonical, shards, labels):
    rows = {name: {} for name in labels}
    fields = None
    for rank, group in enumerate(shards):
        for chunk, start in enumerate(range(0, len(group), CHUNK_SCENES)):
            part, raw = paths_for_chunk(output, rank, chunk)
            if not raw.is_file():
                raise ValueError(f"Missing candidate archive {raw}")
            with gzip.open(part, "rt", newline="", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                if fields is None:
                    fields = reader.fieldnames
                if fields != reader.fieldnames:
                    raise ValueError(f"Inconsistent metric columns in {part}")
                expected = [(tok, label) for tok in group[start:start+CHUNK_SCENES] for label in labels]
                for (token, label), row in zip(expected, reader, strict=True):
                    if (row["token"], row["policy"]) != (token, label) or token in rows[label]:
                        raise ValueError(f"Unexpected scene/policy in {part}: {token}, {label}")
                    rows[label][token] = row

    by_policy = {name: [mapping[t] for t in canonical] for name, mapping in rows.items()}
    if any(len(mapping) != len(canonical) for mapping in rows.values()):
        raise ValueError("Merged ROI does not match the selected scene set")
    aggregate = summarize_policies(by_policy)
    target = output / "scenes.csv.gz"
    temporary = target.with_suffix(".gz.tmp")
    with gzip.open(temporary, "wt", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for token in canonical:
            for label in labels:
                writer.writerow(rows[label][token])
    temporary.replace(target)
    summary = {"configuration": config, "scene_count": len(canonical),
               "driving_log_count": len({r["log"] for r in by_policy["baseline"]}),
               "definitions": {"pdm": "True NAVSIM v1, native units 0..1.",
                               "good": "PDM >= .90 with NC == DAC == 1.",
                               "selected": "Native frozen DrivoR learned scorer argmax on that model's own 64 candidates.",
                               "oracle": "Highest true PDM within the candidate prefix.",
                               "diversity": "Within-scene pairwise XY distance in metres."},
               **aggregate}
    save_json(output / "summary.json", summary)
    print(f"Saved {len(canonical)} paired scenes to {output / 'summary.json'}", flush=True)


def run(args):
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))) if args.device == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("gloo", timeout=timedelta(hours=3))
    index = load_test_index(args.data_root, args.metric_cache)
    tokens = select_test_tokens(index, args.seed, args.max_scenes)
    if not tokens or len(set(tokens)) != len(tokens):
        raise ValueError("Expected unique, nonempty navtest tokens")
    checkpoints = {path.stem: path for path in args.nft_checkpoints}
    config = {"version": 1, "split": "navtest", "eligible_scenes": len(index), "max_scenes": args.max_scenes,
              "scene_set_sha256": hashlib.sha256("\n".join(tokens).encode()).hexdigest(), "seed": args.seed,
              "data_root": str(args.data_root.resolve()), "metric_cache": str(args.metric_cache.resolve()),
              "base_checkpoint": checkpoint_info(args.base_checkpoint), "agent_config": checkpoint_info(args.agent_config),
              "policies": ["baseline", *checkpoints],
              "nft_checkpoints": {label: checkpoint_info(p) for label, p in checkpoints.items()},
              "num_candidates": K, "inference_steps": STEPS, "noise_std": 1.0, "batch_size": args.batch_size,
              "world_size": world, "device_type": device.type, "chunk_scenes": CHUNK_SCENES}
    shards = policy_shards(tokens, index, world, args.batch_size)
    lock = prepare_directory(args.output_dir, config, args.resume) if rank == 0 else None
    try:
        if world > 1:
            digests = [None] * world
            dist.all_gather_object(digests, config["scene_set_sha256"])
            if len(set(digests)) != 1:
                raise ValueError("Inconsistent scene selection on evaluation workers")
        part_tokens = shards[rank]
        (args.output_dir / f"rank-{rank:02d}").mkdir(exist_ok=True)
        print(f"Rank {rank}: {len(part_tokens)} of {len(tokens)} scenes, policies {config['policies']}", flush=True)
        agent, generators = load_policies(args.agent_config, args.base_checkpoint, checkpoints, device)
        if list(generators) != config["policies"]:
            raise ValueError(f"Unexpected policy order: {list(generators)}")
        with EvaluationRewardPool(args.metric_cache, args.reward_workers) as reward:
            for chunk, start in enumerate(range(0, len(part_tokens), CHUNK_SCENES)):
                part = part_tokens[start:start+CHUNK_SCENES]
                scene_file, candidate_file = paths_for_chunk(args.output_dir, rank, chunk)
                if not (args.resume and scene_file.is_file() and candidate_file.is_file()):
                    evaluate_chunk(agent, generators, reward, index, part, device, args, scene_file, candidate_file)
                print(f"Rank {rank}: {start+len(part)}/{len(part_tokens)} scenes ready", flush=True)
        if world > 1:
            dist.barrier()
        if rank == 0:
            merge_results(args.output_dir, config, tokens, shards, config["policies"])
    finally:
        if lock is not None:
            lock.close()


def main():
    try:
        run(parse_args())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
