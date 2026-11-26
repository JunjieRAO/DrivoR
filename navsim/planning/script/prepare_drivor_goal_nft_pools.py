"""Screen the frozen native 64-goal bank once on the original training split."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import resource
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import yaml

from navsim.agents.drivoR import fm_generator, fm_goal_nft_scoring
from navsim.agents.drivoR.fm_goal_nft_scoring import FMGoalNFTScorer
from navsim.agents.drivoR.fm_nft_runtime import load_agent, load_train_index, scene_inputs


FIELDS = ("token", "group", "baseline_safe", "passing_goals", "eligible_goals")
PART_SIZE = 64
# E7/E8 only added optional per-scene training diagnostics to compute_losses.
# These exact revisions have identical inference code, which produced the pool.
E5_GENERATOR_SHA256 = "7c52cd08c90502f3e4010b846866aa75e72a43be487b7b7e1af9b296d27d7c88"
ENDPOINT_REPLAY_GENERATOR_SHA256 = "28b8704d8dca1c7b1ce0c9324173895a81a75757ccd67918766b6f032d901147"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_text(path, value):
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        f.write(value)
    os.replace(f.name, path)


def atomic_csv(path, rows):
    with NamedTemporaryFile("w", dir=path.parent, delete=False, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(f.name, path)


def matches_saved_manifest(saved, identity, tokens):
    previous = saved["identity"]
    if (previous.get("generator_sha256") == E5_GENERATOR_SHA256
            and identity.get("generator_sha256") == ENDPOINT_REPLAY_GENERATOR_SHA256):
        previous = {**previous, "generator_sha256": ENDPOINT_REPLAY_GENERATOR_SHA256}
    return previous == identity and saved["tokens"] == tokens


def make_manifest(args):
    file_limit, _ = resource.getrlimit(resource.RLIMIT_FSIZE)
    if not args.limit and file_limit != resource.RLIM_INFINITY:
        ckpt = torch.load(args.base_checkpoint, map_location="cpu", weights_only=False, mmap=True)
        storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                    for t in ckpt["state_dict"].values() if torch.is_tensor(t)}
        if sum(storages.values()) > file_limit:
            raise OSError(f"The shell file-size limit ({file_limit} bytes) cannot hold an NFT checkpoint. "
                          "Launch from a server shell with an adequate file-size limit.")
        del ckpt
    index = load_train_index(args.data_root, args.metric_cache)
    with args.agent_config.open() as f:
        cfg = yaml.load(f, Loader=yaml.CSafeLoader)
    logs = set(cfg["train_logs"]) & set(cfg["train_test_split"]["scene_filter"]["log_names"])
    held_out = set(cfg["val_logs"]) | set(cfg.get("test_logs", []))
    if logs & held_out or any(loc.log_path.stem not in logs for loc in index.values()):
        raise ValueError("Metric cache training index disagrees with the checkpoint training logs")
    declared = set(cfg["train_test_split"]["scene_filter"]["tokens"])
    if not set(index) <= declared:
        raise ValueError("Unexpected scene outside the checkpoint training split")
    log = args.agent_config.resolve().parent.parent.parent / "run_training.log"
    if log.is_file():
        match = re.search(r"Num training samples:\s*(\d+)", log.read_text())
        if match and len(index) != int(match.group(1)):
            raise ValueError(f"Expected {match.group(1)} training scenes from {log}, found {len(index)}")
    if args.limit:
        # For integration tests only. A different identity prevents reuse for full training.
        keys = sorted(index, key=lambda t: hashlib.sha256(t.encode()).digest())[:args.limit]
    else:
        keys = index
    tokens = sorted(keys, key=lambda t: (index[t].log_path.name, t))
    identity = {
        "version": 1, "seed": args.seed, "split": "navtrain/train_logs", "limit": args.limit,
        "data_root": str(args.data_root.resolve()), "metric_cache": str(args.metric_cache.resolve()),
        "checkpoint_sha256": digest(args.base_checkpoint), "agent_config_sha256": digest(args.agent_config),
        "generator_sha256": digest(fm_generator.__file__), "scoring_sha256": digest(fm_goal_nft_scoring.__file__),
        "token_sha256": hashlib.sha256("\n".join(tokens).encode()).hexdigest(), "scene_count": len(tokens),
        "part_size": PART_SIZE,
    }
    path = args.output / "manifest.json"
    if path.exists():
        old = json.loads(path.read_text())
        if not matches_saved_manifest(old, identity, tokens):
            raise ValueError(f"Incompatible saved pools at {args.output}. Select a different GOAL_POOL_DIR.")
        if (args.output / "pools.csv").exists():
            read_rows(args.output / "pools.csv", tokens)
    else:
        if (args.output / "pools.csv").exists() or any(args.output.glob("part_*.csv")):
            raise ValueError(f"Pool files without an identity manifest at {args.output}")
        atomic_text(path, json.dumps(dict(identity=identity, tokens=tokens)))
    print(f"Frozen training split: {len(tokens)} scenes, checkpoint {identity['checkpoint_sha256']}", flush=True)


def difficulty(safe):
    if safe == 0:
        return "0"
    if safe <= 4:
        return "1-4"
    if safe <= 16:
        return "5-16"
    return "17-64"


def read_rows(path, expected):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if [r["token"] for r in rows] != expected:
        raise ValueError(f"Wrong or incomplete token set in {path}")
    for r in rows:
        n, q, eligible = (int(r[k]) for k in FIELDS[2:])
        if not 0 <= n <= 64 or not 0 <= eligible <= q <= 64 or r["group"] != difficulty(n):
            raise ValueError(f"Invalid baseline screening result for {r['token']} in {path}")
    return rows


def noise_bank(tokens, seed):
    noise = []
    for token in tokens:
        key = hashlib.blake2b(f"goal-nft-A/screen/{seed}/{token}".encode(), digest_size=8).digest()
        rng = torch.Generator().manual_seed(int.from_bytes(key, "little") % (2**63 - 1))
        noise.append(torch.randn(64, 8, 4, generator=rng))
    return torch.stack(noise)


@torch.inference_mode()
def screen(args, tokens):
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    pieces = range(0, len(tokens), PART_SIZE)
    pending = []
    for i, start in enumerate(pieces):
        if i % world != rank:
            continue
        path = args.output / f"part_{i:05d}.csv"
        part = tokens[start:start + PART_SIZE]
        if path.exists():
            read_rows(path, part)
        else:
            pending.append((path, part))
    if not pending:
        return

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    index = load_train_index(args.data_root, args.metric_cache)
    agent = load_agent(args.agent_config, args.base_checkpoint, device)
    generator = agent._drivor_model.fm_generator
    scorer = FMGoalNFTScorer(args.metric_cache, num_workers=args.reward_workers)
    captured = []
    handle = generator.goal_head.register_forward_hook(lambda module, inputs, output: captured.append(output))
    try:
        for part_index, (path, part) in enumerate(pending, 1):
            rows = []
            for start in range(0, len(part), args.batch_size):
                batch = part[start:start + args.batch_size]
                scene, status = scene_inputs(agent, index, batch, device)
                captured.clear()
                plans = generator.sample(scene, status, noise=noise_bank(batch, args.seed).to(device))
                if len(captured) != 1 or captured[0].shape[1:] != (64, 4):
                    raise RuntimeError("Expected one native 64-slot source goal bank")
                labels = scorer.baseline(batch, plans.cpu().numpy(), captured[0].float().cpu().numpy(),
                                         status[:, -4:].cpu().numpy())
                for token, result in zip(batch, labels, strict=True):
                    n = int(np.asarray(result["safe"]).sum())
                    rows.append(dict(token=token, group=difficulty(n), baseline_safe=n,
                                     passing_goals=int(result["goal_pass"].sum()),
                                     eligible_goals=int(result["eligible"].sum())))
            atomic_csv(path, rows)
            if part_index == 1 or part_index % 10 == 0 or part_index == len(pending):
                print(f"Pool rank {rank}: {part_index}/{len(pending)} remaining parts screened", flush=True)
    finally:
        handle.remove()
        scorer.close()


def merge(args, tokens):
    rows = []
    for start in range(0, len(tokens), PART_SIZE):
        rows.extend(read_rows(args.output / f"part_{start // PART_SIZE:05d}.csv", tokens[start:start + PART_SIZE]))
    atomic_csv(args.output / "pools.csv", rows)
    sizes = {key: sum(r["group"] == key and int(r["eligible_goals"]) > 0 for r in rows)
             for key in ("0", "1-4", "5-16", "17-64")}
    print(f"Screened {len(rows)} scenes; trainable scene pool sizes: {sizes}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("index", "screen", "merge"))
    for arg in ("agent-config", "base-checkpoint", "data-root", "metric-cache", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--reward-workers", type=int, default=2)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.limit < 0 or args.reward_workers < 0:
        parser.error("batch size must be positive and limits nonnegative")
    if args.phase == "index":
        args.output.mkdir(parents=True, exist_ok=True)
        make_manifest(args)
        return
    manifest = json.loads((args.output / "manifest.json").read_text())
    if args.phase == "merge":
        merge(args, manifest["tokens"])
    else:
        screen(args, manifest["tokens"])


if __name__ == "__main__":
    main()
