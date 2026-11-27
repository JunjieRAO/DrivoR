"""Paired four-step FM/scorer evaluation against the archived E10 eight-step deployment."""
import argparse
import copy
import csv
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from evaluate_online_ema import E5_SHA, E5_TRAIN, e5_bank
from evaluate_scorer import DATA_ROOT, OFFICIAL_SIZE, array_digest, digest, read, select
from navsim.agents.drivoR.fm_goal_online_scorer import scorer_parameters
from navsim.planning.script import evaluate_drivor_goal_nft_fixed as native
from navsim.planning.script.cache_goal_nft_navtest_features import OfficialFeatureCache


E10 = DATA_ROOT / "fm_goal_nft_e5_online_scorer_ema095_round100_20261126_164637"
E10_EVAL = E10 / "navtest_v1_online_ema"
E10_SCORER_SHA = "d7b92aa442cb2d7ebba1bd1c2ba1bf028ccbb264d434a7f69bfeb95491fa7668"
PREFIX = "agent._drivor_model."
FIELDS = ("nc", "dac", "ttc", "ep", "pdm", "comfort")
VARIANTS = ("e10_scorer_4step", "full_scorer_4step")


def variants(model, side_path, round_id):
    new = torch.load(side_path, weights_only=False, map_location="cpu")
    if new.get("version") != 2 or new.get("round") != round_id or new.get("pair_weight") != 0.:
        raise ValueError("Expected the current round's full online scorer and zero total-score rank loss")
    trainable = scorer_parameters(model, full=True)
    if set(trainable) != set(new["online"]):
        raise ValueError("Incomplete full online scorer state")
    with torch.no_grad():
        for key, p in trainable.items():
            value = new["online"][key]
            if p.shape != value.shape or p.dtype != value.dtype or not value.isfinite().all():
                raise ValueError(f"Invalid full scorer tensor {key}")
            p.copy_(value)
    trained = model.pos_embed, model.scorer_attention, model.scorer.pred_score
    old = tuple(copy.deepcopy(m) for m in trained)
    base = torch.load(E5_TRAIN/"round_100.ckpt", map_location="cpu", mmap=True, weights_only=False)["state_dict"]
    old_heads = torch.load(E10/"scorer_round_100.pt", map_location="cpu", weights_only=False)["online"]
    for name, module in zip(("pos_embed", "scorer_attention", "scorer.pred_score"), old, strict=True):
        start = PREFIX + name + "."
        state = {k.removeprefix(start): v for k, v in base.items() if k.startswith(start)}
        state.update({k.removeprefix(start): v for k, v in old_heads.items() if k.startswith(start)})
        module.load_state_dict(state, strict=True)
    return old, trained


def use_scorer(model, modules):
    model.pos_embed, model.scorer_attention, model.scorer.pred_score = modules


@torch.inference_mode()
def evaluate(args):
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    bank, manifest, _ = e5_bank()
    cfg = native.RUN/"code/hydra/config.yaml"
    cert = native.RUN/"goal_navtest_workflow/baseline_verified.json"
    train_cfg = read(args.train/"config.json")
    if train_cfg.get("sampling_steps") != 4 or digest(cert) != manifest["baseline_verification_sha256"] or digest(cfg) != manifest["config_sha256"]:
        raise ValueError("Unexpected training sampler or navtest reference")
    side = args.train/f"scorer_round_{args.round:03d}.pt"
    ckpt = args.train/f"round_{args.round:03d}.ckpt"
    if digest(E10/"scorer_round_100.pt") != E10_SCORER_SHA or digest(E5_TRAIN/"round_100.ckpt") != E5_SHA:
        raise ValueError("Historical E10 inputs changed")
    with (E10_EVAL/"per_scene.csv").open() as stream:
        refs = {r["token"]: r for r in csv.DictReader(stream)}
    verified = read(cert)
    loc = native.capture_index(verified)
    if len(refs) != OFFICIAL_SIZE or set(refs) != set(loc):
        raise ValueError("E10 and official scene lists differ")
    tokens = sorted(refs)
    if args.diagnostic_scenes:
        if not 1 <= args.diagnostic_scenes < OFFICIAL_SIZE:
            raise ValueError("Invalid diagnostic subset size")
        tokens = tokens[:args.diagnostic_scenes]
    elif world != 4 or args.round != 100:
        raise ValueError("The full comparison requires four GPUs and round 100")
    cache = OfficialFeatureCache(Path(manifest["a_reference_path"])/"official_features", verified, cfg, Path(manifest["data_root"]))
    if cache.identity != manifest["feature_identity"]:
        raise ValueError("Wrong visual feature cache")
    scene_dir = args.output/"scenes"
    scene_dir.mkdir(parents=True, exist_ok=True)
    identity = native.run_manifest(args.output/"manifest.json", dict(
        schema="four-step-full-scorer-vs-e10-v1", diagnostic=bool(args.diagnostic_scenes), round=args.round,
        sampling_steps=4, baseline_steps=8, draw=0, candidates=64, n_scenes=len(tokens), variants=VARIANTS,
        metric_cache=manifest["metric_cache"], feature_identity=cache.identity, config_sha256=digest(cfg),
        generator_sha256=digest(ckpt), scorer_sha256=digest(side), e10_reference_sha256=digest(E10_EVAL/"per_scene.csv"),
        e10_scorer_sha256=E10_SCORER_SHA, e10_generator_sha256=E5_SHA, evaluator_sha256=digest(__file__),
        tokens_sha256=hashlib.sha256("\n".join(tokens).encode()).hexdigest()))
    model = native.load_agent(cfg, ckpt, device)._drivor_model.eval()
    model.fm_generator.inference_steps = 4
    both = variants(model, side, args.round)
    batches = native.assigned_batches(loc, tokens, rank, world, manifest["batch_size"])
    desired = set(tokens)
    sim = native.scoring.FMGoalNFTScorer(Path(manifest["metric_cache"]), args.reward_workers)
    audited = False
    try:
        for batch_idx, batch in enumerate(batches):
            pending = [t for t in batch if t in desired and not (scene_dir/(t+".npz")).exists()]
            if not pending:
                continue
            arrs = []
            for t in batch:
                path, row = loc[t]
                cap = native.capture_arrays(path)
                if cap["tokens"][row] != t or array_digest(cap["noise"][row]) != refs[t]["noise_sha256"]:
                    raise ValueError(f"Official draw-0 noise mismatch: {t}")
                arrs.append((cap["goals"][row], cap["noise"][row]))
            goals, noise = (torch.as_tensor(np.stack(values), device=device) for values in zip(*arrs))
            scene, history = cache.batch(batch, loc, device)
            native.audit_goals(native.get_native_goals(model.fm_generator, scene, history[:, -1]), goals, batch)
            _, poses = native.sample_fixed_goals(model.fm_generator, scene, history[:, -1], goals, noise)
            if not poses.isfinite().all() or poses.shape != (len(batch),64,8,3):
                raise ValueError(f"Invalid four-step plans for {batch}")
            labels = sim.score(batch, poses.cpu().numpy(), goals.cpu().numpy(), [np.arange(64)]*len(batch), safety_only=True)
            scores = []
            for modules in both:
                use_scorer(model, modules)
                scores.append(select(model, poses, scene, history)[0])
            if not audited:
                use_scorer(model, both[0])
                control = []
                for t in batch:
                    with np.load(bank/"round_100/scenes"/(t+".npz"), allow_pickle=False) as z:
                        control.append(z["plans"][0])
                _, idx, _ = select(model, torch.as_tensor(np.stack(control), device=device), scene, history)
                expected = [int(refs[t]["slot_online"]) for t in batch]
                if idx.tolist() != expected:
                    raise ValueError(f"E10 scorer control replay mismatch: {batch}")
                direct = sim.score(batch, np.stack(control), goals.cpu().numpy(), [np.arange(64)]*len(batch), safety_only=True)
                for t, values in zip(batch, direct, strict=True):
                    with np.load(bank/"round_100/scenes"/(t+".npz"), allow_pickle=False) as z:
                        for k in FIELDS:
                            np.testing.assert_allclose(values[k], z[k][0], atol=2e-6, rtol=0, err_msg=f"{t} {k}")
                audited = True
            for j,t in enumerate(batch):
                if t in pending:
                    row = dict(token=t, identity=identity, ranks=np.stack(scores)[:,j], plans=poses[j].cpu().numpy(),
                               goals=goals[j].cpu().numpy(), noise_sha256=refs[t]["noise_sha256"],
                               **{k: labels[j][k] for k in FIELDS})
                    native.atomic(scene_dir/(t+".npz"), lambda f: np.savez_compressed(f, **row))
            if batch_idx == 0 or (batch_idx+1)%50 == 0:
                print(f"evaluation rank={rank} batches={batch_idx+1}/{len(batches)}", flush=True)
    finally:
        sim.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--round", type=int, default=100)
    p.add_argument("--diagnostic-scenes", type=int, default=0)
    p.add_argument("--reward-workers", type=int, default=3)
    evaluate(p.parse_args())
