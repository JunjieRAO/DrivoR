"""Evaluate frozen, online, and EMA scorer heads on the certified E5 draw-0 bank."""
import argparse
import copy
import hashlib
import inspect
import os
from pathlib import Path
import time

import numpy as np

from evaluate_scorer import (
    DATA_ROOT, OFFICIAL_SIZE, array_digest, banking, digest, load_bank_input, read, select,
)

E5_TRAIN = DATA_ROOT / "fm_goal_nft_winner10_random12_fork7_round100_20261126_075442"
E5_SHA = "3ecff8ddaa78d8b4b7eaafbc08c8a3a78fb410ef0ceb324335a70ee2103bb302"
VARIANTS = ("frozen", "online", "ema")


def e5_bank():
    return banking(E5_TRAIN, E5_SHA)


def head_variants(model, sidecar, step):
    import torch
    from navsim.agents.drivoR.fm_goal_scorer_adaptation import HEADS, STATE_PREFIX

    expected = dict(version=1, round=step, ema_decay=.95, pair_weight=0.,
                    scorer_lr=1.e-5, bank_source="current_pre_update")
    if any(sidecar.get(k) != v for k, v in expected.items()) or set(sidecar["heads"]) != set(HEADS):
        raise ValueError("Scorer state differs from the declared online E5 experiment")
    original = model.scorer.pred_score
    variants = {"frozen": original}
    expected_keys = {STATE_PREFIX + key for key in original.state_dict()
                     if key.split(".", 1)[0] in HEADS}
    for name in VARIANTS[1:]:
        state = original.state_dict().copy()
        update = sidecar[name]
        if set(update) != expected_keys:
            raise ValueError(f"Missing or unexpected {name} scorer head keys")
        changed = set()
        for path, value in update.items():
            key = path.removeprefix(STATE_PREFIX)
            before = state[key]
            if value.shape != before.shape or value.dtype != before.dtype or not torch.isfinite(value).all():
                raise ValueError(f"Scorer head tensor mismatch at {path}")
            if not torch.equal(before.cpu(), value.cpu()):
                changed.add(key.split(".", 1)[0])
            state[key] = value
        if changed != set(HEADS):
            raise ValueError(f"At least one {name} output head never changed")
        heads = copy.deepcopy(original)
        heads.load_state_dict(state, strict=True)
        variants[name] = heads.eval()
    if all(torch.equal(sidecar["online"][k], sidecar["ema"][k]) for k in expected_keys):
        raise ValueError("The trained EMA and online output heads are identical")
    return variants, expected


def evaluate(args):
    import torch
    from navsim.planning.script import evaluate_drivor_goal_nft_fixed as native
    from navsim.planning.script.cache_goal_nft_navtest_features import OfficialFeatureCache

    root, manifest, _ = e5_bank()
    config = native.RUN / "code/hydra/config.yaml"
    cert = native.RUN / "goal_navtest_workflow/baseline_verified.json"
    source = E5_TRAIN / "round_100.ckpt"
    ref = Path(manifest["a_reference_path"])
    if digest(source) != E5_SHA or digest(config) != manifest["config_sha256"] or digest(cert) != manifest["baseline_verification_sha256"]:
        raise ValueError("E5 checkpoint, configuration or feature certificate mismatch")
    verified = read(cert)
    loc = native.capture_index(verified)
    tokens = sorted(loc)
    if len(tokens) != OFFICIAL_SIZE or hashlib.sha256("\n".join(tokens).encode()).hexdigest() != manifest["tokens_sha256"]:
        raise ValueError("The certified scene list differs from the E5 bank")
    selected = set(args.tokens_file.read_text().split()) if args.tokens_file else set(tokens)
    if not selected or not selected <= loc.keys():
        raise ValueError("Unknown diagnostic token")
    rank = int(os.getenv("RANK", "0"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    if not args.tokens_file and world != 4:
        raise ValueError("Complete navtest requires four ranks")
    device = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    out = args.output.resolve()
    if any(out == p or out in p.parents or p in out.parents for p in (root, ref)):
        raise ValueError("Choose an evaluation directory separate from both input archives")
    folder = out / f"round_{args.round:03d}" / "scenes"
    folder.mkdir(parents=True, exist_ok=True)
    cache = OfficialFeatureCache(ref/"official_features", verified, config, Path(manifest["data_root"]))
    if cache.identity != manifest["feature_identity"]:
        raise ValueError("Visual features differ from the certified E5 bank")
    model = native.load_agent(config, source, device)._drivor_model.eval()
    model_sha = digest(inspect.getfile(model.score_proposals))
    if model_sha != manifest["inference_source_sha256"]["navsim.agents.drivoR.drivor_model"]:
        raise ValueError("Native deployment scorer source differs from the certified E5 bank")
    if [model._config[k] for k in ("noc","dac","ddc","ttc","ep","comfort")] != [1,1,0,5,5,2]:
        raise ValueError("Native score composition changed")
    if args.replay_only:
        variants, training = {"frozen": model.scorer.pred_score}, {}
    else:
        ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        variants, training = head_variants(model, ck, args.round)
        del ck
    bank_identity = digest(root/"round_100/manifest.json")
    info = dict(schema="e5-fixed-bank-three-scorers-v1", split="navtest", generator_sha256=E5_SHA,
                bank_identity=bank_identity, feature_identity=cache.identity, round=args.round, n_scenes=len(selected),
                checkpoint_sha256=None if args.replay_only else digest(args.checkpoint), training=training,
                variants=list(variants), diagnostic=bool(args.tokens_file), replay_only=args.replay_only,
                tokens_sha256=hashlib.sha256("\n".join(sorted(selected)).encode()).hexdigest(),
                scorer_source_sha256=model_sha, evaluator_sha256=digest(__file__), draw=0, candidates=64)
    identity = native.run_manifest(folder.parent/"manifest.json", info)
    batches = native.assigned_batches(loc, sorted(selected), rank, world, manifest["batch_size"])
    owned = {t for batch in batches for t in batch if t in selected}
    pending = set()
    for t in owned:
        file = folder/(t+".npz")
        if file.exists():
            with np.load(file, allow_pickle=False) as z:
                if str(z["token"]) != t or str(z["identity"]) != identity or z["ranks"].shape != (len(variants),64):
                    raise ValueError(f"Invalid prior evaluation row {t}")
        else:
            pending.add(t)
    start = time.monotonic()
    count = 0
    with torch.inference_mode():
        for batch in batches:
            if pending.isdisjoint(batch):
                continue
            scene, history = cache.batch(batch, loc, device)
            plans, noises = [], []
            for t in batch:
                path, row = loc[t]
                captured = native.capture_arrays(path)
                p, n = load_bank_input(root, t, captured["tokens"][row], captured["noise"][row],
                                       loc, bank_identity, cache.identity, E5_SHA)
                plans.append(p)
                noises.append(n)
            pc = torch.as_tensor(np.stack(plans), device=device)
            ranks, slots = [], []
            for name, heads in variants.items():
                model.scorer.pred_score = heads
                rank_scores, index, _ = select(model, pc, scene, history)
                ranks.append(rank_scores)
                slots.append(index)
            previous = count
            for i, t in enumerate(batch):
                if t not in pending:
                    continue
                row = dict(token=t, identity=identity, plans_sha256=array_digest(plans[i]), noise_sha256=noises[i],
                           ranks=np.stack(ranks)[:,i], slots=np.stack(slots)[:,i])
                native.atomic(folder/(t+".npz"), lambda f: np.savez_compressed(f, **row))
                count += 1
            if not previous or count//100 != previous//100 or count == len(pending):
                print(f"round={args.round} rank={rank} complete={count}/{len(pending)} "
                      f"resumed={len(owned)-len(pending)} elapsed_s={time.monotonic()-start:.1f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--round", type=int, default=100)
    parser.add_argument("--tokens-file", type=Path)
    parser.add_argument("--replay-only", action="store_true")
    args = parser.parse_args()
    if (args.replay_only and (not args.tokens_file or args.checkpoint)) or (not args.replay_only and not args.checkpoint):
        parser.error("Use --checkpoint, or --replay-only with a diagnostic token list")
    evaluate(args)
