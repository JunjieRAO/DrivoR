"""Paired NAVSIM-v1 draw-0 deployment of an eight-step model with learned native goals."""

import argparse
import copy
import csv
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from evaluate_fm4_full import E10, E10_EVAL, E10_SCORER_SHA, FIELDS, PREFIX, use_scorer
from evaluate_online_ema import E5_SHA, E5_TRAIN, e5_bank
from evaluate_scorer import OFFICIAL_SIZE, array_digest, digest, read, select

from navsim.agents.drivoR.fm_goal_online_scorer import scorer_parameters
from navsim.planning.script import evaluate_drivor_goal_nft_fixed as native
from navsim.planning.script.cache_goal_nft_navtest_features import OfficialFeatureCache

SCHEMA = "native-multigoal-e10-draw0-v1"
E10_GENERATOR_SHA = "3826a74f8b3d5554b27be6fb5f7d1950e729ab92533f052910f6da908d5d8628"
E10_CSV_SHA = "678a76a252a951888fab7a433d21744bacf5c277cfe109ea42b24c7acea0f893"
E10_REPLAY_SHA = "5345dcf228457f9bebe064f53f6c7f3857d6664c59a5c3c3cdd45b37d71fb68d"


def e10_reference():
    replay = E10 / "e5_generator_replay.json"
    checks = (
        (replay, E10_REPLAY_SHA),
        (E10_EVAL / "per_scene.csv", E10_CSV_SHA),
        (E10 / "scorer_round_100.pt", E10_SCORER_SHA),
        (E10 / "round_100.ckpt", E10_GENERATOR_SHA),
        (E5_TRAIN / "round_100.ckpt", E5_SHA),
    )
    for path, expected in checks:
        if digest(path) != expected:
            raise ValueError(f"Certified E10 input changed at {path}")
    evidence = read(replay)
    if (
        Path(evidence["reference"]).resolve() != E5_TRAIN.resolve()
        or Path(evidence["candidate"]).resolve() != E10.resolve()
        or any(evidence["rounds"]["100"][k]["changed_tensors"] for k in ("dit", "frozen_native_model"))
    ):
        raise ValueError("Cannot pair archived E5 proposals with the deployed E10 online scorer")
    with (E10_EVAL / "per_scene.csv").open() as stream:
        return {row["token"]: row for row in csv.DictReader(stream)}


def read_sidecar(path, step, *, heads_only=False):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    version = saved.get("version")
    if (
        saved.get("round") != step
        or version not in (1, 2)
        or saved.get("pair_weight") != 0.0
        or saved.get("bank_source") != "current_pre_update"
        or heads_only
        and version != 1
        or version == 2
        and (
            saved.get("scope") != "full_score_path"
            or saved.get("rank_components") != []
            or saved.get("component_rank_weight") != 0.0
        )
    ):
        raise ValueError(f"Expected matching heads-only or full scorer without ranking at {path}")
    return saved


def scorers(model, sources, step):
    baseline = torch.load(E10 / "round_100.ckpt", map_location="cpu", mmap=True, weights_only=False)[
        "state_dict"
    ]
    modules = ("pos_embed", "scorer_attention", "scorer.pred_score")
    original = (model.pos_embed, model.scorer_attention, model.scorer.pred_score)
    for name, module in zip(modules, original, strict=True):
        prefix = PREFIX + name + "."
        module.load_state_dict(
            {key[len(prefix) :]: v for key, v in baseline.items() if key.startswith(prefix)}, strict=True
        )
    result = {}
    for name, path in sources.items():
        side = read_sidecar(path, 100 if name == "e10_online" else step, heads_only=name != "arm_online")
        active = tuple(copy.deepcopy(module) for module in original)
        use_scorer(model, active)
        parameters = scorer_parameters(model, full=side["version"] == 2)
        if set(parameters) != set(side["online"]):
            raise ValueError(f"Missing or unexpected scorer keys at {path}")
        for key, p in parameters.items():
            value = side["online"][key]
            if p.shape != value.shape or p.dtype != value.dtype or not value.isfinite().all():
                raise ValueError(f"Invalid online scorer tensor {key} at {path}")
            p.copy_(value)
        result[name] = active
    return result


def native_plans(generator, scene, history, noise):
    # Capture precisely the output actually used by the native deployment path,
    # without invoking the goal decoder twice or supplying any external goals.
    captured = []

    def save_goals(_module, _inputs, output):
        captured.append(output.detach())

    with generator.goal_head.register_forward_hook(save_goals):
        poses = generator.sample(scene, history[:, -1], noise=noise)
    if (
        len(captured) != 1
        or captured[0].shape != (len(scene), 64, 4)
        or not captured[0].isfinite().all()
        or poses.shape != (len(scene), 64, 8, 3)
        or not poses.isfinite().all()
    ):
        raise ValueError("Invalid native eight-step plans/goals")
    return captured[0], poses


def audit_reference(model, modules, simulator, batch, bank, refs, scene, history, cap_goals, device):
    plans, labels = [], []
    for token in batch:
        with np.load(bank / "round_100/scenes" / (token + ".npz"), allow_pickle=False) as archive:
            archived = archive["plans"][0]
            if str(archive["token"]) != token or array_digest(archived) != refs[token]["plans_sha256"]:
                raise ValueError(f"Archived E10 plan hash mismatch at {token}")
            plans.append(archived)
            labels.append({k: archive[k][0] for k in FIELDS})
    use_scorer(model, modules)
    plans = np.stack(plans)
    _, slots, _ = select(model, torch.from_numpy(plans).to(device), scene, history)
    if slots.tolist() != [int(refs[t]["slot_online"]) for t in batch]:
        raise ValueError(f"Historical E10 scorer selection replay failed in {batch}")
    direct = simulator.score(batch, plans, cap_goals, [None] * len(batch), safety_only=True)
    for token, row, reference in zip(batch, direct, labels, strict=True):
        for key in FIELDS:
            np.testing.assert_allclose(row[key], reference[key], atol=2e-6, rtol=0, err_msg=f"{token} {key}")


@torch.inference_mode()
def evaluate(args):
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    bank, manifest, _ = e5_bank()
    cfg = native.RUN / "code/hydra/config.yaml"
    cert = native.RUN / "goal_navtest_workflow/baseline_verified.json"
    train_cfg = read(args.train / "config.json")
    expected_base = native.RUN / "lightning_logs/version_0/checkpoints/last.ckpt"
    if (
        train_cfg.get("sampling_steps") != 8
        or Path(train_cfg["base_checkpoint"]).resolve() != expected_base.resolve()
        or digest(train_cfg["agent_config"]) != digest(cfg)
        or digest(cfg) != manifest["config_sha256"]
        or digest(cert) != manifest["baseline_verification_sha256"]
    ):
        raise ValueError("Unexpected training origin, sampling steps or navtest reference")
    refs = e10_reference()
    verified = read(cert)
    loc = native.capture_index(verified)
    tokens = sorted(refs)
    if len(tokens) != OFFICIAL_SIZE or set(tokens) != set(loc):
        raise ValueError("E10, capture and official scene lists differ")
    if args.diagnostic_scenes:
        if not 1 <= args.diagnostic_scenes < OFFICIAL_SIZE:
            raise ValueError("Invalid diagnostic sample size")
        # Preserve the official rank/batch shapes even for a short smoke.
        ordered = sorted(
            tokens,
            key=lambda t: (
                int(loc[t][0].stem.split("_")[-1]),
                loc[t][1] // manifest["batch_size"],
                int(loc[t][0].parent.name.split("_")[-1]),
                loc[t][1],
            ),
        )
        tokens = sorted(ordered[: args.diagnostic_scenes])
    elif world != 4 or args.round != 100:
        raise ValueError("Complete navtest requires four ranks and round 100")
    feature = OfficialFeatureCache(
        Path(manifest["a_reference_path"]) / "official_features", verified, cfg, Path(manifest["data_root"])
    )
    if feature.identity != manifest["feature_identity"]:
        raise ValueError("Unexpected scene feature cache")
    ckpt = args.train / f"round_{args.round:03}.ckpt"
    sources = {
        "e10_online": E10 / "scorer_round_100.pt",
        "arm_online": args.train / f"scorer_round_{args.round:03}.pt",
    }
    if args.winner_heads is not None:
        sources["winner_heads"] = args.winner_heads
    scene_dir = args.output / "scenes"
    scene_dir.mkdir(parents=True, exist_ok=True)
    identity = native.run_manifest(
        args.output / "manifest.json",
        {
            "schema": SCHEMA,
            "diagnostic": bool(args.diagnostic_scenes),
            "round": args.round,
            "draw": 0,
            "batch_size": manifest["batch_size"],
            "sampling_steps": 8,
            "candidates": 64,
            "goal_source": "current_checkpoint_native_goal_head",
            "n_scenes": len(tokens),
            "variants": list(sources),
            "config_sha256": digest(cfg),
            "train_config_sha256": digest(args.train / "config.json"),
            "checkpoint": str(ckpt.resolve()),
            "checkpoint_sha256": digest(ckpt),
            "scorers": {k: {"path": str(v.resolve()), "sha256": digest(v)} for k, v in sources.items()},
            "e10_generator_sha256": E10_GENERATOR_SHA,
            "e10_csv_sha256": E10_CSV_SHA,
            "e5_archive_sha256": E5_SHA,
            "e10_replay_sha256": E10_REPLAY_SHA,
            "feature_identity": feature.identity,
            "metric_cache": manifest["metric_cache"],
            "evaluator_sha256": digest(__file__),
            "tokens_sha256": hashlib.sha256("\n".join(tokens).encode()).hexdigest(),
        },
    )
    model = native.load_agent(cfg, ckpt, device)._drivor_model.eval()
    generator = model.fm_generator
    if generator.inference_steps != 8:
        raise ValueError("Checkpoint deployment sampler is not eight-step")
    variants = scorers(model, sources, args.round)
    batches = native.assigned_batches(loc, tokens, rank, world, manifest["batch_size"])
    desired = set(tokens)
    simulator = native.scoring.FMGoalNFTScorer(Path(manifest["metric_cache"]), args.reward_workers)
    audited = False
    try:
        for i, batch in enumerate(batches):
            pending = [t for t in batch if t in desired and not (scene_dir / (t + ".npz")).exists()]
            if not pending:
                continue
            noise_list, reference_goals = [], []
            for token in batch:
                path, row = loc[token]
                capture = native.capture_arrays(path)
                noise = capture["noise"][row]
                if capture["tokens"][row] != token or array_digest(noise) != refs[token]["noise_sha256"]:
                    raise ValueError(f"Unpaired noise at {token}")
                noise_list.append(noise)
                if not audited:
                    reference_goals.append(capture["goals"][row])
            scene, history = feature.batch(batch, loc, device)
            if not audited:
                audit_reference(
                    model,
                    variants["e10_online"],
                    simulator,
                    batch,
                    bank,
                    refs,
                    scene,
                    history,
                    np.stack(reference_goals),
                    device,
                )
                audited = True
            goals, poses = native_plans(
                generator, scene, history, torch.from_numpy(np.stack(noise_list)).to(device)
            )
            plans, targets = poses.cpu().numpy(), goals.cpu().numpy()
            labels = simulator.score(batch, plans, targets, [None] * len(batch), safety_only=True)
            scores = []
            for modules in variants.values():
                use_scorer(model, modules)
                scores.append(select(model, poses, scene, history)[0])
            for j, token in enumerate(batch):
                if token in pending:
                    data = dict(
                        token=token,
                        identity=identity,
                        goals=targets[j],
                        plans=plans[j],
                        ranks=np.stack(scores)[:, j],
                        noise_sha256=refs[token]["noise_sha256"],
                        **{k: labels[j][k] for k in FIELDS},
                    )
                    native.atomic(
                        scene_dir / (token + ".npz"),
                        lambda handle, row=data: np.savez_compressed(handle, **row),
                    )
            if i == 0 or (i + 1) % 50 == 0:
                print(f"rank {rank}: {i + 1}/{len(batches)} native-goal batches", flush=True)
    finally:
        simulator.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--round", type=int, default=100)
    parser.add_argument("--diagnostic-scenes", type=int, default=0)
    parser.add_argument("--reward-workers", type=int, default=3)
    parser.add_argument("--winner-heads", type=Path)
    evaluate(parser.parse_args())
