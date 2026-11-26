"""Score one completed frozen-goal DiT checkpoint using the certified A navtest v3 prediction path."""
import argparse
import hashlib
import inspect
import json
import os
import sys
import time
from pathlib import Path


BUNDLE = Path(__file__).resolve().parent
NAVTEST_SCENES = 12146
REF_FIELDS = ("schema","split","base_sha256","config_sha256","baseline_verification_sha256","official_navtest_sha256",
              "tokens_sha256","n_scenes","metric_cache","data_root","source_sha256","scorer_sha256","noise_stream",
              "noise","device_type","batch_size","feature_identity","feature_layout")


def read(path):
    return json.loads(Path(path).read_text())


def safe_paths(out, ref):
    a, b = Path(out).resolve(), Path(ref).resolve()
    if a == b or a in b.parents or b in a.parents:
        raise ValueError(f"New output and historical A results must be disjoint directories: {a}, {b}")
    return a, b


def reference(ref, step):
    b = read(ref / "round_000/manifest.json")
    p = read(ref / f"round_{step:03d}/manifest.json")
    if (step <= 0 or b["round"] != 0 or p["round"] != step or b["n_scenes"] != NAVTEST_SCENES
            or b["schema"] != "paired-goal-nft-navtest-v3" or b["split"] != "navtest"
            or any(b[k] != p[k] for k in REF_FIELDS)):
        raise ValueError("Historic A reference rounds or input identities differ")
    if b["checkpoint_sha256"] != b["base_sha256"] or b["checkpoint_sha256"] == p["checkpoint_sha256"]:
        raise ValueError("Invalid A reference checkpoint identities")
    ds = read(ref / "deployment64/summary.json")
    gs = read(ref / f"goal_groups/round_{step:03d}/summary.json")
    if (ds["baseline_verified"]["selected_index_matches"] != NAVTEST_SCENES or gs["scenes"] != NAVTEST_SCENES
            or gs["target_ckpt"] != p["checkpoint_sha256"] or gs["baseline_ckpt"] != b["base_sha256"]
            or ds["rounds"][f"round_{step:03d}"]["checkpoint_sha256"] != p["checkpoint_sha256"]):
        raise ValueError("Historical A summaries and reference manifests disagree")
    return b, p


def validate_weights(checkpoint, step, base, contract, native):
    import torch
    sha = native.digest(checkpoint)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    meta = ck.get("nft", {})
    expected = contract["expected_nft"]
    if (not expected.get("training_scheme") or expected.get("trainable") != "fm_generator.dit"
            or not all(meta.get(k) == v for k,v in expected.items()) or not contract.get("label")
            or ck.get("global_step") != step or meta.get("round") != step
            or Path(meta.get("base_checkpoint","")).resolve() != base.resolve()):
        raise ValueError("Checkpoint metadata differs from requested round, source, or training contract")
    config_hash = native.digest(native.RUN/"code/hydra/config.yaml")
    if "agent_config" in meta and native.digest(Path(meta["agent_config"])) != config_hash:
        raise ValueError("Trainer used a different source configuration")
    if meta.get("winner_supervision") == "native" and meta.get("winner_config_sha256") != config_hash:
        raise ValueError("Winner supervision used a different source configuration")
    source = torch.load(base, map_location="cpu", weights_only=False, mmap=True)["state_dict"]
    state = ck["state_dict"]
    if source.keys() != state.keys():
        raise ValueError("Architecture/key mismatch")
    changed = 0
    for key, before in source.items():
        after = state[key]
        if before.shape != after.shape or before.dtype != after.dtype:
            raise ValueError(f"Parameter shape/dtype mismatch at {key}")
        if not torch.equal(before, after):
            if not key.startswith("agent._drivor_model.fm_generator.dit."):
                raise ValueError(f"Frozen parameter changed at {key}; A features or goal grouping cannot be reused")
            changed += 1
    if not changed:
        raise ValueError("Claimed post-training checkpoint contains no changed DiT weights")
    keys = ("training_scheme","trainable","round","base_checkpoint","agent_config","pool_sha256",
            "scene_quotas","sampling_steps","draws_per_goal","world_size","seed","winner_supervision",
            "winner_rng","winner_config_sha256","winner_replay_weight")
    return sha, changed, {k:meta[k] for k in keys if k in meta}


def load_online_heads(model, checkpoint, step):
    """Use the online heads trained alongside the generator from this exact checkpoint."""
    import torch
    from navsim.agents.drivoR.fm_goal_scorer_adaptation import HEADS, STATE_PREFIX

    data = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    state = data["online_scorer_state"]
    if (not data["nft"].get("online_scorer") or data["global_step"] != step
            or state["version"] != 1 or state["round"] != step or set(state["heads"]) != set(HEADS)):
        raise ValueError("The checkpoint does not contain the matching online scorer")
    modules = model.scorer.pred_score
    targets = {f"{STATE_PREFIX}{name}.{key}": param for name in HEADS
               for key, param in modules[name].named_parameters()}
    online = state["online"]
    if online.keys() != targets.keys():
        raise ValueError("Online scorer tensor keys differ from the native five heads")
    changed = set()
    with torch.no_grad():
        for key, target in targets.items():
            value = online[key]
            if value.shape != target.shape or value.dtype != target.dtype or not torch.isfinite(value).all():
                raise ValueError(f"Invalid online scorer tensor at {key}")
            if not torch.equal(value, target.cpu()):
                changed.add(key[len(STATE_PREFIX):].split(".", 1)[0])
            target.copy_(value)
    if changed != set(HEADS):
        raise ValueError("At least one trained scorer head still matches its initialization")


def run(args):
    import cv2
    import torch
    import yaml
    from navsim.planning.script import evaluate_drivor_goal_nft_fixed as native
    from navsim.planning.script.cache_goal_nft_navtest_features import OfficialFeatureCache
    import navsim.agents.drivoR.fm_generator as fm
    import navsim.agents.drivoR.fm_goal_nft_model as fixed
    from navsim.agents.drivoR import fm_nft_runtime, drivor_model

    root, ref = safe_paths(args.output, args.reference)
    base_ref, a_ref = reference(ref, args.round)
    cv2.setNumThreads(0)
    torch.set_num_threads(1)
    rank, world = int(os.getenv("RANK","0")), int(os.getenv("WORLD_SIZE","1"))
    if world != 4 or not 0 <= rank < world:
        raise ValueError("Full paired navtest uses four inference ranks")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    args.verified = native.RUN / "goal_navtest_workflow/baseline_verified.json"
    certified = read(args.verified)
    config = native.RUN/"code/hydra/config.yaml"
    base = Path(certified["checkpoint"]["path"])
    contract = read(args.contract)
    if (native.digest(base) != base_ref["base_sha256"] or native.digest(config) != base_ref["config_sha256"]
            or native.digest(args.verified) != base_ref["baseline_verification_sha256"]
            or native.digest(Path(native.__file__)) != base_ref["source_sha256"]
            or native.digest(Path(inspect.getfile(native.scoring))) != base_ref["scorer_sha256"]):
        raise ValueError("A's certified model, configuration, native rollout or scoring implementation differs")
    sha, n_changed, trained = validate_weights(args.checkpoint.resolve(), args.round, base, contract, native)
    if sha in {base_ref["base_sha256"],a_ref["checkpoint_sha256"]}:
        raise ValueError("Selected follow-up checkpoint is one of the comparison checkpoints")
    data = Path(base_ref["data_root"])
    metric_cache = Path(base_ref["metric_cache"])
    cache = OfficialFeatureCache(ref/"official_features", certified, config, data)
    if cache.identity != base_ref["feature_identity"]:
        raise ValueError("Feature cache differs from the certified deployment")
    loc = native.capture_index(certified)
    tokens = sorted(loc)
    official = Path(native.__file__).resolve().parent/"config/common/train_test_split/scene_filter/navtest.yaml"
    split = yaml.safe_load(official.read_text())
    if (set(split["tokens"]) != loc.keys() or native.digest(official) != base_ref["official_navtest_sha256"]
            or len(tokens) != NAVTEST_SCENES or hashlib.sha256("\n".join(tokens).encode()).hexdigest() != base_ref["tokens_sha256"]):
        raise ValueError("Official paired navtest token coverage differs")
    index = native.index_metric_scenes(data, metric_cache, "test", set(split["log_names"]), set(tokens), split["num_history_frames"])
    if index.keys() != loc.keys():
        raise ValueError("Raw inputs/metric caches do not cover navtest")
    args.noise_stream = base_ref["noise_stream"]
    output = root / f"round_{args.round:03d}" / "scenes"
    output.mkdir(parents=True,exist_ok=True)
    meta = dict(base_ref, round=args.round, checkpoint_sha256=sha, followup=contract,
                followup_contract_sha256=native.digest(args.contract), changed_dit_tensors=n_changed, trained=trained,
                followup_checkpoint=str(args.checkpoint.resolve()), a_reference_path=str(ref),
                a_reference_checkpoint_sha256=a_ref["checkpoint_sha256"], wrapper_sha256=native.digest(Path(__file__)),
                inference_source_sha256={m.__name__: native.digest(Path(m.__file__)) for m in (fm,fixed,fm_nft_runtime,drivor_model)})
    identity = native.run_manifest(output.parent/"manifest.json",meta)
    batches = native.assigned_batches(loc,tokens,rank,world,base_ref["batch_size"])
    owned = [token for batch in batches for token in batch]
    pending = {t for t in owned if not native.check_resume(output/f"{t}.npz", t, identity)}
    if not pending:
        print(f"rank={rank} verified complete shard of {len(owned)} scenes",flush=True)
        return
    agent = native.load_agent(config,args.checkpoint,device)
    model = agent._drivor_model
    if contract.get("deployment_scorer") == "online":
        load_online_heads(model, args.checkpoint, args.round)
    if [model._config[k] for k in ("noc","dac","ddc","ttc","ep","comfort")] != [1,1,0,5,5,2]:
        raise ValueError("Learned scorer assembly differs from the official run")
    scorer = native.scoring.FMGoalNFTScorer(metric_cache,args.workers)
    start = time.monotonic()
    complete = 0
    try:
        for batch in batches:
            save = pending.intersection(batch)
            if not save:
                continue
            native.evaluate_batch(agent,scorer,cache,index,loc,batch,save,args,device,output,identity,sha)
            last = complete
            complete += len(save)
            if last == 0 or last//100 != complete//100 or complete==len(pending):
                print(f"round={args.round} rank={rank} complete={complete}/{len(pending)} "
                      f"resumed={len(owned)-len(pending)} elapsed_s={time.monotonic()-start:.1f}",flush=True)
    finally:
        scorer.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--round",type=int,default=100)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--contract",type=Path,default=BUNDLE/"winner10.json")
    run(p.parse_args())
