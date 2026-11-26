"""Run both actual native scorers on the same certified E4 deployment proposals."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import time

import numpy as np


PACKAGE = Path(__file__).resolve().parent
DATA_ROOT = Path("/mnt/workspace/roa7sgh/DrivoR/exp/ke")
E4_TRAIN = DATA_ROOT/"fm_goal_nft_winner10_planning12_fork7_round100_20261126_051656"
E4_SHA = "1f3246dfb5ffabc4f21242f61d7d85e6aa229067a8ed51bc4a6a2b1a606dc7f9"
OFFICIAL_SIZE = 12146


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(8<<20),b""):
            h.update(block)
    return h.hexdigest()


def array_digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def banking(train_dir=E4_TRAIN, checkpoint_sha=E4_SHA):
    bank=train_dir/"navtest_v1_paired"
    manifest_path=bank/"round_100/manifest.json"
    m=read(manifest_path)
    summary=read(bank/"summary.json")
    groups=read(bank/"goal_groups/round_100/summary.json")
    if (m["checkpoint_sha256"]!=checkpoint_sha or summary["checkpoint_sha256"]!=checkpoint_sha or groups["target_ckpt"]!=checkpoint_sha
            or m["n_scenes"]!=OFFICIAL_SIZE or m["batch_size"]!=4 or m["schema"]!="paired-goal-nft-navtest-v3"
            or groups["membership_sha256"]!=summary["membership_sha256"] or summary["scenes"]!=OFFICIAL_SIZE):
        raise ValueError("Unexpected proposal archive, goal groups or deployment summary")
    return bank,m,summary


def frozen_architecture(source, checkpoint, step, contract, config):
    import torch
    src=torch.load(source,map_location="cpu",mmap=True,weights_only=False)
    ck=torch.load(checkpoint,map_location="cpu",mmap=True,weights_only=False)
    meta=ck.get("nft",{})
    if (ck.get("global_step")!=step or meta.get("round")!=step
            or any(meta.get(k)!=v for k,v in contract["expected_nft"].items())
            or Path(meta.get("base_checkpoint","")).resolve()!=source.resolve()
            or digest(meta["agent_config"])!=digest(config)):
        raise ValueError("Scorer checkpoint training metadata, reference or round differs")
    a,b=src["state_dict"],ck["state_dict"]
    if a.keys()!=b.keys():
        raise ValueError("Model state keys differ")
    allowed=tuple(contract["trainable_prefixes"])
    changed=[]
    for k,v in a.items():
        if v.shape!=b[k].shape or v.dtype!=b[k].dtype:
            raise ValueError(f"Scorer checkpoint changed architecture at {k}")
        if not torch.equal(v,b[k]):
            if not k.startswith(allowed):
                raise ValueError(f"Non-scorer tensor changed at {k}")
            if not torch.isfinite(b[k]).all():
                raise ValueError(f"Nonfinite model tensor at {k}")
            changed.append(k)
    if not changed:
        raise ValueError("No scorer tensor was updated")
    return changed,{k:meta[k] for k in contract["expected_nft"]}


def load_bank_input(root, token, ar, noise, loc, identity, feature_id, checkpoint_sha=E4_SHA):
    path,row=loc[token]
    file=root/"round_100/scenes"/(token+".npz")
    with np.load(file,allow_pickle=False) as z:
        if (str(z["token"])!=token or int(z["round"])!=100 or str(z["checkpoint_sha256"])!=checkpoint_sha
                or str(z["identity"])!=identity or str(z["feature_identity"])!=feature_id
                or int(z["capture_row"])!=row or int(z["capture_rank"])!=int(path.parent.name.split("_")[-1])
                or int(z["capture_batch"])!=int(path.stem.split("_")[-1]) or str(z["noise_sha256"][0])!=array_digest(noise)):
            raise ValueError(f"Misaligned fixed trajectory bank or initial noise at {token}")
        all_plans=z["plans"]
        if all_plans.shape!=(4,64,8,3):
            raise ValueError(f"Invalid trajectory bank for {token}")
        poses=all_plans[0]
        if poses.dtype!=np.float32 or not np.isfinite(poses).all() or ar!=token:
            raise ValueError(f"Invalid official proposals for {token}")
        return poses, str(z["noise_sha256"][0])


def select(model, poses, scene, history):
    import torch
    encoded=model.encode_ego(history)
    selected=model.score_proposals(poses,encoded,scene)
    rank=selected["pdm_score"]
    if (rank.shape!=poses.shape[:2] or torch.isnan(rank).any() or torch.isposinf(rank).any()
            or not torch.isfinite(rank).any(dim=1).all()):
        raise ValueError("Native scorer returned non-finite or empty rankings")
    index=rank.argmax(dim=1)
    returned=selected["trajectory"]
    if not torch.equal(returned,poses[torch.arange(len(index),device=poses.device),index]):
        raise ValueError("Native model returned a different trajectory from its reported selection")
    return rank.cpu().numpy(),index.cpu().numpy(),returned.cpu().numpy()


def run(args):
    import torch
    from navsim.planning.script import evaluate_drivor_goal_nft_fixed as native
    from navsim.planning.script.cache_goal_nft_navtest_features import OfficialFeatureCache

    root,m,_=banking()
    old=E4_TRAIN/"round_100.ckpt"
    config=native.RUN/"code/hydra/config.yaml"
    contract=read(args.contract)
    target=old if args.replay_only else args.checkpoint.resolve(strict=True)
    if digest(old)!=E4_SHA:
        raise ValueError("E4 checkpoint differs from the certified trajectory bank")
    if args.replay_only:
        changed,training=[],{}
    else:
        changed,training=frozen_architecture(old,target,args.round,contract,config)
    sha=digest(target) if target!=old else E4_SHA
    if not args.replay_only and sha==E4_SHA:
        raise ValueError("Expected post-trained scorer parameters")
    a_ref=Path(m["a_reference_path"])
    cert=native.RUN/"goal_navtest_workflow/baseline_verified.json"
    if digest(config)!=m["config_sha256"] or digest(cert)!=m["baseline_verification_sha256"]:
        raise ValueError("Frozen encoder or official navtest source differs")
    file_sha=digest(root/"round_100/manifest.json")
    verified=read(cert)
    loc=native.capture_index(verified)
    all_tokens=sorted(loc)
    if (len(loc)!=OFFICIAL_SIZE or hashlib.sha256("\n".join(all_tokens).encode()).hexdigest()!=m["tokens_sha256"]):
        raise ValueError("Invalid official navtest token set")
    subset=args.tokens_file.read_text().split() if args.tokens_file else all_tokens
    if not subset or len(set(subset))!=len(subset) or not set(subset)<=loc.keys():
        raise ValueError("Unknown or duplicate diagnostic tokens")
    world=int(os.getenv("WORLD_SIZE","1")); rank=int(os.getenv("RANK","0"))
    if not args.tokens_file and world!=4:
        raise ValueError("Formal navtest requires all four ranks")
    device=torch.device("cuda",int(os.getenv("LOCAL_RANK","0")))
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    cache=OfficialFeatureCache(a_ref/"official_features",verified,config,Path(m["data_root"]))
    if cache.identity!=m["feature_identity"]:
        raise ValueError("Official B16 encoding cache no longer matches E4")
    out=args.output.resolve()
    if any(out==p or out in p.parents or p in out.parents for p in (root,a_ref)):
        raise ValueError("Cannot write into or over a historical evaluation")
    folder=out/f"round_{args.round:03d}"/"scenes"
    folder.mkdir(parents=True,exist_ok=True)
    base=native.load_agent(config,old,device)._drivor_model
    score_model=base if args.replay_only else native.load_agent(config,target,device)._drivor_model
    if digest(inspect.getfile(base.score_proposals))!=m["inference_source_sha256"]["navsim.agents.drivoR.drivor_model"]:
        raise ValueError("Native scorer model source differs from the E4 archive")
    for model in [base,score_model]:
        if [model._config[k] for k in ("noc","dac","ddc","ttc","ep","comfort")]!=[1,1,0,5,5,2]:
            raise ValueError("Native score composition differs from the E4 deployment")
    manifest=dict(schema="frozen-bank-native-scorer-v1",split="navtest",round=args.round,checkpoint=str(target),
        checkpoint_sha256=sha,base_sha256=E4_SHA,e4_eval=str(root),e4_manifest_sha256=file_sha,
        source_sha256=digest(__file__),scorer_source_sha256=digest(inspect.getfile(base.score_proposals)),
        feature_identity=cache.identity,official_config_sha256=digest(config),tokens_sha256=m["tokens_sha256"],
        n_scenes=len(subset),subset_sha256=hashlib.sha256("\n".join(sorted(subset)).encode()).hexdigest(),
        replay_only=args.replay_only,input_draw=0,proposals_per_scene=64,changed_parameters=changed,training=training,
        contract_sha256=digest(args.contract))
    identity=native.run_manifest(folder.parent/"manifest.json",manifest)
    batches=native.assigned_batches(loc,subset,rank,world,m["batch_size"])
    wanted=set(subset)
    owned={t for batch in batches for t in batch if t in wanted}
    pending=set()
    for t in owned:
        path=folder/(t+".npz")
        if path.exists():
            with np.load(path,allow_pickle=False) as z:
                if (str(z["identity"])!=identity or str(z["token"])!=t or z["rank_model"].shape!=(64,)):
                    raise ValueError(f"Invalid resumable row {t}")
        else:
            pending.add(t)
    count=0
    start=time.monotonic()
    with torch.inference_mode():
        for batch in batches:
            if pending.isdisjoint(batch):
                continue
            scene,history=cache.batch(batch,loc,device)
            proposals=[]; noises=[]
            for t in batch:
                p,row=loc[t]
                capture=native.capture_arrays(p)
                poses,noise=load_bank_input(root,t,capture["tokens"][row],capture["noise"][row],loc,file_sha,cache.identity)
                proposals.append(poses); noises.append(noise)
            pc=torch.as_tensor(np.stack(proposals),device=device)
            rank_b,slot_b,pick_b=select(base,pc,scene,history)
            rank_n,slot_n,pick_n=(rank_b,slot_b,pick_b) if args.replay_only else select(score_model,pc,scene,history)
            prev=count
            for i,t in enumerate(batch):
                if t not in pending:
                    continue
                vals=dict(token=t,identity=identity,bank_sha256=array_digest(proposals[i]),
                          noise_sha256=noises[i],rank_base=rank_b[i],rank_model=rank_n[i],
                          slot_base=slot_b[i],slot_model=slot_n[i],
                          selected_base_sha256=array_digest(pick_b[i]),selected_model_sha256=array_digest(pick_n[i]))
                native.atomic(folder/(t+".npz"),lambda f:np.savez_compressed(f,**vals))
                count+=1
            if prev==0 or prev//100!=count//100 or count==len(pending):
                print(f"round={args.round} rank={rank} complete={count}/{len(pending)} "
                      f"resumed={len(owned)-len(pending)} elapsed_s={time.monotonic()-start:.1f}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--round",type=int,default=100)
    p.add_argument("--contract",type=Path,default=PACKAGE/"scorer.json")
    p.add_argument("--tokens-file",type=Path)
    p.add_argument("--replay-only",action="store_true")
    a=p.parse_args()
    if (not a.replay_only and not a.checkpoint) or (a.replay_only and (not a.tokens_file or a.checkpoint)):
        p.error("Replay-only is isolated to diagnostic tokens; a post-trained checkpoint is mandatory otherwise")
    run(a)
