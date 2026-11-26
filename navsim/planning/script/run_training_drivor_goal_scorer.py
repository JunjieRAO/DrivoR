"""E6. Adapt native scorer output heads on one deployment draw from each of E4's 64 goals."""
import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist

from navsim.agents.drivoR.fm_goal_nft_model import get_native_goals, sample_fixed_goals
from navsim.agents.drivoR.fm_goal_scorer_adaptation import (
    HEADS, RANK_WEIGHTS, adaptation_loss, freeze_for_scorer, make_scorer_checkpoint, restore_scorer_checkpoint,
)
from navsim.agents.drivoR.fm_goal_training_scorer import TrainingFMGoalNFTScorer
from navsim.agents.drivoR.fm_nft_runtime import load_agent, load_train_index, scene_features_batch
from navsim.planning.script.run_training_drivor_fm1_nft import (
    atomic_output, lock_run_directory, prepare_resume_history, rank_zero_io, save_checkpoint,
)
from navsim.planning.script.run_training_drivor_goal_nft import GROUPS, read_pools, sample_round, sum_gradients


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base-checkpoint","agent-config","pools","data-root","metric-cache","output-dir"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--expected-base-sha256",help="Optional exact E4 checkpoint identity")
    parser.add_argument("--resume-from",type=Path)
    parser.add_argument("--rounds",type=int,default=100)
    parser.add_argument("--save-rounds",type=int,nargs="+",default=[25,50,100])
    parser.add_argument("--scene-quotas",type=int,nargs=4,default=[8,24,32,64])
    parser.add_argument("--rollout-batch-size",type=int,default=2)
    parser.add_argument("--reward-workers",type=int,default=2)
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--lr",type=float,default=1.e-5)
    parser.add_argument("--pair-weight",type=float,default=.25)
    parser.add_argument("--max-grad-norm",type=float,default=1.)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args=parser.parse_args()
    if (min(args.scene_quotas)<0 or not sum(args.scene_quotas)
            or min(args.rounds,args.rollout_batch_size,*args.save_rounds)<1 or args.reward_workers<0):
        parser.error("Invalid training schedule or batch size")
    if not (math.isfinite(args.pair_weight) and args.pair_weight>=0 and
            all(math.isfinite(x) and x>0 for x in (args.lr,args.max_grad_norm))):
        parser.error("Invalid objective or optimizer settings")
    return args


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8<<20),b""):
            h.update(block)
    return h.hexdigest()


def deployment_bank(agent, index, tokens, device, seed, round_id):
    model=agent._drivor_model
    with torch.no_grad():
        features=scene_features_batch(agent,index,tokens,device)
        history=features["ego_status"]
        scene=model.encode_visual_scene(features)
        ego_token=model.encode_ego(history)
        gen=model.fm_generator
        goals=get_native_goals(gen,scene,history)
        noises=[]
        for token in tokens:
            key=f"drivor-e4-scorer-deployment-v1/{seed}/{round_id}/{token}".encode()
            generator=torch.Generator(device=device).manual_seed(int.from_bytes(hashlib.sha256(key).digest()[:8],"little"))
            noises.append(torch.randn((64,8,4),device=device,dtype=goals.dtype,generator=generator))
        _,poses=sample_fixed_goals(gen,scene,history,goals,torch.stack(noises))
    if poses.shape!=(len(tokens),64,8,3) or not torch.isfinite(poses).all():
        raise ValueError("Expected one finite eight-step deployment draw for each of 64 native goal slots")
    return scene,ego_token,goals,poses


def score_batch(agent,index,scorer,batch,device,args,round_id,global_count,counts):
    tokens,groups=zip(*batch)
    scene,ego,goals,poses=deployment_bank(agent,index,tokens,device,args.seed,round_id)
    raw=scorer.score(tokens,poses.cpu().numpy(),goals.cpu().numpy(),[None]*len(tokens),safety_only=True)
    labels={k:torch.as_tensor(np.stack([row[k] for row in raw]),device=device)
            for k in (*HEADS.values(),"safe","pdm")}
    output=agent._drivor_model.score_proposals(poses,ego,scene)
    losses=[]
    for group in dict.fromkeys(groups):
        idx=torch.as_tensor([i for i,x in enumerate(groups) if x==group],device=device)
        selected={"pdm_score":output["pdm_score"][idx],
                  "pred_logit":{k:output["pred_logit"][k][idx] for k in HEADS}}
        loss,stats=adaptation_loss(selected,{k:v[idx] for k,v in labels.items()},args.pair_weight)
        losses.append(loss)
        counts[group].update({k:float(v) for k,v in stats.items()})
    (torch.stack(losses).sum()/global_count).backward()


def group_report(counter):
    n=int(counter["scenes"])
    counts={key:int(counter[key]) for key in ("scenes","candidates","safe_candidates","all_unsafe_scenes",
                                              "selected_unsafe","selected_safe","paired_scenes","pairs")}
    return {**counts,**{k:counter[k]/n if n else None for k in (
        "component_loss","pair_loss","objective","selected_pdm","selected_ep","oracle_pdm",
        *(key+"_bce" for key in HEADS.values()))}}


def train(args):
    rank,world=int(os.getenv("RANK",0)),int(os.getenv("WORLD_SIZE",1))
    local_rank=int(os.getenv("LOCAL_RANK",0))
    device=torch.device("cuda",local_rank) if args.device=="cuda" else torch.device("cpu")
    if device.type=="cuda":
        torch.cuda.set_device(device)
    with ExitStack() as cleanup:
        if world>1:
            dist.init_process_group(backend="nccl" if device.type=="cuda" else "gloo",timeout=timedelta(hours=1))
            cleanup.callback(dist.destroy_process_group)
        torch.manual_seed(args.seed)
        if sum(args.scene_quotas)<world:
            raise ValueError("Each rank needs at least one scene per round")
        output=args.output_dir.resolve()
        if args.resume_from and args.resume_from.resolve().parent!=output:
            raise ValueError("Resume checkpoint must belong to the requested output directory")
        base=args.base_checkpoint.resolve(strict=True)
        source=torch.load(base,map_location="cpu",weights_only=False,mmap=True)
        parent=source["nft"]
        if (parent["training_scheme"]!="goal-nft-planning-rescue-v1" or parent["rescue_fork_step"]!=7
                or parent["round"]!=100 or source["global_step"]!=100):
            raise ValueError("Expected E4 planning-fork-7 round 100 as the scorer training source")
        del source
        index=load_train_index(args.data_root,args.metric_cache)
        pools=read_pools(args.pools,index,args.scene_quotas,False)
        metadata={k:str(getattr(args,k).resolve()) for k in
                  ("base_checkpoint","agent_config","pools","data_root","metric_cache")}
        identity=[None]
        with rank_zero_io(rank,world) as writer:
            if writer:
                identity[0]=dict(base_sha256=digest(base),agent_config_sha256=digest(args.agent_config),
                                 pool_sha256=digest(args.pools))
                if args.expected_base_sha256 and args.expected_base_sha256!=identity[0]["base_sha256"]:
                    raise ValueError("E4 source SHA-256 differs from the requested identity")
        if world>1:
            dist.broadcast_object_list(identity,src=0)
        metadata.update(**identity[0],training_scheme="goal-nft-e4-scorer-heads-v1",
                        trainable="scorer.pred_score.active_heads",scorer_heads=list(HEADS),native_candidates=64,
                        draws_per_goal=1,sampling_steps=8,lr=args.lr,pair_weight=args.pair_weight,
                        scene_quotas=list(args.scene_quotas),max_grad_norm=args.max_grad_norm,seed=args.seed,
                        world_size=world,rollout_batch_size=args.rollout_batch_size,split="navtrain",
                        optimizer="AdamW(weight_decay=0)",random_stream="drivor-e4-scorer-deployment-v1/seed/round/token",
                        rank_weights=RANK_WEIGHTS,parent_round=parent["round"],parent_training_scheme=parent["training_scheme"],
                        supervised_base_checkpoint=parent["base_checkpoint"],calibration="five_head_bce_equal_scene_slot",
                        pair_selection="current_selected_unsafe_vs_strictly_higher_pdm_safe_within_scene")
        agent=load_agent(args.agent_config,base,device)
        if any(float(getattr(agent._drivor_model._config,k))!=v for k,v in RANK_WEIGHTS.items()):
            raise ValueError("Stable pair rank weights disagree with the native deployment configuration")
        params=freeze_for_scorer(agent)
        heads=agent._drivor_model.scorer.pred_score
        optimizer=torch.optim.AdamW(params,lr=args.lr,weight_decay=0.)
        completed=0
        if args.resume_from:
            ckpt=torch.load(args.resume_from,map_location="cpu",weights_only=False,mmap=True)
            completed=restore_scorer_checkpoint(ckpt,agent,optimizer,metadata)
            del ckpt
        with rank_zero_io(rank,world) as writer:
            if writer:
                lock_run_directory(output,bool(args.resume_from),cleanup)
                if args.resume_from:
                    if json.loads((output/"config.json").read_text())!=metadata or args.rounds<completed:
                        raise ValueError("Resume configuration or target round differs")
                    prepare_resume_history(output,completed,completed<args.rounds)
                else:
                    with atomic_output(output/"config.json") as f:
                        f.write((json.dumps(metadata,indent=2)+"\n").encode())
                print(json.dumps({"trainable_parameters":sum(p.numel() for p in params),
                    "source":metadata["base_checkpoint"],"base_sha256":metadata["base_sha256"],"navtrain_tokens":len(index),
                    "sampling_pools":{g:len(v) for g,v in pools.items()},"next_round":completed+1}),flush=True)
        scorer=TrainingFMGoalNFTScorer(args.metric_cache,args.reward_workers)
        cleanup.callback(scorer.close)
        for round_id in range(completed+1,args.rounds+1):
            start=time.monotonic()
            selected=sample_round(pools,args.scene_quotas,args.seed,round_id)
            local=selected[rank::world]
            counts={g:Counter() for g in GROUPS}
            optimizer.zero_grad(set_to_none=True)
            for i in range(0,len(local),args.rollout_batch_size):
                score_batch(agent,index,scorer,local[i:i+args.rollout_batch_size],device,args,round_id,len(selected),counts)
            if world>1:
                sum_gradients(params,device)
            head_grad={k:math.sqrt(sum(float(p.grad.double().square().sum()) for p in heads[k].parameters())) for k in HEADS}
            before=[p.detach().clone() for p in params] if rank==0 else []
            grad=float(torch.nn.utils.clip_grad_norm_(params,args.max_grad_norm,error_if_nonfinite=True))
            optimizer.step()
            shards=[counts]
            if world>1:
                shards=[None]*world
                dist.all_gather_object(shards,counts)
            with rank_zero_io(rank,world) as writer:
                if writer:
                    combined={g:sum((c[g] for c in shards),Counter()) for g in GROUPS}
                    total=sum(combined.values(),Counter())
                    if total["scenes"]!=len(selected) or total["candidates"]!=64*len(selected):
                        raise RuntimeError("Training did not process the entire scheduled deployment bank")
                    previous=iter(before)
                    updates={k:math.sqrt(sum(float((p.detach()-next(previous)).double().square().sum())
                                              for p in heads[k].parameters())) for k in HEADS}
                    stats={**group_report(total),"groups":{g:group_report(c) for g,c in combined.items()},
                           "round":round_id,"optimizer_steps":1,"grad_norm_before_clip":grad,
                           "head_gradient_l2_before_clip":head_grad,"head_parameter_update_l2":updates,
                           "compute_seconds":time.monotonic()-start}
                    line=json.dumps(stats,allow_nan=False)
                    with (output/"rounds.jsonl").open("a") as journal:
                        journal.write(line+"\n")
                        journal.flush()
                        os.fsync(journal.fileno())
                    print(line,flush=True)
                    if round_id in args.save_rounds or round_id==args.rounds:
                        checkpoint=make_scorer_checkpoint(base,agent,optimizer,round_id,metadata)
                        save_checkpoint(output/f"round_{round_id:03d}.ckpt",checkpoint)
                        del checkpoint


if __name__=="__main__":
    train(arguments())
