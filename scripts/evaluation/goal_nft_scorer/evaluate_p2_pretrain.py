"""Evaluate one supervised P2 last checkpoint on raw official navtest v1 inputs."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re


def last_checkpoint(root):
    import torch
    files = [p for p in root.glob('lightning_logs/version_*/checkpoints/last*.ckpt')
             if re.fullmatch(r'last(?:-v\d+)?\.ckpt', p.name)]
    if not files:
        raise FileNotFoundError(f'No last checkpoint in {root}')
    def order(p):
        metadata = torch.load(p, mmap=True, map_location='cpu', weights_only=False)
        return metadata['epoch'], metadata['global_step'], p.stat().st_mtime_ns
    return max(files, key=order).resolve()


def load_model(args, device):
    import torch
    import yaml
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    with args.config.open() as f:
        config = yaml.load(f, Loader=yaml.CSafeLoader)
    agent_config = OmegaConf.create({k:config[k] for k in ('agent','trainer','dataloader')})
    cfg = agent_config.agent.config
    if not (cfg.fm.p2_multigoal and cfg.fm.inference_steps == 4 and cfg.fm.traj_loss_weight == 1
            and cfg.refiner_num_heads == 8 and agent_config.agent.scheduler_args.dataset_size == 103288):
        raise ValueError('Saved config does not describe P2')
    # The scorer state is part of the Lightning model. A P2 run also has a newly trained encoder.
    agent_config.agent.checkpoint_path = str(args.checkpoint)
    agent = instantiate(agent_config.agent)
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=False, mmap=True)
    expected_epoch = 0 if args.smoke else 24
    if ck['epoch'] != expected_epoch or ck['global_step'] <= 0:
        raise ValueError(f'Expected epoch {expected_epoch} in {args.checkpoint}; got {ck["epoch"]}')
    prefix = 'agent.'
    if not all(k.startswith(prefix) for k in ck['state_dict']):
        raise ValueError('Invalid Lightning checkpoint keys')
    agent.load_state_dict({k[len(prefix):]:v for k,v in ck['state_dict'].items()}, strict=True)
    agent.requires_grad_(False).eval().to(device)
    model = agent._drivor_model
    mh = [m for m in model.scorer_attention.modules() if isinstance(m,torch.nn.MultiheadAttention)]
    if len(mh) != 8 or any(m.num_heads != 8 for m in mh):
        raise ValueError('Expected four layers of eight-head scorer self- and cross-attention')
    return agent, ck['epoch'], ck['global_step']


def references(exp_root):
    from evaluate_scorer import digest
    from navsim.planning.script.summarize_goal_nft_navtest_deployment import read_csv_index
    base = exp_root/'ke/fm_goal_nft_A_short050_navveto_round100_20261125_153213_756523/navtest_v1_paired/deployment64/round_000_per_scene.csv'
    e10 = exp_root/'ke/e10_uniform4_navtest_20261129/per_scene.csv'
    for p,expected in ((base,'bc8dbc50385aa5b8820cd9972b736b00e0933a1dfe3de3bfb5c044f427ee2c3a'),
                       (e10,'cb167053f81666e44de7675e02c4d0877085b7acefd00fbb7649afc8e3d7cdfe')):
        if digest(p) != expected:
            raise ValueError(f'Historical navtest reference changed: {p}')
    return read_csv_index(base), read_csv_index(e10)


def evaluate(args):
    import numpy as np
    import torch
    import yaml
    from evaluate_scorer import array_digest, digest, read, select
    from navsim.agents.drivoR.fm_nft_runtime import scene_features_batch
    from navsim.agents.drivoR.fm_goal_training_scorer import TrainingFMGoalNFTScorer
    from navsim.planning.script import evaluate_drivor_goal_nft_fixed as native
    from navsim.planning.script.cache_goal_nft_navtest_features import data_index

    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    if world != 4:
        raise ValueError('Four ranks are required for pairing to the archived evaluation')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    args.verified = native.RUN/'goal_navtest_workflow/baseline_verified.json'
    cert = read(args.verified)
    capture = native.capture_index(cert)
    locations, raw_hash = data_index(args, cert)
    baseline, e10 = references(args.exp_root)
    if len(capture) != 12146 or not (capture.keys() == locations.keys() == baseline.keys() == e10.keys()):
        raise ValueError('Scene sets differ from the official 12,146-scene navtest split')
    test_logs = {p.log_path.stem for p in locations.values()}
    train_spec = Path(os.environ['NAVSIM_DEVKIT_ROOT'])/'navsim/planning/script/config/common/train_test_split/scene_filter/navtrain.yaml'
    with train_spec.open() as f:
        navtrain = yaml.load(f,Loader=yaml.CSafeLoader)
    if len(test_logs) != 136 or test_logs.intersection(navtrain['log_names']) or capture.keys() & set(navtrain['tokens']):
        raise ValueError('Official navtest logs or tokens overlap navtrain')
    with torch.inference_mode():
        agent, epoch, step = load_model(args,device)
        model = agent._drivor_model
        gen = model.fm_generator
        out = args.out
        (out/'scenes').mkdir(parents=True,exist_ok=True)
        batches = native.assigned_batches(capture, sorted(capture), rank, world, 4)
        if args.smoke:
            batches = batches[:1]
        metric = args.data_root/'metric_cache/metric_cache_navtest'
        identity = native.run_manifest(out/'manifest.json',dict(schema='p2-supervised-navtest-v1', smoke=args.smoke,
            cohort='official_navtest_v1', checkpoint=str(args.checkpoint), checkpoint_sha256=digest(args.checkpoint),
            config_sha256=digest(args.config), epoch=epoch, global_step=step, capture_sha256=digest(args.verified),
            scorer='embedded_supervised_weights', features='new_P2_encoder_on_raw_navtest_sensors',
            candidates=64, steps=4, sampler='native', metric_cache=str(metric), raw_index_sha256=raw_hash,
            tokens_sha256=hashlib.sha256('\n'.join(sorted(capture)).encode()).hexdigest(),
            evaluator_sha256=digest(__file__)))
        scorer = TrainingFMGoalNFTScorer(metric,num_workers=3)
        try:
            for i,batch in enumerate(batches):
                if all((out/'scenes'/f'{t}.npz').is_file() for t in batch):
                    continue
                noise = []
                for t in batch:
                    path, row = capture[t]
                    cap = native.capture_arrays(path)
                    v = cap['noise'][row]
                    if cap['tokens'][row] != t or array_digest(v) != e10[t]['noise_sha256']:
                        raise ValueError(f'Archived per-slot noise mismatch for {t}')
                    noise.append(v)
                features = scene_features_batch(agent,locations,batch,device)
                scene = model.encode_visual_scene(features)
                history = features['ego_status']
                goals = native.get_native_goals(gen,scene,history[:,-1])
                _,poses = native.sample_fixed_goals(gen,scene,history[:,-1],goals,torch.from_numpy(np.stack(noise)).to(device))
                if poses.shape != (len(batch),64,8,3) or not poses.isfinite().all() or not goals.isfinite().all():
                    raise ValueError('Invalid P2 native goal or trajectories')
                ranks,slots,_ = select(model,poses,scene,history)
                plans, goal = poses.cpu().numpy(), goals.cpu().numpy()
                labels = scorer.score(batch,plans,goal,[None]*len(batch),safety_only=True)
                for j,t in enumerate(batch):
                    metrics = {k:labels[j][k] for k in ('pdm','ep','nc','dac','ttc','comfort')}
                    if any(np.shape(v)!=(64,) or not np.isfinite(v).all() or np.any((v<0)|(v>1.000001)) for v in metrics.values()):
                        raise ValueError(f'Invalid navtest labels for {t}')
                    row = dict(token=t, identity=identity, noise_sha256=e10[t]['noise_sha256'],
                        plans=plans[j],goals=goal[j],ranks=ranks[j],slot=slots[j],**metrics)
                    native.atomic(out/'scenes'/f'{t}.npz',lambda f,v=row:np.savez_compressed(f,**v))
                if i==0 or (i+1)%50==0 or i+1==len(batches):
                    print(f'P2 navtest rank={rank} batches={i+1}/{len(batches)}',flush=True)
        finally:
            scorer.close()


def summarize(args):
    import numpy as np
    from evaluate_scorer import digest, read
    from summarize_scorer import bucket,from_slot,put,stats
    from navsim.planning.script.summarize_goal_nft_navtest_deployment import METRICS
    base,e10 = references(args.exp_root)
    manifest = read(args.out/'manifest.json')
    identity = digest(args.out/'manifest.json')
    tokens = sorted(p.stem for p in (args.out/'scenes').glob('*.npz'))
    if args.smoke:
        if not 1<=len(tokens)<=16 or not set(tokens)<=base.keys():
            raise ValueError('Invalid smoke cohort')
    elif len(tokens)!=12146 or set(tokens)!=base.keys():
        raise ValueError('Missing or extra scenes in official navtest')
    if manifest['smoke'] != args.smoke or digest(args.checkpoint)!=manifest['checkpoint_sha256']:
        raise ValueError('Evaluation manifest mismatch')
    values=np.zeros((4,len(tokens),len(METRICS)))
    logs=[]
    safe_counts=[]
    names=('p2','fm_goal_native8','e10_native8','e10_uniform4')
    temp=args.out/'per_scene.csv.tmp'
    with temp.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['token','log','baseline_num_safe','noise_sha256','p2_slot',*[f'{n}_{m}' for n in names for m in METRICS]])
        for i,t in enumerate(tokens):
            with np.load(args.out/'scenes'/f'{t}.npz',allow_pickle=False) as z:
                if str(z['token'])!=t or str(z['identity'])!=identity or str(z['noise_sha256'])!=e10[t]['noise_sha256']:
                    raise ValueError(f'Invalid scene provenance {t}')
                b,e=base[t],e10[t]
                if b['log']!=e['log'] or int(b['baseline_num_safe'])!=int(e['baseline_num_safe']):
                    raise ValueError(f'Historical difficulty disagreement {t}')
                logs.append(b['log'])
                safe_counts.append(int(b['baseline_num_safe']))
                slot=int(z['slot'])
                if slot!=int(z['ranks'].argmax()):
                    raise ValueError(f'Incorrect deployed slot for {t}')
                safe=(z['nc']==1)&(z['dac']==1)&(z['ttc']==1)
                values[0,i]=from_slot(z,safe,slot)
                values[1,i]=[float(b[m]) for m in METRICS]
                for j,prefix in ((2,'native8_'),(3,'uniform4_')):
                    values[j,i]=[float(e[prefix+m]) for m in METRICS]
                writer.writerow([t,b['log'],safe_counts[-1],e['noise_sha256'],slot,*values[:,i].ravel()])
    os.replace(temp,args.out/'per_scene.csv')
    logs=np.array(logs)
    buckets=np.array([bucket(n) for n in safe_counts])
    groups={}
    for j,name in enumerate(('all','0','1-4','5-16','17-64')):
        mask=np.ones(len(tokens),dtype=bool) if name=='all' else buckets==name
        if not mask.any():
            continue
        groups[name]={names[a]:stats(values[0,mask],values[a,mask],logs[mask],args,j) for a in (1,2,3)}
    summary=dict(scenes=len(tokens), logs=len(set(logs)), units='0–100', smoke=args.smoke,
                 comparisons='paired P2 minus named historical model', groups=groups,
                 bootstrap_logs=args.bootstrap, per_scene_sha256=digest(args.out/'per_scene.csv'), manifest=manifest)
    put(args.out/'summary.json',(json.dumps(summary,indent=2,allow_nan=False)+'\n').encode())
    print(json.dumps(groups['all']['fm_goal_native8']['candidate'],indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--last-in',type=Path)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--config',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--data-root',type=Path)
    p.add_argument('--exp-root',type=Path,default=Path(os.environ.get('NAVSIM_EXP_ROOT','/mnt/workspace/roa7sgh/DrivoR/exp')))
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--summarize',action='store_true')
    p.add_argument('--seed',type=int,default=20261125)
    p.add_argument('--bootstrap',type=int,default=1000)
    args=p.parse_args()
    if args.last_in:
        print(last_checkpoint(args.last_in))
    elif not all((args.checkpoint,args.config,args.out,args.data_root)):
        p.error('--checkpoint, --config, --out and --data-root are required')
    elif args.summarize:
        summarize(args)
    else:
        evaluate(args)
