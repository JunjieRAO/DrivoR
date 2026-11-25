"""Real navtrain serial/parallel scoring parity. Requires the original goal checkpoint and navtrain data."""
from collections import defaultdict
import json
import os
from pathlib import Path
from threading import Barrier

import numpy as np
import pytest
import torch

from navsim.agents.drivoR.fm_goal_nft_model import get_native_goals, sample_fixed_goals
from navsim.agents.drivoR.fm_goal_nft_scoring import FMGoalNFTScorer
from navsim.agents.drivoR.fm_goal_training_scorer import TrainingFMGoalNFTScorer
from navsim.agents.drivoR.fm_nft_runtime import load_agent, load_train_index, scene_inputs
from navsim.planning.script.run_training_drivor_goal_nft import read_pools, sample_round


def assert_scores_equal(expected, actual, maxima, prefix=""):
    assert expected.keys() == actual.keys()
    for key, a in expected.items():
        b, name = actual[key], prefix + key
        if isinstance(a, dict):
            assert_scores_equal(a, b, maxima, name+".")
            continue
        a, b = np.asarray(a), np.asarray(b)
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b, err_msg=name)
        finite = np.isfinite(a)
        if finite.any():
            drift = float(np.abs(a[finite].astype(float)-b[finite].astype(float)).max())
            maxima[name] = max(maxima[name], drift)


@torch.inference_mode()
def test_real_navtrain_metric_cache_thread_parity():
    data = Path(os.environ.get("OPENSCENE_DATA_ROOT", "/mnt/workspace/hru4sgh/NAVSIM/dataset"))
    root = Path(os.environ.get("NAVSIM_EXP_ROOT", "/mnt/workspace/roa7sgh/DrivoR/exp"))
    src = root / "ke/training_drivoR_FM_Goal_Nav1_25epochs/11.23_13.45"
    ckpt = src / "lightning_logs/version_0/checkpoints/last.ckpt"
    pool_table = src / "nft_a_navtrain_pools_v1/pools.csv"
    cache = data / "metric_cache/metric_cache_navtrain"
    if not (ckpt.is_file() and pool_table.is_file() and cache.is_dir()):
        pytest.skip("Requires the trained native goal checkpoint, frozen navtrain pool, and v1 metrics")
    device = torch.device("cpu")
    index = load_train_index(data, cache)
    quotas = (8, 24, 32, 64)
    shard = sample_round(read_pools(pool_table, index, quotas, False), quotas, 0, 36)[2::4]
    # Select representatives of differing difficulties from the actual round-36/rank-2 scene list.
    selected = list(dict((g, token) for token, g in reversed(shard)).values())
    assert len(selected) >= 3
    tokens = selected[:3]
    agent = load_agent(src / "code/hydra/config.yaml", ckpt, device)
    model = agent._drivor_model.fm_generator
    goals, commands, trajectories = {}, {}, {}
    slots = np.repeat(np.arange(0, 64, 4), 12)
    cuts = (slice(0,128), slice(128,None))
    # A deterministic set of new baseline trajectories, not a replay of round 36 model weights or rollout RNG.
    rng = torch.Generator(device=device).manual_seed(4800146)
    for token in tokens:
        scene, ego = scene_inputs(agent, index, [token], device)
        bank = get_native_goals(model, scene, ego)
        goals[token] = bank[0].numpy()
        commands[token] = ego[0, -4:].numpy()
        plans = []
        for block in np.array_split(slots, 3):
            noise = torch.randn(1, len(block), 8, 4, generator=rng)
            _, poses = sample_fixed_goals(model, scene, ego, bank[:, block], noise)
            plans.append(poses[0].numpy())
        trajectories[token] = np.concatenate(plans)
    del agent, model
    serial = FMGoalNFTScorer(cache, num_workers=0)
    parallel = TrainingFMGoalNFTScorer(cache, num_workers=2)
    maxima = defaultdict(float)
    try:
        # Synchronize two actual workers and verify they own distinct deserialized maps and polygons.
        barrier = Barrier(2, timeout=60)
        def lookup_identity():
            m = parallel.load_cache(tokens[0])
            barrier.wait()
            return id(m), id(m.drivable_area_map), id(m.drivable_area_map._geometries[0])
        jobs = [parallel.pool.submit(lookup_identity) for _ in range(2)]
        left, right = [j.result(timeout=120) for j in jobs]
        assert all(x != y for x, y in zip(left, right, strict=True))
        fields = [(tok,c) for tok in tokens for c in range(2)]
        def run_score(engine, order):
            return engine.score([tok for tok,_ in order], [trajectories[tok][cuts[c]] for tok,c in order],
                                [goals[tok] for tok,_ in order], [slots[cuts[c]] for _,c in order])
        def screen(engine, order):
            return engine.screen(order, [goals[t] for t in order], [commands[t] for t in order])
        truth = dict(zip(fields, run_score(serial, fields), strict=True))
        screen_truth = dict(zip(tokens, screen(serial, tokens), strict=True))
        # Pair a token's 128/64 blocks consecutively, then interleave three tokens.
        for n in range(4):
            order = fields if n % 2 == 0 else [fields[i] for i in (5, 0, 2, 1, 4, 3)]
            torder = [tok for tok,_ in order]
            for token, value in zip(torder, screen(parallel, torder), strict=True):
                assert_scores_equal(screen_truth[token], value, maxima, "screen.")
            for job, value in zip(order, run_score(parallel, order), strict=True):
                assert_scores_equal(truth[job], value, maxima)
        counts = {key: int(sum(np.count_nonzero(v[key]) for v in truth.values())) for key in ("positive","negative","safe")}
        assert counts["positive"] and counts["negative"]
        fails = {key: int(sum(np.count_nonzero(v[key] != 1) for v in truth.values())) for key in ("nc","dac","ttc")}
        print("NAVTRAIN_PARITY", json.dumps(dict(tokens=tokens, trajectories=len(slots)*len(tokens),
              parallel_score_rows=4*len(slots)*len(tokens), screen_calls=24, labels=counts, failures=fails,
              maximum_absolute_difference=dict(maxima), matching_nan_inf=True), sort_keys=True), flush=True)
    finally:
        serial.close()
        parallel.close()
