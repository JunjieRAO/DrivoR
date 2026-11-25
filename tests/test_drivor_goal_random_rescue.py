"""Matched-magnitude random directions for the single remaining native Euler update."""
from collections import Counter
import random
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from diffusers import FlowMatchEulerDiscreteScheduler

from navsim.agents.drivoR import fm_goal_planning_rescue as rescue
from navsim.agents.drivoR.fm_generator import FlowMatchingGenerator
from navsim.planning.script import run_training_drivor_goal_nft as train


TIME = .5 * np.arange(1, 9)
STD = np.array([1.46, .59])
ORIGIN = np.array([1., -2., .35])


def physical_plan():
    # Deliberate yaw/track slip tests that the heading *change* follows the altered curve.
    return np.column_stack((ORIGIN[0] + 4. * TIME, ORIGIN[1] + .1 * TIME**2,
                            ORIGIN[2] + .04 * TIME))


@pytest.mark.parametrize("event", [0., 1.75, 4.])
def test_random_physical_displacement_stays_in_window_and_yaw_follows_perturbed_path(event):
    plan = physical_plan()
    rng = np.random.default_rng(434)
    v = rescue.random_direction(plan, ORIGIN, STD, event, rng)
    assert v.shape == (8, 4) and np.isfinite(v).all()
    physical = np.cumsum(v[:, :2] * STD, axis=0)
    peak = np.clip(event, .5, 3.)
    left, right = max(0., peak - 1.5), min(3.5, peak + 1.5)
    np.testing.assert_allclose(physical[(TIME <= left) | (TIME >= right)], 0., atol=2e-6)
    assert (np.linalg.norm(physical, axis=-1) > 1e-6).sum() >= 2
    within = (TIME > left) & (TIME < right)
    if within.sum() > 3:
        # Scrambled knots would no longer fit the smooth first harmonic under a quintic event envelope.
        t = TIME[within]
        u = np.where(t <= peak, (t-left)/(peak-left), (right-t)/(right-peak))
        bump = 10*u**3 - 15*u**4 + 6*u**5
        phase = 2*np.pi*t/4.
        basis = bump[:, None] * np.column_stack((np.ones(len(t)), np.cos(phase), np.sin(phase)))
        harmonics = np.linalg.lstsq(basis, physical[within], rcond=None)[0]
        np.testing.assert_allclose(basis @ harmonics, physical[within], atol=2e-6)
    np.testing.assert_allclose(physical[-2:], 0., atol=2e-6)
    np.testing.assert_allclose(v[-1, 2:], 0., atol=2e-6)
    path = np.vstack((ORIGIN[:2], plan[:, :2]))
    disp = np.vstack((np.zeros(2), physical))
    before = path[2:] - path[:-2]
    heads = []
    for sign in (1., -1.):
        changed = path + sign * disp
        tangent = changed[2:] - changed[:-2]
        cross = before[:, 0]*tangent[:, 1] - before[:, 1]*tangent[:, 0]
        dot = (before*tangent).sum(-1)
        delta = np.where((np.linalg.norm(before, axis=1) > .05) & (np.linalg.norm(tangent, axis=1) > .05),
                         np.arctan2(cross, dot), 0.)
        yaw = plan[:, 2] + np.r_[delta, 0.]
        heads.append(np.column_stack((np.cos(yaw), np.sin(yaw))))
    np.testing.assert_allclose(v[:, 2:], .5*(heads[0] - heads[1]), rtol=2e-5, atol=2e-6)
    np.testing.assert_array_equal(rescue.random_direction(plan, ORIGIN, STD, event, np.random.default_rng(434)), v)


def test_no_spurious_rotation_when_original_path_has_no_valid_tangent():
    parked = np.tile(ORIGIN, (8, 1))
    direction = rescue.random_direction(parked, ORIGIN, STD, 2., np.random.default_rng(184))
    assert np.linalg.norm(direction[:, :2]) > 0.
    np.testing.assert_array_equal(direction[:, 2:], np.zeros((8, 2)))


def test_random_directions_match_each_planning_pair_norm_first_failure_and_rng():
    slots = np.array([62, 7, 34])
    plans = np.broadcast_to(physical_plan(), (3, 4, 8, 3)).copy()
    # A parked parent's NC/TTC timing template cannot supply any shift.
    plans[2] = ORIGIN
    first = np.array([[[0., 0., 2.], [1.2, .4, .4], [1.8, 1.8, 1.8], [3.9, 4., 3.9]],
                      [[2., 1., 2.], [.5, .5, .7], [3., 2., 1.], [4., 4., 4.]],
                      [[.5, 1., 2.], [1.5, 3., 1.2], [2.5, 3.5, 2.5], [4., np.inf, 4.]]])
    torch_state, numpy_state, py_state = torch.get_rng_state(), np.random.get_state(), random.getstate()
    def run(strategy, take=slice(None), **changes):
        cfg = dict(seed=912, round_id=19, token="fixed-scene")
        return rescue.plan_directions(**(cfg | changes), slots=slots[take], poses=plans[take],
                                      first_failure=first[take], origin=ORIGIN, std=STD, strategy=strategy)
    pa, ea, guided = run("planning")
    pb, eb, randomized = run("random")
    np.testing.assert_array_equal(pa, pb)
    np.testing.assert_array_equal(ea, eb)
    failures = first[np.arange(len(slots))[:, None], pa]
    np.testing.assert_array_equal(np.take_along_axis(failures, ea[..., None], axis=2)[..., 0], failures.min(axis=2))
    norm = lambda d: np.linalg.norm(d.reshape(3, 6, 32), axis=-1)
    ref_norm = norm(guided)
    np.testing.assert_allclose(norm(randomized), ref_norm, rtol=2e-6, atol=1e-7)
    assert (ref_norm[:2] > 0).all() and np.all(ref_norm[2] == 0)
    assert np.count_nonzero(randomized[2]) == 0
    for row in pa:
        assert set(row[:4]) == set(range(4)) and len({(j % 2, draw) for j, draw in enumerate(row)}) == 6
    # Exclude a direction differing only by sign, which would give the very same +/- pair.
    cos = (guided[:2]*randomized[:2]).sum((-2,-1)) / ref_norm[:2]**2
    assert np.abs(cos).max() < .99999
    for original, reverse in zip((pb, eb, randomized), run("random", slice(None, None, -1)), strict=True):
        np.testing.assert_array_equal(original, reverse[::-1])
    for original, again in zip((pb, eb, randomized), run("random"), strict=True):
        np.testing.assert_array_equal(original, again)
    assert torch.equal(torch_state, torch.get_rng_state())
    np.testing.assert_equal(numpy_state, np.random.get_state())
    assert py_state == random.getstate()


@torch.inference_mode()
def test_fork7_random_branch_inputs_are_matched_opposites_and_nulls_reuse_the_true_parent():
    torch.manual_seed(44)
    fm = SimpleNamespace(hidden_dim=16, num_heads=4, n_blocks=1, dropout=0., mlp_ratio=2.,
                         inference_steps=8, train_timesteps=1000, candidate_chunk_size=64,
                         goal_layers=1, traj_loss_weight=.5, delta_mean=[2., 0.], delta_std=STD)
    gen = FlowMatchingGenerator(SimpleNamespace(fm=fm, tf_d_model=16, proposal_num=64, num_poses=8,
                                trajectory_sampling=SimpleNamespace(interval_length=.5))).eval()
    for p in gen.dit.parameters():
        if not torch.count_nonzero(p):
            p.uniform_(-.11, .11)
    scene, ego = torch.randn(1, 4, 16), torch.zeros(1, 11)
    ego[0, 3] = 4.
    slots = np.array([2, 29, 58])
    bank = torch.zeros(1, 64, 4)
    bank[0, slots] = torch.tensor([[12., 0., 1., 0.], [9., 2., .9, .1], [0., 0., 1., 0.]])
    raw = bank[:, np.repeat(slots, 4)]
    noise = torch.randn(1, 12, 8, 4)
    native = gen.sample_encoded(scene, ego, noise, source_goals=raw)
    ends, poses, forks = rescue.sample_with_fork(gen, scene, ego, raw, noise, fork_step=7)
    torch.testing.assert_close(ends, native)
    torch.testing.assert_close(rescue.advance_suffix(gen, scene, ego, raw, forks, fork_step=7), native)
    forks = forks.reshape(3, 4, 8, 4)
    ends = ends.reshape_as(forks)
    poses = poses.reshape(3, 4, 8, 3)
    poses[2].zero_()  # zero-magnitude dynamic seed for the last goal
    fails = np.full((3, 4, 3), np.inf)
    for i, metric in enumerate((1, 0, 2)):
        fails[i, :, metric] = [0., 1.4, 2.4, 4.]
    fails[1, :, 0] = .5   # E4 rate bound clips both timing levels to the same nonzero offset.
    scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=gen.train_timesteps)
    scheduler.set_timesteps(8)
    previous = torch.get_rng_state()
    cfg = dict(seed=337, round_id=16, token="branch", fork_step=7)
    results = {}
    for kind in ("planning", "random"):
        with patch.object(gen, "predict_data", wraps=gen.predict_data) as predict:
            terminal, physical, meta = rescue.planning_branches(gen, scene, ego, bank, slots, forks, ends, poses,
                                                              fails, **cfg, strategy=kind)
        assert predict.call_count == 1
        starts = predict.call_args.args[0].reshape(3, 6, 2, 8, 4)
        parents, events, vectors = rescue.plan_directions(337, 16, "branch", slots, poses.numpy(), fails,
                                            ego[0, :3].numpy(), STD, strategy=kind)
        center = forks[np.arange(3)[:, None], parents]
        desired = torch.as_tensor(vectors).to(center) * (1. - scheduler.sigmas[7])
        torch.testing.assert_close(starts[:, :, 0], center + desired)
        torch.testing.assert_close(starts[:, :, 1], center - desired)
        torch.testing.assert_close(starts.mean(dim=2), center)
        np.testing.assert_array_equal(meta["parents"], np.repeat(parents, 2, axis=1))
        np.testing.assert_array_equal(meta["event"], np.repeat(events, 2, axis=1))
        np.testing.assert_array_equal(meta["zero"][2], np.ones(12, dtype=bool))
        assert torch.equal(terminal[2], ends[2, meta["parents"][2]])
        assert torch.equal(physical[2], poses[2, meta["parents"][2]])
        assert np.all(meta["duplicate_of"][2, 1::2] >= 0)
        results[kind] = (terminal, meta, desired)
    guided, trial = results["planning"], results["random"]
    for key in ("parents", "event", "zero"):
        np.testing.assert_array_equal(guided[1][key], trial[1][key])
    torch.testing.assert_close(guided[2].flatten(-2).norm(dim=-1), trial[2].flatten(-2).norm(dim=-1))
    assert np.count_nonzero(guided[1]["duplicate_of"][1] >= 0) == 4
    assert np.count_nonzero(trial[1]["duplicate_of"][1] >= 0) == 0
    scale = float(1. - scheduler.sigmas[7])
    template_a = guided[2].double().reshape(3, 6, 32).numpy() / scale
    template_b = trial[2].double().reshape(3, 6, 32).numpy() / scale
    na, nb = np.linalg.norm(template_a, axis=-1), np.linalg.norm(template_b, axis=-1)
    cosine = np.divide((template_a * template_b).sum(-1), na*nb, out=np.zeros_like(na), where=na*nb>0)
    for key, expected in (("reference_l2", na), ("random_l2", nb), ("direction_cosine", cosine)):
        assert trial[1][key].shape == (3, 6)
        np.testing.assert_allclose(trial[1][key], expected, rtol=2e-6, atol=1e-7)
    stats = Counter()
    extra = {k: np.zeros(36, dtype=bool) for k in ("safe", "positive")}
    initial = {k: np.zeros(12, dtype=bool) for k in extra}
    train.restore_planning_labels(extra, initial, np.arange(12).reshape(3, 4), trial[1], stats)
    audit = train.report(stats, 32, 12, .1, "random")["random_direction_audit"]
    assert audit["pairs"] == 18 and audit["nonzero_pairs"] == 12
    assert audit["mean_abs_cosine"] == pytest.approx(np.abs(cosine[na>0]).mean(), abs=1e-7)
    assert audit["mean_cosine"] == pytest.approx(cosine[na>0].mean(), abs=1e-7)
    assert audit["mean_relative_norm_error"] < 1e-6
    assert not torch.equal(guided[0][:2], trial[0][:2])
    assert torch.equal(previous, torch.get_rng_state())
