"""Planning rescue preserves the native flow, and scores the actual paired branches."""
from collections import Counter
import random
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from navsim.agents.drivoR import fm_goal_planning_rescue as rescue
from navsim.agents.drivoR.fm_generator import FlowMatchingGenerator
from navsim.planning.script import run_training_drivor_goal_nft as train


@pytest.fixture
def case():
    torch.manual_seed(1483)
    fm = SimpleNamespace(hidden_dim=16, num_heads=4, n_blocks=1, dropout=0., mlp_ratio=2.,
                         inference_steps=8, train_timesteps=1000, candidate_chunk_size=64,
                         goal_layers=1, traj_loss_weight=.5, delta_mean=[2., 0.], delta_std=[1.46, .59])
    conf = SimpleNamespace(fm=fm, tf_d_model=16, proposal_num=64, num_poses=8,
                           trajectory_sampling=SimpleNamespace(interval_length=.5))
    gen = FlowMatchingGenerator(conf).eval()
    # A nontrivial flow field catches a skipped/repeated denoising step.
    with torch.no_grad():
        for p in gen.dit.parameters():
            if not torch.count_nonzero(p):
                p.uniform_(-.15, .15)
    scene, ego = torch.randn(1, 5, 16), torch.zeros(1, 11)
    ego[0, 3] = 4.
    slots = np.array([7, 31, 56])
    bank = torch.zeros(1, 64, 4)
    bank[0, slots] = torch.tensor([[15., .0, 1., 0.], [18., .7, 1., 0.], [7., -.2, 1., 0.]])
    raw = bank[:, np.repeat(slots, 4)]
    noise = torch.randn(1, 12, 8, 4)
    fails = np.full((3, 4, 3), np.inf)
    for idx, metric in enumerate([1, 0, 2]):  # one group each for DAC, NC, TTC
        fails[idx, :, metric] = [0., 1.2, 2.9, 4.]
    return SimpleNamespace(gen=gen, scene=scene, ego=ego, slots=slots, bank=bank,
                           raw=raw, noise=noise, fails=fails)


def sample(case, **kwargs):
    return rescue.sample_with_fork(case.gen, case.scene, case.ego, case.raw, case.noise, **kwargs)


@pytest.mark.parametrize(("steps", "fork_step"), [(8, 4), (8, 7), (4, 3)])
@torch.no_grad()
def test_fork_and_zero_offset_suffix_match_native_frozen_goal_sampler(case, steps, fork_step):
    c = case
    c.gen.inference_steps = steps
    recorded = []
    original = c.gen.predict_data

    def capture(x, sigma, *args, **kwargs):
        recorded.append(x.detach().clone())
        return original(x, sigma, *args, **kwargs)

    with patch.object(c.gen, "predict_data", side_effect=capture):
        native = c.gen.sample_encoded(c.scene, c.ego, c.noise, source_goals=c.raw)
    assert len(recorded) == steps
    terminal, poses, fork = sample(c, fork_step=fork_step)
    torch.testing.assert_close(fork, recorded[fork_step])
    torch.testing.assert_close(terminal, native)
    torch.testing.assert_close(poses, c.gen.decode_candidates(native, c.ego))
    with patch.object(c.gen, "predict_data", wraps=original) as predict:
        suffix = rescue.advance_suffix(c.gen, c.scene, c.ego, c.raw, fork, fork_step=fork_step)
    assert predict.call_count == steps - fork_step
    torch.testing.assert_close(suffix, native)


def straight_plans():
    xy = np.zeros((3, 4, 8, 3))
    xy[..., 0] = np.arange(1, 9) * 2.
    return xy


def directions(c, slots, plans, fails):
    return rescue.plan_directions(995, 11, "scene-a", slots, plans, fails,
                                  c.ego[0, :3].numpy(), c.gen.delta_std.numpy())


def test_balanced_prefixes_physical_axes_and_rng_independent_of_slot_order(case):
    c = case
    plans = straight_plans()
    state = torch.get_rng_state().clone()
    parents, events, vectors = directions(c, c.slots, plans, c.fails)
    assert torch.equal(torch.get_rng_state(), state)
    assert parents.shape == events.shape == (3, 6)
    assert vectors.shape == (3, 6, 8, 4) and np.isfinite(vectors).all()
    for g, row in enumerate(parents):
        # First +4 = two distinct parents, first +8 = all four, +12 adds two distinct parents.
        assert len(set(row[:2])) == 2
        assert set(row[:4]) == set(range(4))
        assert len(set(row[4:])) == 2 and len({(parent, j % 2) for j, parent in enumerate(row)}) == 6
        assert np.all(events[g] == [1, 0, 2][g])
    # Straight-path lateral DAC moves the vehicle sideways; dynamic NC/TTC shifts timing along x.
    assert np.linalg.norm(vectors[0, ..., 1], axis=-1).min() > 0.
    np.testing.assert_allclose(vectors[0, ..., 0], 0., atol=1e-6)
    assert np.linalg.norm(vectors[1:, ..., 0], axis=-1).min() > 0.
    np.testing.assert_allclose(vectors[1:, ..., 1], 0., atol=1e-6)
    # XY displacements telescope back to zero and the end tangent also remains anchored.
    np.testing.assert_allclose(vectors[..., :2].sum(axis=-2), 0., atol=2e-6)
    np.testing.assert_allclose(vectors[..., -1, :], 0., atol=2e-6)
    for returned, expected in zip(directions(c, c.slots[::-1], plans[::-1], c.fails[::-1]),
                                  (parents, events, vectors), strict=True):
        np.testing.assert_array_equal(returned[::-1], expected)


def test_multimetric_parent_uses_first_failure_with_reproducible_ties(case):
    c = case
    mixed = np.broadcast_to([[.6, 1., 1.3], [.9, .4, 2.], [2.1, 2.3, .3], [.5, .5, 1.2]],
                            (3, 4, 3)).copy()
    parents, events, _ = directions(c, c.slots, straight_plans(), mixed)
    failures = mixed[np.arange(3)[:, None], parents]
    chosen = np.take_along_axis(failures, events[..., None], axis=2).squeeze(-1)
    np.testing.assert_array_equal(chosen, failures.min(axis=-1))
    _, again, _ = directions(c, c.slots, straight_plans(), mixed)
    np.testing.assert_array_equal(again, events)


def run_branches(c, forks, ends, poses, **kwargs):
    return rescue.planning_branches(c.gen, c.scene, c.ego, c.bank, c.slots, forks.reshape(3, 4, 8, 4),
                                    ends.reshape(3, 4, 8, 4), poses.reshape(3, 4, 8, 3), c.fails,
                                    995, 11, "scene-a", **kwargs)


@pytest.mark.parametrize(("steps", "fork_step"), [(8, 4), (8, 7), (4, 3)])
@torch.no_grad()
def test_branches_use_equal_opposite_offsets_at_shared_native_states(case, steps, fork_step):
    c = case
    c.gen.inference_steps = steps
    ends, poses, forks = sample(c, fork_step=fork_step)
    reference_parents, reference_events, vectors = directions(
        c, c.slots, poses.reshape(3, 4, 8, 3).cpu().numpy(), c.fails)
    expanded_slots = c.bank[:, np.repeat(c.slots, 12)]
    state = torch.get_rng_state().clone()
    with patch.object(c.gen, "predict_data", wraps=c.gen.predict_data) as predict:
        terminals, decoded, meta = run_branches(c, forks, ends, poses, fork_step=fork_step)
    # 36 extra branches fit in one batch. Count the real DiT calls inside the production branch path.
    assert predict.call_count == steps - fork_step
    assert torch.equal(torch.get_rng_state(), state)
    for name in ("parents", "event", "zero", "duplicate_of"):
        assert np.asarray(meta[name]).shape == (3, 12)
    np.testing.assert_array_equal(meta["parents"], np.repeat(reference_parents, 2, axis=1))
    np.testing.assert_array_equal(meta["event"], np.repeat(reference_events, 2, axis=1))
    source = forks.reshape(3, 4, 8, 4)[np.arange(3)[:, None], reference_parents]
    # Use the actual scheduler sigma at injection; retaining a fixed step-4 scale would fail for step 7.
    from diffusers import FlowMatchEulerDiscreteScheduler
    scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=c.gen.train_timesteps)
    scheduler.set_timesteps(steps)
    d = torch.from_numpy(vectors).to(source) * (1. - scheduler.sigmas[fork_step])
    starts = torch.stack([source + d, source - d], dim=2).reshape(1, 36, 8, 4)
    expected = rescue.advance_suffix(c.gen, c.scene, c.ego, expanded_slots, starts, fork_step=fork_step)
    torch.testing.assert_close(terminals.reshape_as(expected), expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(decoded.reshape(1, 36, 8, 3), c.gen.decode_candidates(expected, c.ego),
                               rtol=1e-5, atol=2e-5)


@torch.no_grad()
def test_fork_timing_keeps_default_pair_lineage_and_private_rng(case):
    c = case
    torch_state, numpy_state, python_state = torch.get_rng_state(), np.random.get_state(), random.getstate()
    ends, poses, fork4 = sample(c)
    default = run_branches(c, fork4, ends, poses)
    ends4, poses4, explicit_fork4 = sample(c, fork_step=4)
    assert torch.equal(fork4, explicit_fork4)
    actual4 = run_branches(c, explicit_fork4, ends4, poses4, fork_step=4)
    ends7, poses7, fork7 = sample(c, fork_step=7)
    assert torch.equal(ends, ends7) and torch.equal(poses, poses7)
    assert not torch.equal(fork4, fork7)
    actual7 = run_branches(c, fork7, ends7, poses7, fork_step=7)
    again7 = run_branches(c, fork7, ends7, poses7, fork_step=7)
    assert not torch.equal(actual7[0], actual4[0])
    for idx in (0, 1):
        assert torch.equal(actual4[idx], default[idx])
        assert torch.equal(actual7[idx], again7[idx])
    for key in ("parents", "event"):
        for result in (actual4, actual7, again7):
            np.testing.assert_array_equal(result[2][key], default[2][key])
    assert torch.equal(torch_state, torch.get_rng_state())
    np.testing.assert_equal(numpy_state, np.random.get_state())
    assert random.getstate() == python_state


def test_invalid_fork_step_is_rejected(case):
    with pytest.raises(ValueError):
        sample(case, fork_step=6)


@torch.no_grad()
def test_zero_dynamic_directions_use_the_exact_original_unsafe_parents(case):
    c = case
    ends, poses, forks = sample(c)
    parked = poses.clone().zero_()
    c.fails[:] = np.inf
    c.fails[:, :, 2] = 1.5
    terminal, branch_plans, meta = run_branches(c, forks, ends, parked)
    parents = np.asarray(meta["parents"])
    assert parents.shape == (3, 12) and np.asarray(meta["zero"]).all()
    assert torch.equal(terminal, ends.reshape(3, 4, 8, 4)[np.arange(3)[:, None], parents])
    assert torch.equal(branch_plans, parked.reshape(3, 4, 8, 3)[np.arange(3)[:, None], parents])


@torch.no_grad()
def test_duplicate_nonzero_dynamic_branches_are_reused_without_new_independent_outcomes(case):
    c = case
    ends, _, forks = sample(c)
    moving = torch.from_numpy(straight_plans()).to(forks)
    c.fails[:] = np.inf
    c.fails[:, :, 0] = .5
    # With this early event, the rate bound clips the .50 s timing template to .25 s.
    # Both amplitudes produce the same nonzero branch for a repeated parent.
    terminals, plans, meta = run_branches(c, forks, ends, moving)
    assert not np.asarray(meta["zero"]).any()
    dup = np.asarray(meta["duplicate_of"])
    parents = np.asarray(meta["parents"])
    for g in range(len(c.slots)):
        assert (dup[g, :8] == -1).all() and (dup[g, 8:] >= 0).all()
        for i in range(8, 12):
            j = int(dup[g, i])
            assert 0 <= j < 8 and i % 2 == j % 2 and parents[g, i] == parents[g, j]
            assert torch.equal(terminals[g, i], terminals[g, j])
            assert torch.equal(plans[g, i], plans[g, j])


def labels(row_ids, is_positive):
    flag = np.asarray(is_positive, dtype=bool)
    rows = np.asarray(row_ids, dtype=np.float32)
    failure = np.full((len(rows), 3), np.inf)
    failure[~flag, 2] = .5
    return dict(safe=flag.copy(), positive=flag.copy(), negative=~flag, first_failure_s=failure,
                pdm=rows/1000, ep=rows/1300, plan_goal_error_m=rows/1100, sim_goal_error_m=rows/1700)


def test_zero_and_duplicate_scores_cannot_manufacture_new_positives():
    # Triggered slots are the second and fourth selected goal in the original scene.
    source_rows = np.array([[4, 5, 6, 7], [12, 13, 14, 15]])
    originals = labels(np.arange(16), np.zeros(16))
    parents = np.tile(np.repeat([2, 0, 1, 3, 1, 2], 2), (2, 1))
    zero = np.zeros((2, 12), dtype=bool)
    zero[0, [0, 1, 10, 11]] = True
    duplicate = np.full((2, 12), -1, dtype=int)
    duplicate[0, 8:12] = [4, 5, 0, 1]
    duplicate[1, 8:10] = [4, 5]
    events = np.tile(np.repeat([2, 0, 1, 2, 1, 2], 2), (2, 1))
    meta = dict(parents=parents, event=events, zero=zero, duplicate_of=duplicate)
    positive = np.zeros(24, dtype=bool)
    # Deliberately mislabeled as safe: nulls, and duplicates whose canonical observation failed.
    positive[[0, 1, 8, 9, 10, 11, 20, 21]] = True
    # Only one genuine success, for an independent nonzero direction in goal 1.
    positive[12+4] = True
    extra = labels(np.arange(24) + 101, positive)
    initial_scores = {key: values.copy() for key, values in extra.items()}
    counts = Counter()
    train.restore_planning_labels(extra, originals, source_rows, meta, counts)
    assert np.flatnonzero(extra["positive"]).tolist() == [12+4, 12+8]
    assert counts[("planning", "zero_draws")] == 4
    assert counts[("planning", "duplicate_draws")] == 6
    assert counts[("planning", "unique_nonzero_draws")] == 16
    assert counts[("planning", "unique_positive_draws")] == 1
    assert [counts[("planning", event, "recovered_goals")] for event in ("NC", "DAC", "TTC")] == [0, 1, 0]
    for g in range(2):
        for j in range(12):
            if zero[g, j]:
                src, row = originals, source_rows[g, parents[g, j]]
            elif duplicate[g, j] >= 0:
                src, row = initial_scores, g*12 + duplicate[g, j]
            else:
                src, row = initial_scores, g*12 + j
            for key in extra:
                np.testing.assert_array_equal(extra[key][g*12+j], src[key][row])
    # Only goal 1 recovered; its genuine first success is at +8 and is just replayed at +12.
    stats = Counter()
    train.record_rescue(np.repeat([5, 24], 4), labels(np.arange(8), np.zeros(8)),
                        np.repeat([5, 24], 12), extra, stats)
    assert [stats[("rescue", k, "goals")] for k in (4, 8, 12)] == [0, 1, 1]


def test_parent_plan_distances_include_all_draws_including_zero_displacement():
    # Each event has eight allocated branches across two triggered goals, with just one nonzero branch.
    times = .5 * np.arange(1, 9)
    original = np.zeros((16, 8, 3), dtype=np.float64)
    original[:, :, 0] = np.arange(16)[:, None] * times
    parent_rows = np.array([[4, 5, 6, 7], [12, 13, 14, 15]])
    parents = np.tile(np.repeat([0, 1, 2, 3, 1, 2], 2), (2, 1))
    parent_kind = np.array([0, 1, 2, 0])
    events = parent_kind[parents]
    after = original[parent_rows[np.arange(2)[:, None], parents].ravel()].copy()
    failed = np.full((16, 3), np.inf)
    for rows in parent_rows:
        failed[rows, parent_kind] = [.25, 2., 3.75, .25]
    for idx, multiplier in zip([0, 12+2, 12+4], [1., 2., 3.], strict=True):
        after[idx, :, 1] += multiplier * times
    # The yaw channel must never enter the XY distance.
    after[:, :, 2] += .4
    counts = Counter()
    train.record_planning_displacement(after, original, parent_rows, failed,
                                       {"parents": parents, "event": events}, counts)
    report = train.report(counts, 32, 12, .1, "planning")["planning_events"]["by_parent_first_failure"]
    for event, multiplier, event_knot in (("NC", 1., .5), ("DAC", 2., 2.), ("TTC", 3., 3.5)):
        assert counts[("planning", event, "distance_draws")] == report[event]["distance_draws"] == 8
        # At .25 the first future knot is selected; at 3.75 the two knots tie and 3.5 wins.
        for summed, mean, value in (("ade_sum_m", "mean_ade_to_parent_m", 2.25),
                                    ("fde_sum_m", "mean_fde_to_parent_m", 4.),
                                    ("event_xy_sum_m", "mean_event_xy_to_parent_m", event_knot)):
            assert counts[("planning", event, summed)] == pytest.approx(multiplier * value)
            assert report[event][mean] == pytest.approx(multiplier * value / 8)
