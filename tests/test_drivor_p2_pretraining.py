from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from navsim.agents.drivoR.fm_generator import FlowMatchingGenerator
from navsim.agents.drivoR.fm_goal_multilabel import match_pretraining_goals


def generator():
    fm = SimpleNamespace(hidden_dim=16, num_heads=4, n_blocks=1, dropout=0.0, mlp_ratio=2,
                         inference_steps=4, train_timesteps=2000, candidate_chunk_size=0,
                         traj_loss_weight=1, delta_mean=(0., 0.), delta_std=(1., 1.))
    return FlowMatchingGenerator(SimpleNamespace(fm=fm, proposal_num=3, num_poses=8, tf_d_model=16,
                                                 trajectory_sampling=SimpleNamespace(interval_length=.5)))


def poses(xs):
    x = torch.as_tensor(xs, dtype=torch.float32)
    return torch.stack((x, torch.zeros_like(x), torch.ones_like(x), torch.zeros_like(x)), dim=-1)


def test_expert_slot_follows_joint_assignment_and_empty_sources_are_ignored():
    pred = poses([[0, 3, 8], [0, 3, 8], [0, 3, 8]]).requires_grad_()
    valid = torch.tensor([[True, True, True], [False, False, True], [False, False, False]])
    target = poses([[.4, 0, 8], [0, 0, 6], [0, 0, 0]])
    target[~valid] = torch.nan
    slots, loss = match_pretraining_goals(pred, target, valid, torch.tensor([[1., 0.]]).expand(3, -1))
    # The expert is nearer query 0, but query 0 best matches the slow label.
    assert slots.tolist() == [[1, 0, 2], [-1, -1, 2], [-1, -1, -1]]
    assert loss.detach().tolist() == pytest.approx([2.6 / 6, 1., 0.])
    loss.sum().backward()
    assert pred.grad[0, 1, 0].item() == pytest.approx(1 / 6)
    assert torch.count_nonzero(pred.grad[1, :2]) == 0 and torch.count_nonzero(pred.grad[2]) == 0


def test_only_complete_expert_trajectory_uses_its_detached_predicted_slot():
    model = generator()
    pred = poses([[0, 3, 8]] * 3).requires_grad_()
    target = {"p2_goal_poses": poses([[.4, 0, 8], [7, 0, 0], [0, 0, 6]]),
              "p2_goal_valid": torch.tensor([[True, True, True], [True, False, False], [False, False, True]]),
              "p2_fm_valid": torch.tensor([True, False, False])}
    trajectory = torch.zeros(3, 8, 3)
    trajectory[0, -1, 0] = .4
    trajectory[1:] = torch.nan
    with patch.object(model, "predict_goals", return_value=pred), patch.object(model, "predict_data", wraps=model.predict_data) as denoise:
        result = model.compute_losses(torch.randn(3, 4, 16), torch.zeros(3, 11), trajectory,
                                      p2_targets=target, return_per_scene=True)
    goal_cond = denoise.call_args.args[4]
    assert not goal_cond.requires_grad
    torch.testing.assert_close(goal_cond[0], pred[0, 1])
    assert result["p2_expert_trajectory_valid"].tolist() == [True, False, False]
    assert result["winner_distance_m"][:2].tolist() == pytest.approx([2.6, 1.])
    assert torch.isnan(result["winner_distance_m"][2])
    assert result["goal_loss"].item() == pytest.approx((2.6 / 6 + .5 + 1.) / 3)
    for name in ("fm_loss", "trajectory_loss"):
        torch.testing.assert_close(result[name], result[name + "_per_scene"][0])
        assert torch.equal(result[name + "_per_scene"][1:], torch.zeros(2))
    assert torch.autograd.grad(result["fm_loss"] + result["trajectory_loss"], pred, allow_unused=True)[0] is None


def test_empty_rank_keeps_a_zero_gradient_path_through_both_decoders():
    model = generator()
    scene = torch.randn(2, 4, 16, requires_grad=True)
    target = {"p2_goal_poses": torch.full((2, 3, 4), torch.nan),
              "p2_goal_valid": torch.zeros(2, 3, dtype=torch.bool), "p2_fm_valid": torch.zeros(2, dtype=torch.bool)}
    result = model.compute_losses(scene, torch.zeros(2, 11), torch.full((2, 8, 3), torch.nan), p2_targets=target)
    assert all(value.item() == 0. for value in result.values())
    sum(result.values()).backward()
    assert all(p.grad is not None and torch.count_nonzero(p.grad) == 0 for p in model.parameters())
    assert scene.grad is not None and torch.count_nonzero(scene.grad) == 0


def test_goal_loss_backpropagates_through_scene_and_only_valid_scenes_are_averaged():
    model = generator()
    scene = torch.randn(2, 4, 16, requires_grad=True)
    targets = {"p2_goal_poses": poses([[20., 21., 22.], [0., 0., 0.]]),
               "p2_goal_valid": torch.tensor([[True, True, True], [False, False, False]]),
               "p2_fm_valid": torch.tensor([True, False])}
    result = model.compute_losses(scene, torch.zeros(2, 11), torch.zeros(2, 8, 3), p2_targets=targets)
    result["goal_loss"].backward()
    assert scene.grad[0].abs().sum() > 0
    assert torch.count_nonzero(scene.grad[1]) == 0
