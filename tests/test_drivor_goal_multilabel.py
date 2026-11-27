"""Multi-goal template/rotation, gradient ownership and resume regressions."""
import copy
import numpy as np
import pytest
import torch
from torch import nn
from navsim.agents.drivoR.fm_goal_multilabel import (EXPERT_INDEX, GoalSupervision, OfflineGoalBank,
                                                      match_goals, speed_diversity, target_indices)


def fake_library(path):
    (path / "shards").mkdir()
    for filename in ("manifest.json", "summary.json"):
        (path / filename).write_text('{"signature":"smoke"}')
    goals = np.zeros((2, 21, 4), dtype=np.float32)
    goals[:, :, 0] = np.arange(21)
    goals[:, :, 2] = 1
    ok = np.ones((2, 21), dtype=bool)
    ok[0, 8] = False
    ok[1] = False
    np.savez(path / "shards/log.npz", tokens=["a", "b"], goals=goals, qualified=ok,
             selected_idx=[[7, 16, 1, 4, -1], [-1] * 5], num_selected=[4, 0])
    (path / "index.csv").write_text("log_name,token,row_index,status\nlog,a,0,ok\nlog,b,1,ok\nlog,c,,unavailable\n")
    return OfflineGoalBank(path, {"a", "b", "c"})


def test_rotation_respects_fixed_expert_cardinality_and_resume(tmp_path):
    bank = fake_library(tmp_path)
    first = bank.targets("a", 0, True, 0)
    static = bank.targets("a", 3, False, 0)
    assert first[1:] == static[1:] == ([7, 16, 1, 4], False)
    choices = set()
    for visit in range(1, 14):
        target, indices, changed = bank.targets("a", visit, True, 0)
        assert torch.pdist(target[:, :2]).min() >= 1
        assert 8 not in indices and indices[:2] == [EXPERT_INDEX, 16] and len(set(indices)) == 4
        assert indices == bank.targets("a", visit, True, 0)[1]
        choices.update(indices)
    assert len(choices) == 20
    # No qualified expert: the first (best EP) label remains fixed, even with repeated visits.
    goals = bank._shard("log")["goals"][0]
    eligible = np.ones(21, dtype=bool)
    eligible[EXPERT_INDEX] = False
    for visit in range(4):
        result = target_indices(goals, eligible, [9, 15, 1, -1, -1], visit,
                                rotate=True, seed=2, token="no-expert")
        assert result[0] == 9 and EXPERT_INDEX not in result
    assert bank.targets("b", 0, True, 0)[0].shape == (0, 4)
    assert bank.targets("c", 1, True, 0)[0].shape == (0, 4)


def test_hungarian_distinct_gradients_and_speed_gating():
    pred = torch.tensor([[0., 0., 1., 0.], [2., 0., 1., 0.], [12., 0., 1., 0.]], requires_grad=True)
    targets = torch.tensor([[.1, 0., 1., 0.], [.2, 0., 1., 0.]])
    matches, xy, ori = match_goals(pred, targets, torch.tensor([1., 0.]))
    (xy + ori).backward()
    assert matches[:, 0].tolist() == [0., 2.]
    assert pred.grad[:, 0].tolist() == pytest.approx([-.25, .25, 0.])
    assert speed_diversity(targets, torch.tensor(0.)).item() == 0.
    assert speed_diversity(targets, torch.tensor(8.)).item() == pytest.approx(.9)
    assert speed_diversity(pred[:1], torch.tensor(8.)).item() == 0.


class TinyGoalBank(nn.Module):
    def __init__(self):
        super().__init__()
        self.goal_queries = nn.Embedding(64, 4)
        self.goal_decoder = nn.Linear(4, 4)
        self.goal_head = nn.Linear(4, 4)
        self.ego_encoder = nn.Linear(11, 4)
        self.dit = nn.Linear(4, 4)

    def denoising_conditions(self, scene, ego):
        return scene, self.ego_encoder(ego), torch.tensor([0., 0., 1., 0.]).expand(len(scene), -1)

    def predict_goals(self, cond, ego_cond):
        return self.goal_head(self.goal_decoder(self.goal_queries.weight + cond[:, None] + ego_cond[:, None]))


def test_update_skips_empty_rows_preserves_shared_weights_and_resumes(tmp_path):
    bank = fake_library(tmp_path)
    model = TinyGoalBank().eval().requires_grad_(False)
    adapter = GoalSupervision(model, bank, "rotating", 0, 1e-4, .05)
    scene = torch.ones(2, 4, requires_grad=True)
    ego = torch.ones(2, 11, requires_grad=True)
    device = torch.device("cpu")
    def step(a, tokens):
        a.start_round([(t, "0") for t in tokens])
        a.accumulate(tokens, scene[:len(tokens)], ego[:len(tokens)])
        return a.finish_round(1, device, None, 1.)
    empty = step(adapter, ["b", "c"])
    assert empty["optimizer_steps"] == 0 and not adapter.optimizer.state
    assert empty["archive_unavailable_scenes"] == 1 and empty["no_qualified_scenes"] == 1
    stats = step(adapter, ["a", "b"])
    assert stats["labeled_scenes"] == 1 and stats["targets"] == 4 and stats["grad_norm"] > 0.
    assert scene.grad is None and ego.grad is None and model.ego_encoder.weight.grad is None
    assert model.dit.weight.grad is None
    for block in (model.goal_decoder, model.goal_queries, model.goal_head):
        assert all(p.grad is not None for p in block.parameters())
    resumed_model = copy.deepcopy(model)
    restored = GoalSupervision(resumed_model, bank, "rotating", 0, 1e-4, .05)
    restored.restore(copy.deepcopy(adapter.checkpoint()), 4)
    assert step(adapter, ["a", "c"]) == step(restored, ["a", "c"])
    for lhs, rhs in zip(model.parameters(), resumed_model.parameters(), strict=True):
        torch.testing.assert_close(lhs, rhs, rtol=0, atol=0)
