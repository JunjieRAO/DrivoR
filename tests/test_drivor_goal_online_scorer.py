"""Regression tests for fitting five live scorer heads beside a changing NFT generator."""
from collections import Counter
import copy

import numpy as np
import unittest
from unittest.mock import patch
import torch
from torch import nn
import torch.nn.functional as F

from navsim.agents.drivoR import fm_goal_online_scorer as online


class TinyAgent(nn.Module):
    def __init__(self):
        super().__init__()
        self._drivor_model = FakeModel()
        self.eval().requires_grad_(False)
        self._drivor_model.fm_generator.weight.requires_grad_(True)


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fm_generator = nn.Linear(4, 3)
        self.scorer = nn.Module()
        self.scorer.pred_score = nn.ModuleDict({h: nn.Linear(3, 1) for h in online.HEADS})
        self.scorer.pred_score["driving_direction_compliance"] = nn.Linear(3, 1)

    def encode_ego(self, history):
        return history[:, -1:, :3]

    def score_proposals(self, poses, ego, scene):
        features = poses[:, :, 0] + ego + scene
        logits = {key: layer(features).squeeze(-1) for key, layer in self.scorer.pred_score.items()}
        return {"pred_logit": logits, "pdm_score": logits["ego_progress"]}


class Simulator:
    def __init__(self):
        self.banks = []

    def score(self, tokens, poses, goals, slots, *, safety_only):
        assert safety_only and slots == [None] * len(tokens)
        self.banks.append((tuple(tokens), poses.copy()))
        rows = []
        for token, p in zip(tokens, poses, strict=True):
            safe = np.full(64, token == "easy")
            ep = 1. / (1. + np.exp(-p[:, 7, 0]))
            rows.append(dict(nc=safe.astype(float), dac=np.ones(64), ttc=np.ones(64), ep=ep,
                             comfort=np.ones(64), pdm=ep * safe, safe=safe))
        return rows


def merge(group_stats, _world):
    return group_stats, sum(group_stats.values(), Counter())


def run_round(model, adapter, simulator, round_id, *, split=False):
    adapter.start_round(("0", "17-64"), 2)
    scene = torch.zeros(2, 1, 3, requires_grad=True)
    history = torch.zeros(2, 4, 11, requires_grad=True)
    bank = torch.zeros(2, 64, 4, requires_grad=True)
    batch = [("hard", "0"), ("easy", "17-64")]
    slices = [slice(0, 1), slice(1, 2)] if split else [slice(None)]
    for subset in slices:
        adapter.accumulate(batch[subset], scene[subset], history[subset], bank[subset], simulator, 0, round_id)
    assert scene.grad is None and history.grad is None and bank.grad is None
    assert model._drivor_model.fm_generator.weight.grad is None
    return adapter.finish_round(1, "cpu", None, merge)


def sample(generator, _scene, _history, goals, noise):
    return None, generator(goals[:, :, None] + noise)


class OnlineScorerTests(unittest.TestCase):
    @patch.object(online, "sample_fixed_goals", sample)
    def test_native_bank_scope_update_and_ema(self):
        a = TinyAgent()
        before = {k: v.detach().clone() for k, v in a.named_parameters()}
        adapt = online.OnlineScorer(a)
        rng = torch.get_rng_state()
        sim = Simulator()
        stats = run_round(a, adapt, sim, 1)
        assert torch.equal(torch.get_rng_state(), rng)
        assert stats["candidates"] == 128 and stats["groups"]["0"]["all_unsafe_scenes"] == 1
        assert stats["groups"]["17-64"]["all_safe_scenes"] == 1
        self.assertAlmostEqual(stats["objective"], np.mean([stats[k + "_bce"] for k in online.HEADS.values()]), places=6)
        for k, p in a.named_parameters():
            key = "agent." + k
            if key in adapt.params:
                assert not torch.equal(before[k], p)
                torch.testing.assert_close(adapt.ema[key], torch.lerp(before[k], p.detach(), .05), rtol=0, atol=0)
            else:
                assert torch.equal(p, before[k])
        assert a._drivor_model.fm_generator.weight.requires_grad


    @patch.object(online, "sample_fixed_goals", sample)
    def test_bank_noise_invariant_to_batch_and_resume(self):
        x = TinyAgent()
        y = copy.deepcopy(x)
        adapt, control = online.OnlineScorer(x), online.OnlineScorer(y)
        first, second = Simulator(), Simulator()
        run_round(x, adapt, first, 1)
        run_round(y, control, second, 1, split=True)
        np.testing.assert_allclose(first.banks[0][1], np.concatenate([s[1] for s in second.banks]), rtol=1e-5, atol=1e-6)
        snapshot = copy.deepcopy(adapt.checkpoint(1))
        resumed = online.OnlineScorer(y)
        resumed.restore(snapshot, 1)
        with self.assertRaises(ValueError):
            resumed.restore(snapshot, 2)
        a, b = Simulator(), Simulator()
        run_round(x, adapt, a, 2)
        run_round(y, resumed, b, 2)
        assert not np.array_equal(first.banks[0][1], a.banks[0][1])
        for key in adapt.params:
            assert torch.equal(adapt.params[key], resumed.params[key])
            assert torch.equal(adapt.ema[key], resumed.ema[key])


    def test_five_component_gradients_only(self):
        logits = {head: torch.randn(2, 64, requires_grad=True) for head in online.HEADS}
        labels = {k: torch.linspace(0, 1, 64)[None].repeat(2, 1) for k in online.HEADS.values()}
        losses = online.component_losses(logits, labels, (2, 64))
        actual = torch.stack(list(losses.values())).mean()
        expected = sum(F.binary_cross_entropy_with_logits(logits[key], (labels[k] == 1).float()
                                    if k == "nc" else labels[k]) for key, k in online.HEADS.items()) / 5
        grads = torch.autograd.grad(actual, tuple(logits.values()), retain_graph=True)
        for g, want in zip(grads, torch.autograd.grad(expected, tuple(logits.values())), strict=True):
            torch.testing.assert_close(g, want)
