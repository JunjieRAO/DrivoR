"""Native supervision and distributed normalization checks for fixed-goal NFT winner replay."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import hashlib

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from navsim.agents.drivoR.fm_generator import FlowMatchingGenerator
from navsim.planning.script import run_training_drivor_goal_nft as train


def small_generator():
    fm = SimpleNamespace(hidden_dim=16, num_heads=4, n_blocks=1, dropout=0., mlp_ratio=2.,
                         inference_steps=8, train_timesteps=1000, candidate_chunk_size=64, goal_layers=1,
                         traj_loss_weight=.5, delta_mean=[2., 0.], delta_std=[1.46, .59])
    conf = SimpleNamespace(fm=fm, tf_d_model=16, proposal_num=64, num_poses=8,
                           trajectory_sampling=SimpleNamespace(interval_length=.5))
    return FlowMatchingGenerator(conf).eval()


def test_native_winner_supervision_and_independent_rng():
    torch.manual_seed(76)
    gen = small_generator()
    gen.requires_grad_(False)
    gen.dit.requires_grad_(True)
    scenes = torch.randn(3,4,16)
    ego = torch.zeros(3,11)
    logged = torch.randn(3,8,3)
    # Slot 2 is exact in XY but faces backwards; the native XY-L1 + heading winner is slot 9.
    logged[:,-1] = torch.tensor([10.,1.,0.])
    bank = torch.full((3,64,4), 25.)
    bank[:,2] = torch.tensor([10.,1.,-1.,0.])
    bank[:,9] = torch.tensor([10.1,1.,1.,0.])
    origin = gen.initial_state(ego)
    winner, _ = gen._select_winner_and_goal_loss(bank, origin, logged[:,-1])
    assert winner.tolist() == [9]*3
    replay_args = SimpleNamespace(seed=414, minibatch_size=8, winner_replay_weight=.10)
    scope = b"drivor-winner-sft-v1/414/15/0"
    seed = int.from_bytes(hashlib.sha256(scope).digest()[:8],"little") % (2**63-1)
    torch.manual_seed(seed)
    with patch.object(gen, "predict_goals", return_value=bank):
        native = gen.compute_losses(scenes, ego, logged)
    grad = torch.autograd.grad(.1*(native["fm_loss"]+.5*native["trajectory_loss"]), tuple(gen.dit.parameters()))
    state = torch.get_rng_state().clone()
    with patch.object(gen, "predict_goals", return_value=bank):
        sums = train.backward_winner_replay(replay_args,gen,[(scenes,ego,logged)],3,torch.device("cpu"),15,0)
    torch.testing.assert_close((sums[0]/3).float(), native["fm_loss"])
    torch.testing.assert_close((sums[1]/3).float(), native["trajectory_loss"])
    assert int(sums[2]) == 3
    for reference,param in zip(grad,gen.dit.parameters()):
        torch.testing.assert_close(reference,param.grad)
    assert torch.equal(state, torch.get_rng_state())


class ScalarModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.dit = nn.Linear(1,1,bias=False)
        nn.init.ones_(self.dit.weight)
        self.traj_loss_weight = .5

    def compute_losses(self, scene, ego, expert):
        # Consume native-like replay noise on a dedicated generator; analytic objective tests DiT alone.
        torch.randn(expert.shape)
        return dict(fm_loss=self.dit.weight.flatten()[0]*expert[:,0,0].mean(), trajectory_loss=self.dit.weight.flatten()[0]*2.)


def nft_model_loss(current, old, scene, ego, goals, targets, rewards, **kwargs):
    x = current.dit.weight.flatten()[0] * goals[:,0].mean()
    return x, dict.fromkeys(("nft_loss","positive_loss","negative_loss","old_deviation_mse"), x.detach())


def verify_four_ranks(rank, world, path):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world, init_method="file://"+path)
    try:
        # Uneven local SFT populations and two ranks with no NFT rows.
        n = (1,1,2,4)[rank]
        targets = torch.full((n,8,3), float(rank+1))
        replay = [(torch.zeros(n,2,3),torch.zeros(n,11),targets)]
        mixed = train.MixedRows(torch.zeros(1,2,3),torch.zeros(1,11),torch.zeros(1,dtype=torch.long),
                                torch.zeros(1,dtype=torch.long),torch.full((1,64,4),13.),torch.zeros(1,8,4),
                                torch.ones(1),torch.ones(1),torch.zeros(1,8,4))
        # Run four combinations from the same RNG state. Iterate-randperm of the NFT rows is independent of replay.
        by_active = {}
        for active in (2,0):
            for alpha in (0.,.1):
                cur,old = ScalarModel(),ScalarModel()
                optim = torch.optim.SGD(cur.dit.parameters(),lr=.1)
                torch.manual_seed(824+rank)
                args = SimpleNamespace(active_floor=32,minibatch_size=3,max_grad_norm=100.,ema_decay=.9,
                                       seed=7,beta=1.,winner_replay_weight=alpha)
                with patch.object(train,"goal_nft_loss",nft_model_loss):
                    rec=train.optimize(args,cur,old,optim,mixed if active and rank in (0,2) else None,
                                       active,world,torch.device("cpu"),replay_batches=replay if alpha else None,
                                       scene_count=8,round_id=5,rank=rank,diagnose_gradients=True)
                g_a = (26/32) if active else 0.
                # Weighted replay has E[rank+1] = (1+2+6+16)/8.
                g_sft = 25/8 + 1.
                combined = (1-alpha)*g_a+alpha*g_sft
                assert rec["optimizer_steps"] == int(bool(active or alpha))
                assert rec["grad_norm"] == pytest.approx(combined)
                assert cur.dit.weight.item() == pytest.approx(1-.1*combined)
                assert old.dit.weight.item() == pytest.approx(1-.01*combined)
                if alpha:
                    assert rec["winner_replay_scenes"]==8
                    assert rec["weighted_nft_grad_norm"]==pytest.approx((1-alpha)*g_a)
                    assert rec["weighted_sft_grad_norm"]==pytest.approx(alpha*g_sft)
                    assert rec["optimization_loss"]==pytest.approx(combined)
                    assert torch.equal(torch.get_rng_state(),by_active[active])
                else:
                    by_active[active]=torch.get_rng_state().clone()
    finally:
        dist.destroy_process_group()


def test_four_rank_global_normalization_and_empty_nft_round():
    with TemporaryDirectory() as tmp:
        mp.start_processes(verify_four_ranks, args=(4,str(Path(tmp)/"rendezvous")), nprocs=4,
                           start_method="spawn", join=True)


def test_native_per_scene_terms_share_original_noise_and_winner():
    torch.manual_seed(42)
    gen = small_generator()
    scene, ego, expert = torch.randn(2, 4, 16), torch.zeros(2, 11), torch.randn(2, 8, 3)
    bank = torch.full((2, 64, 4), 100.)
    # Use 7° and 350° to exercise wrapped heading errors.
    expert[:, -1] = torch.tensor([1., 2., 0.])
    yaw = torch.deg2rad(torch.tensor([7., 350.]))
    bank[:, 11] = torch.stack((torch.tensor([1.5, 2.75]), torch.full((2,), 2.),
                               yaw.cos(), yaw.sin()), dim=1)
    with patch.object(gen, "predict_goals", return_value=bank):
        state = torch.get_rng_state()
        ordinary = gen.compute_losses(scene, ego, expert)
        after = torch.get_rng_state()
        torch.set_rng_state(state)
        detail = gen.compute_losses(scene, ego, expert, return_per_scene=True)
    assert torch.equal(after, torch.get_rng_state())
    for term in ("fm_loss", "trajectory_loss"):
        torch.testing.assert_close(detail[term], ordinary[term])
        torch.testing.assert_close(detail[term+"_per_scene"].mean(), ordinary[term])
    torch.testing.assert_close(detail["winner_distance_m"], torch.tensor([.5, 1.75]))
    torch.testing.assert_close(detail["winner_heading_error_deg"], torch.tensor([7., 10.]), atol=1e-5, rtol=1e-5)


class ReplayByScene(ScalarModel):
    def compute_losses(self, scene, ego, expert, *, return_per_scene=False):
        assert return_per_scene
        w = self.dit.weight.reshape(())
        fm, traj = w * expert[:, 0, 0], (2*w).expand(len(expert))
        return dict(fm_loss=fm.mean(), trajectory_loss=traj.mean(),
                    fm_loss_per_scene=fm, trajectory_loss_per_scene=traj,
                    winner_distance_m=ego[:, 0], winner_heading_error_deg=ego[:, 1])


def endpoint_mock(current, old, scene, ego, goals, targets, rewards, *, candidate_multipliers,
                  positive_endpoint_weight, **kwargs):
    w = current.dit.weight.reshape(())
    base = (4*w*candidate_multipliers).mean()
    endpoint = (12*w*rewards*candidate_multipliers).mean()
    logs = dict.fromkeys(("nft_loss", "positive_loss", "negative_loss", "old_deviation_mse"), base.detach())
    logs.update(endpoint_loss=endpoint.detach(), endpoint_active_rows=rewards.bool(),
                endpoint_positive_count=rewards.sum().long())
    return base + positive_endpoint_weight*endpoint, logs


def check_four_rank_distance_replay(rank, world, path):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world, init_method="file://"+path)
    try:
        args = SimpleNamespace(active_floor=1, minibatch_size=2, max_grad_norm=100., ema_decay=.9,
                               seed=7, beta=1., winner_replay_weight=.1, positive_endpoint_weight=.01)
        # Rank 2 has only zero-soft-weight examples. Rank 3 has no replay batches.
        ids = ([0, 1], [2, 3], [4], [])[rank]
        for mode, all_zero in (("none", False), ("linear_1m_2m", False), ("linear_1m_2m", True)):
            args.winner_distance_weighting = mode
            cur, old = ReplayByScene(), ReplayByScene()
            optimizer = torch.optim.SGD(cur.dit.parameters(), lr=.1)
            n = len(ids)
            ego = torch.zeros(n, 11)
            ego[:, 0] = 3. if all_zero else torch.tensor([.3, 1.5, 2.3, 1., 3.])[ids]
            ego[:, 1] = torch.tensor([4., 9., 20., 10., 0.])[ids]
            expert = torch.zeros(n, 8, 3)
            expert[:, 0, 0] = torch.tensor([2., 4., 6., 8., 10.])[ids]
            batches = [(torch.zeros(n, 2, 3), ego, expert, torch.tensor([0, 1, 2, 3, 3])[ids])] if n else []
            rows = None
            if rank == 0 and not all_zero:
                rows = train.MixedRows(torch.zeros(1, 2, 3), torch.zeros(1, 11), torch.zeros(2, dtype=torch.long),
                                       torch.zeros(2, dtype=torch.long), torch.zeros(1, 64, 4), torch.zeros(2, 8, 4),
                                       torch.tensor([1., 0.]), torch.full((2,), .5), torch.zeros(2, 8, 4))
            with patch.object(train, "goal_nft_loss", endpoint_mock):
                rec = train.optimize(args, cur, old, optimizer, rows, int(not all_zero), world,
                                     torch.device("cpu"), replay_batches=batches, scene_count=5,
                                     round_id=1, rank=rank, diagnose_gradients=True)
            if all_zero:
                assert rec["winner_replay_q_sum"] == rec["optimizer_steps"] == rec["grad_norm"] == 0.
                assert cur.dit.weight.item() == old.dit.weight.item() == 1.
                continue
            groups = rec["winner_replay_groups"]
            assert sum(g["weight_after"] for g in groups.values()) == pytest.approx(.1)
            assert groups["1-4"]["weight_before"] == pytest.approx(.02)
            assert groups["5-16"]["heading_gt_15_deg"] == 1
            weighted = mode != "none"
            assert groups["17-64"]["weight_after"] == pytest.approx(.04)
            assert groups["5-16"]["weight_after"] == pytest.approx(0. if weighted else .02)
            assert rec["winner_replay_q_sum"] == pytest.approx(2.5 if weighted else 5.)
            assert rec["weighted_endpoint_loss"] == pytest.approx(.9*.01*6.)
            assert rec["endpoint_outside_deadzone_scenes"] == rec["endpoint_outside_deadzone_rows"] == 1
            expected = .9 * (4. + .01*6.) + .1 * (5.8 if weighted else 7.)
            assert rec["optimization_loss"] == pytest.approx(expected)
            assert rec["grad_norm"] == pytest.approx(expected)
            assert cur.dit.weight.item() == pytest.approx(1.-.1*expected)
    finally:
        dist.destroy_process_group()


def test_four_rank_distance_weights_and_endpoint_accounting():
    with TemporaryDirectory() as tmp:
        mp.start_processes(check_four_rank_distance_replay, args=(4, str(Path(tmp)/"rendezvous")), nprocs=4,
                           start_method="spawn", join=True)
