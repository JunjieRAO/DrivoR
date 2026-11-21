"""Post-train only the native DrivoR FM1 generator with online DiffusionNFT."""

import argparse
import copy
import hashlib
import json
import math
import os
import random
import tempfile
import time
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import timedelta
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from navsim.agents.drivoR.fm_nft_checkpoint import (
    gather_rng_states, load_training_checkpoint, restore_training_checkpoint, training_state,
)
from navsim.agents.drivoR.fm_nft_loss import make_repair_target, nft_loss
from navsim.agents.drivoR.fm_nft_runtime import (
    NEGATIVE_EVENT_WINDOW_SECONDS, expert_poses_batch, load_agent, load_train_index, make_reward, scene_inputs,
)


HIGH_PDM = 0.90
LOW_PDM = 0.80
HIGH_REWARD_FLOOR = 0.55
LOW_REWARD_CEILING = 0.45
SAFETY_AUX_MAX_SAFE = 16
ALL_SCENE_REPAIR = "scheme-b-road-repair-all"
ROAD_REPAIR_SCHEMES = ("scheme-b-road-repair", ALL_SCENE_REPAIR)
SCHEME_B_MODES = ("scheme-b", *ROAD_REPAIR_SCHEMES)
POSITIVE_SCENE_WEIGHTS = {"0-4": 20, "5-16": 20, "17-32": 6, "33-64": 1}
POSITIVE_TYPE_WEIGHTS = {"expert": 1, "old": 2, "repair": 1}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base-checkpoint", "agent-config", "data-root", "metric-cache", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--resume-from", type=Path, help="Resume a full training checkpoint in its run directory")
    parser.add_argument("--training-scheme", choices=("legacy", *SCHEME_B_MODES), default="legacy",
                        help="Legacy PDMS, Scheme B, or Scheme B with all-unsafe/all-scene road repairs")
    parser.add_argument("--negative-event-windows", action="store_true",
                        help="Mask all unsafe rollout losses around their first NC/DAC/TTC failures")
    parser.add_argument("--fast-repair-search", action="store_true",
                        help="Search 64 diverse repairs then refine 64 neighbors, with exhaustive fallback on a miss")
    parser.add_argument("--event-repair-search", action="store_true",
                        help="Try lateral and longitudinal repairs for NC/TTC; retain the fast DAC-only search")
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--rounds", type=int, help="Total optimizer rounds including completed rounds (default: 100 when --epochs is omitted)")
    duration.add_argument("--epochs", type=int, help="Complete shuffled passes through the eligible training scenes")
    parser.add_argument("--scenes-per-round", type=int, default=128)
    parser.add_argument("--num-candidates", type=int, default=64)
    parser.add_argument("--rollout-batch-size", type=int, default=2, help="Scenes per GPU per rollout batch")
    parser.add_argument("--minibatch-size", type=int, default=32, help="Candidates per GPU per training microbatch")
    parser.add_argument("--reward-workers", type=int, default=2)
    parser.add_argument("--save-rounds", nargs="+", type=int, default=[25, 50, 100])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--ema-decay", type=float, default=0.9)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--scale-floor", type=float, default=0.05)
    parser.add_argument("--std-factor", type=float, default=2.0)
    parser.add_argument("--absolute-bounds", action=argparse.BooleanOptionalAction, default=True,
                        help="Apply an absolute PDMS floor/ceiling to the relative preference")
    parser.add_argument("--expert-loss-weight", type=float, default=0.10,
                        help="Share of a triggered scene's loss assigned to its expert; zero disables expert scoring")
    parser.add_argument("--safety-aux-weight", type=float, default=0.0,
                        help="Fraction of candidate loss split equally between safe and unsafe groups "
                             "in scenes with 1-16 safe rollouts and at least one unsafe rollout")
    parser.add_argument("--rare-good-loss-share", type=float,
                        help="Minimum share for safe PDMS>0.90 rollouts in eligible scenes "
                             "(default: 0.10, or 0 when the safety auxiliary loss is enabled)")
    parser.add_argument("--rare-good-max-safe", type=int, default=16,
                        help="Maximum safe candidate count eligible for the high-score loss floor")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.event_repair_search and args.training_scheme != ALL_SCENE_REPAIR:
        parser.error("--event-repair-search requires --training-scheme scheme-b-road-repair-all")
    if args.fast_repair_search and args.training_scheme != ALL_SCENE_REPAIR:
        parser.error("--fast-repair-search requires --training-scheme scheme-b-road-repair-all")
    if args.negative_event_windows and args.training_scheme != ALL_SCENE_REPAIR:
        parser.error("--negative-event-windows requires --training-scheme scheme-b-road-repair-all")
    if args.training_scheme == ALL_SCENE_REPAIR and args.num_candidates != 64:
        parser.error("round-budget repair requires 64 FM1 candidates per scene")
    if args.rounds is None and args.epochs is None:
        args.rounds = 100
    duration_count = args.epochs if args.epochs is not None else args.rounds
    if min(duration_count, args.scenes_per_round, args.num_candidates, args.rollout_batch_size,
           args.minibatch_size, *args.save_rounds) < 1 or args.reward_workers < 0:
        parser.error("Counts must be positive, or nonnegative for reward workers")
    if not all(math.isfinite(v) and v > 0 for v in (args.lr, args.scale_floor, args.std_factor,
                                                     args.beta, args.max_grad_norm)):
        parser.error("Loss and optimization scales must be positive and finite")
    if not 0 <= args.ema_decay < 1:
        parser.error("EMA decay must be in [0, 1)")
    if not 0 <= args.expert_loss_weight <= 1:
        parser.error("Expert loss weight must be in [0,1]")
    if not 0 <= args.safety_aux_weight <= 1:
        parser.error("Safety auxiliary loss weight must be in [0,1]")
    if args.rare_good_loss_share is None:
        args.rare_good_loss_share = 0.0 if args.safety_aux_weight else 0.10
    if args.safety_aux_weight and args.rare_good_loss_share > 0:
        parser.error("Choose either the safety auxiliary loss or the rare high-PDMS loss floor")
    if not 0 <= args.rare_good_loss_share <= 1:
        parser.error("Rare good candidate loss share must be in [0,1]")
    if args.rare_good_max_safe < 1:
        parser.error("Rare good candidate safety count limit must be positive")
    return args


class NFTPolicy(nn.Module):
    def __init__(self, current, old, beta):
        super().__init__()
        self.current = current
        self.old = old
        self.beta = beta

    def forward(self, scene, ego, terminal, weight, candidate_multipliers=None, component_weights=None):
        if scene is None:
            # The last, uneven round can leave a rank with no candidates in a
            # microbatch. Still enter the same DDP forward/backward collectives.
            return sum(p.flatten()[0] * 0 for p in self.current.parameters()), {}
        local = {} if component_weights is None else {"component_weights": component_weights}
        return nft_loss(self.current, self.old, scene, ego, terminal, weight, beta=self.beta,
                        candidate_multipliers=candidate_multipliers, **local)


def reward_weights(reward, scale_floor, std_factor, *, absolute_bounds=True):
    centered = reward.double() - reward[:, :1].double()
    centered -= centered.mean(dim=1, keepdim=True)
    scale = (std_factor * centered.std(dim=1, unbiased=False, keepdim=True)).clamp_min(scale_floor)
    weights = 0.5 + 0.5 * (centered / scale).clamp(-1, 1)
    if absolute_bounds:
        weights = torch.where(reward > HIGH_PDM, weights.clamp_min(HIGH_REWARD_FLOOR), weights)
        weights = torch.where(reward < LOW_PDM, weights.clamp_max(LOW_REWARD_CEILING), weights)
    return weights.masked_fill(reward == 0, 0).float(), scale


def expert_trigger_mask(reward, safe, expert_pdm, expert_safe):
    """Select a safe expert that improves on the scene's best safe rollout."""
    if (reward.ndim != 2 or reward.shape[1] == 0 or safe.shape != reward.shape or safe.dtype != torch.bool
            or expert_pdm.shape != reward.shape[:1] or expert_safe.shape != expert_pdm.shape
            or expert_safe.dtype != torch.bool):
        raise ValueError("Expected rollout scores/flags [B,K] and expert scores/flags [B]")
    best_safe = reward.masked_fill(~safe, -torch.inf).amax(dim=1)
    return expert_safe & (best_safe <= HIGH_PDM) & (expert_pdm > best_safe)


def safety_flags(scores):
    return ((scores["nc"] == 1) & (scores["dac"] == 1) & (scores["ttc"] == 1)).cpu()


def rare_good_multipliers(reward, safe, share=0.10, max_safe=16):
    """Raise the total weight of safe high scores only when their uniform share falls below the floor."""
    if reward.ndim != 2 or not reward.shape[1] or safe.shape != reward.shape or safe.dtype != torch.bool:
        raise ValueError("Expected rollout scores and boolean safety flags of shape [B,K]")
    if not 0 <= share <= 1:
        raise ValueError("Rare good candidate loss share must be in [0,1]")
    if max_safe < 1:
        raise ValueError("Rare good candidate safety count limit must be positive")
    k = reward.shape[1]
    good = safe & (reward > HIGH_PDM)
    num_safe = safe.sum(dim=1)
    num_good = good.sum(dim=1)
    eligible = (num_safe >= 1) & (num_safe <= max_safe) & (num_safe < k) & (num_good > 0)
    boost = eligible & (num_good.double() < k * share)
    multipliers = torch.ones_like(reward)
    n = num_good[boost, None]
    multipliers[boost] = torch.where(good[boost], k * share / n, k * (1 - share) / (k - n)).to(reward)
    return multipliers, eligible, good


def safety_aux_coefficients(base, safe, share):
    """Fold PDMS, safe-positive and unsafe-negative losses into a single NFT row per candidate."""
    if base.ndim != 2 or not base.shape[1] or safe.shape != base.shape or safe.dtype != torch.bool:
        raise ValueError("Expected NFT preferences and boolean safety flags of shape [B,K]")
    if not 0 <= share <= 1:
        raise ValueError("Safety auxiliary loss weight must be in [0,1]")
    k = base.shape[1]
    n_safe = safe.sum(1)
    active = (n_safe >= 1) & (n_safe <= SAFETY_AUX_MAX_SAFE) & (n_safe < k) & (share > 0)
    group = safe[active]
    count = n_safe[active, None].to(base)
    # Multipliers are in units of 1/K. Each auxiliary group gets share/2 of its scene.
    group_mass = torch.where(group, (k * share / 2) / count, (k * share / 2) / (k - count))
    mass = torch.ones_like(base)
    mass[active] = (1 - share) + group_mass
    # ell(r) = r * ell(1) + (1-r) * ell(0), using the same noisy state for all three terms.
    preference = base.clone()
    preference[active] = ((1 - share) * base[active] + group * group_mass) / mass[active]
    return preference, mass, active


@dataclass
class RepairRows:
    # Each (rank-local scene, candidate slot) identifies one accepted pair.
    scene_ids: list = field(default_factory=list)
    slots: list = field(default_factory=list)
    targets: list = field(default_factory=list)
    masks: list = field(default_factory=list)
    quality: list = field(default_factory=list)  # (repair PDMS, expert PDMS, 0.5 s error, 1 s error)
    failure_windows: list = field(default_factory=list)  # one entry per scene in rollout order
    seed_candidates: int = 0
    seed_scenes: int = 0
    generated: int = 0
    evaluated: int = 0
    exhaustive_fallbacks: int = 0
    four_second_scenes: int = 0
    mean_distance_sum: float = 0.0
    terminal_distance_sum: float = 0.0
    progress_delta_sum: float = 0.0
    comparable_seeds: int = 0
    center_delta_sum: float = 0.0
    end_delta_sum: float = 0.0
    # Per exclusive failure mask (NC=1, DAC=2, TTC=4): seeds, accepted, scenes.
    failure_counts: list = field(default_factory=lambda: [[0, 0, 0] for _ in range(8)])
    rollout_seconds: float = 0.0
    scoring_repair_seconds: float = 0.0

    def record_scene(self, results, scene_id, encoded, decoded, delta_std):
        self.seed_scenes += any(r.seed_index is not None for r in results)
        self.four_second_scenes += any(r.passed_four > 0 for r in results)
        seen_masks = set()
        for result in results:
            if result.seed_index is not None:
                mask = getattr(result, "fail_mask", 2)
                counts = self.failure_counts[mask]
                counts[0] += 1
                counts[1] += int(result.poses is not None)
                counts[2] += int(mask not in seen_masks)
                seen_masks.add(mask)
            self._add_seed(result, scene_id, encoded, decoded, delta_std)

    def record(self, result, scene_id, encoded, decoded, delta_std):
        self.record_scene([result], scene_id, encoded, decoded, delta_std)

    def _add_seed(self, result, scene_id, encoded, decoded, delta_std):
        self.seed_candidates += int(result.seed_index is not None)
        self.generated += getattr(result, "grid_size", result.tried)
        self.evaluated += result.tried
        # A dynamic seed may stop partway through the supplemental bank.
        if getattr(result, "full_fallback", False):
            self.exhaustive_fallbacks += int(result.tried == getattr(result, "grid_size", result.tried))
        if result.poses is None:
            return
        slot = result.seed_index
        target, mask = make_repair_target(encoded[slot], decoded[slot], decoded.new_tensor(result.poses), delta_std)
        self.scene_ids.append(scene_id)
        self.slots.append(slot)
        if getattr(result, "expert_pdms", None) is not None:
            self.quality.append((result.pdms, result.expert_pdms, result.tracking_error_05s_m,
                                 result.tracking_error_1s_m))
        self.targets.append(target.cpu())
        self.masks.append(mask.cpu())
        self.mean_distance_sum += result.mean_center_distance
        self.terminal_distance_sum += result.endpoint_center_distance
        self.progress_delta_sum += result.raw_progress_delta
        if result.seed_mean_center_distance is not None and result.seed_endpoint_center_distance is not None:
            self.comparable_seeds += 1
            self.center_delta_sum += result.mean_center_distance - result.seed_mean_center_distance
            self.end_delta_sum += result.endpoint_center_distance - result.seed_endpoint_center_distance


@torch.no_grad()
def collect(agent, old, scorer, index, tokens, args, device):
    scenes, egos, terminals, rewards, good_flags, safe_flags = [], [], [], [], [], []
    expert_scene_ids, expert_terminals = [], []
    scheme = getattr(args, "training_scheme", "legacy")
    scheme_b = scheme in SCHEME_B_MODES
    repairs = RepairRows() if scheme in ROAD_REPAIR_SCHEMES else None
    repair_options = {"repair_all_scenes": True} if scheme == ALL_SCENE_REPAIR else {}
    if getattr(args, "negative_event_windows", False):
        repair_options["failure_windows"] = True
    qualified_batches = []
    for start in range(0, len(tokens), args.rollout_batch_size):
        batch = tokens[start:start + args.rollout_batch_size]
        rollout_start = time.perf_counter()
        scene, ego = scene_inputs(agent, index, batch, device)
        encoded = old.sample_encoded(scene, ego)
        trajectories = old.decode_candidates(encoded, ego)
        if not torch.isfinite(trajectories).all():
            raise FloatingPointError(f"Nonfinite rollout starting at token {batch[0]}")
        if scheme_b:
            if repairs is None:
                scores, poses, expert_scores, qualified = scorer.score_scheme_b_batch(index, batch, trajectories.cpu())
            else:
                cpu_poses = trajectories.cpu()
                score_start = time.perf_counter()
                repairs.rollout_seconds += score_start - rollout_start
                scores, poses, expert_scores, qualified, results, *events = scorer.score_scheme_b_batch(
                    index, batch, cpu_poses, road_repair=True, **repair_options)
                repairs.scoring_repair_seconds += time.perf_counter() - score_start
                if events:
                    repairs.failure_windows.extend(events[0])
                for i, result in enumerate(results):
                    seeds = result if scheme == ALL_SCENE_REPAIR else [result]
                    repairs.record_scene(seeds, start + i, encoded[i], trajectories[i], old.delta_std)
            qualified_batches.append(qualified)
            expert_rows = safety_flags(expert_scores)[:, 0].nonzero(as_tuple=True)[0]
            if len(expert_rows):
                origin = old.initial_state(ego[expert_rows.to(device)])
                expert_terminals.append(old.encode_trajectory(poses[expert_rows].to(device), origin).cpu())
                expert_scene_ids.append(start + expert_rows)
        else:
            scores = scorer.score_batch(batch, trajectories.cpu())
        reward = scores["score"].detach().cpu()
        if reward.shape != (len(batch), args.num_candidates) or not ((reward >= 0) & (reward <= 1)).all():
            raise ValueError(f"Invalid PDMS for rollout starting at token {batch[0]}")
        compliant = (scores["nc"].cpu() == 1) & (scores["dac"].cpu() == 1)
        good = (reward >= HIGH_PDM) & compliant
        safe = safety_flags(scores)
        if not scheme_b and args.expert_loss_weight > 0:
            eligible = (~(safe & (reward > HIGH_PDM)).any(1)).nonzero(as_tuple=True)[0]
            if len(eligible):
                expert_tokens = [batch[i] for i in eligible.tolist()]
                poses = expert_poses_batch(index, expert_tokens)
                expert_scores = scorer.score_batch(expert_tokens, poses.unsqueeze(1))
                use = expert_trigger_mask(reward[eligible], safe[eligible], expert_scores["score"][:, 0].cpu(),
                                          safety_flags(expert_scores)[:, 0])
                if use.any():
                    ids = eligible[use]
                    origin = old.initial_state(ego[ids.to(ego.device)])
                    expert_terminals.append(old.encode_trajectory(poses[use].to(device), origin).cpu())
                    expert_scene_ids.append(start + ids)
        scenes.append(scene.detach().cpu())
        egos.append(ego.detach().cpu())
        terminals.append(encoded.cpu())
        rewards.append(reward)
        good_flags.append(good)
        safe_flags.append(safe)
    rollout = tuple(torch.cat(items) for items in (scenes, egos, terminals, rewards, good_flags, safe_flags))
    ids = torch.cat(expert_scene_ids) if expert_scene_ids else torch.empty(0, dtype=torch.long)
    experts = torch.cat(expert_terminals) if expert_terminals else rollout[2].new_empty((0,) + rollout[2].shape[2:])
    if scheme_b:
        base = (*rollout, ids, experts, torch.cat(qualified_batches))
        return base if repairs is None else (*base, repairs)
    return (*rollout, ids, experts)


@torch.no_grad()
def update_old(old, current, decay):
    for old_value, current_value in zip(old.parameters(), current.parameters(), strict=True):
        old_value.lerp_(current_value, 1 - decay)
    for old_value, current_value in zip(old.buffers(), current.buffers(), strict=True):
        old_value.copy_(current_value)


def make_checkpoint(base_checkpoint, generator, round_id, epoch, metadata):
    # The native Lightning checkpoint can omit fixed external backbone weights.
    # Keep its exact keys, including LoRA/scorer tensors and normalization buffers.
    base = torch.load(base_checkpoint, map_location="cpu", weights_only=False, mmap=True)
    state = base["state_dict"].copy()
    prefix = "agent._drivor_model.fm_generator."
    replacement = {prefix + key: value.detach().cpu() for key, value in generator.state_dict().items()}
    if set(replacement) != {key for key in state if key.startswith(prefix)}:
        raise ValueError("Base checkpoint and updated FM generator have different parameter keys")
    state.update(replacement)
    return {"state_dict": state, "pytorch-lightning_version": base["pytorch-lightning_version"],
            "epoch": epoch, "global_step": round_id, "nft": {**metadata, "round": round_id}}


@contextmanager
def atomic_output(path):
    handle = tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def save_checkpoint(path, checkpoint):
    with atomic_output(path) as handle:
        torch.save(checkpoint, handle)


def update_from_rows(args, policy, current, old, rows, world, device, optimizer, total):
    """Accumulate the globally normalized NFT loss and update current and its EMA once."""
    local_count = 0
    if rows is not None:
        scene, ego, terminal, row_scene_ids, weights, multipliers, *component_masks = rows
        local_count = len(weights)
    permutation = torch.randperm(local_count, device="cpu")
    max_local_count = torch.tensor(local_count, device=device, dtype=torch.long)
    if world > 1:
        dist.all_reduce(max_local_count, op=dist.ReduceOp.MAX)
    iters = math.ceil(max_local_count.item() / args.minibatch_size)
    metric_keys = ("nft_loss", "positive_loss", "negative_loss", "old_deviation_mse")
    metrics_sum = torch.zeros(len(metric_keys) + 1, dtype=torch.float64, device=device)
    optimizer.zero_grad(set_to_none=True)
    for i in range(iters):
        ids = permutation[i * args.minibatch_size:(i + 1) * args.minibatch_size]
        count = len(ids)
        context = policy.no_sync() if world > 1 and i + 1 < iters else nullcontext()
        with context:
            if count:
                scene_ids = row_scene_ids[ids]
                masks = [component_masks[0][ids].to(device)] if component_masks else []
                loss, metrics = policy(scene[scene_ids].to(device), ego[scene_ids].to(device),
                                       terminal[ids].to(device), weights[ids].to(device), multipliers[ids].to(device),
                                       *masks)
                metrics_sum[:-1] += torch.stack([metrics[key].detach().double() for key in metric_keys]) * count
                metrics_sum[-1] += count
            else:
                loss, _ = policy(None, None, None, None)
            # DDP averages gradients across ranks. Multipliers are expressed in
            # units of 1/(global scenes * K); microbatch means must be undone.
            (loss * (count * world / total)).backward()

    if world > 1:
        dist.all_reduce(metrics_sum)
    count = int(metrics_sum[-1].item())
    grad_norm = 0.0
    if count:
        grad_norm = torch.nn.utils.clip_grad_norm_(
            current.parameters(), args.max_grad_norm, error_if_nonfinite=True).item()
        optimizer.step()
        update_old(old, current, args.ema_decay)
    metrics = dict(zip(metric_keys, (metrics_sum[:-1] / max(count, 1)).tolist()))
    metrics["nft_loss"] = metrics_sum[0].item() / total
    metrics.update(optimizer_steps=int(count > 0), grad_norm=grad_norm, training_candidates_in_round=count)
    return metrics


def scheme_b_multipliers(safe, qualified, expert_safe, global_scenes, global_negatives, repair_share=None):
    """Loss coefficients in units of 1/(global_scenes*K), matching update_from_rows."""
    if (safe.ndim != 2 or not safe.shape[1] or safe.dtype != torch.bool
            or qualified.shape != safe.shape or qualified.dtype != torch.bool
            or expert_safe.shape != safe.shape[:1] or expert_safe.dtype != torch.bool):
        raise ValueError("Expected boolean safety/eligibility [B,K] and expert safety [B]")
    if global_scenes < len(safe) or global_scenes < 1 or global_negatives < int((~safe).sum()):
        raise ValueError("Invalid global Scheme B denominators")
    if (qualified & ~safe).any():
        raise ValueError("Unsafe rollouts cannot be Scheme B positives")
    k = safe.shape[1]
    num_old = qualified.sum(1)
    # Positive shares are assigned per scene. Empty groups get no loss; one
    # available positive source receives both positive shares.
    old_budget = torch.where(expert_safe, 0.20, 0.40)
    expert_budget = expert_safe * torch.where(num_old > 0, 0.20, 0.40)
    if repair_share is not None:
        if (repair_share.shape != expert_safe.shape or not torch.isfinite(repair_share).all()
                or ((repair_share < 0) | (repair_share > 0.20)).any() or (repair_share[~expert_safe] != 0).any()):
            raise ValueError("Expected repair shares in [0, .20] and a safe expert for each repair")
        # A safe expert receives the unclaimed old budget when no old qualifies.
        # In either case keep the round-wide negative pool and its normalization intact.
        old_budget = old_budget - repair_share
        expert_budget = expert_budget - repair_share * (num_old == 0)
    old_mass = qualified * (k * old_budget / num_old.clamp_min(1))[:, None]
    expert_mass = k * expert_budget
    negative_mass = 0.60 * global_scenes * k / global_negatives if global_negatives else 0.0
    return old_mass + (~safe) * negative_mass, expert_mass


def round_positive_shares(scene_info):
    """Allocate the 40% pool in mean-scene units to expert, old and repair rows."""
    type_weights = scene_info[:, :3] * scene_info.new_tensor(list(POSITIVE_TYPE_WEIGHTS.values()))
    weight_sum = type_weights.sum(dim=1)
    groups = torch.bucketize(scene_info[:, 3].contiguous(), scene_info.new_tensor([4, 16, 32]))
    coefficients = scene_info.new_tensor(list(POSITIVE_SCENE_WEIGHTS.values()))[groups]
    coefficients = coefficients * (weight_sum > 0)
    scene_units = .40 * len(scene_info) * coefficients / coefficients.sum().clamp_min(1)
    return groups, type_weights * (scene_units / weight_sum.clamp_min(1))[:, None]


def repair_discount_factors(repairs):
    """Return one retained fraction and two raw tracking errors per accepted repair."""
    values = torch.tensor(repairs.quality, dtype=torch.float64).reshape(-1, 4)
    if len(values) != len(repairs.scene_ids) or not torch.isfinite(values).all():
        raise ValueError("Every accepted repair needs finite repair/expert PDMS and both tracking errors")
    pdms, expert_pdms = values[:, :2].unbind(1)
    if ((values[:, :2] < 0) | (values[:, :2] > 1)).any() or (values[:, 2:] < 0).any():
        raise ValueError("Expected PDMS in [0, 1] and nonnegative absolute tracking errors")
    gap_points = 100 * (expert_pdms - pdms).clamp_min(0.)
    return (1. - gap_points / 10.).clamp_min(.1), values[:, 2:]


def optimize_scheme_b(args, agent, policy, current, old, scorer, index, tokens, rank, world, device, optimizer):
    local_tokens = tokens[rank::world]
    global_scenes = len(tokens)
    k = args.num_candidates
    total = global_scenes * k
    negative_count = torch.zeros((), dtype=torch.long, device=device)
    if local_tokens:
        collected = collect(agent, old, scorer, index, local_tokens, args, device)
        scene, ego, terminal, reward, good, safe, expert_ids, experts, qualified, *repair_batch = collected
        negative_count += (~safe).sum().to(device)
    if world > 1:
        dist.all_reduce(negative_count)
    global_negatives = int(negative_count.item())

    rows = None
    stats = torch.zeros(17, dtype=torch.float64, device=device)
    scheme = getattr(args, "training_scheme", "legacy")
    with_repair = scheme in ROAD_REPAIR_SCHEMES
    all_scenes = scheme == ALL_SCENE_REPAIR
    event_windows = getattr(args, "negative_event_windows", False)
    if event_windows:
        event_stats = torch.zeros(4, dtype=torch.float64, device=device)
    repair_stats = torch.zeros(20, dtype=torch.float64, device=device) if with_repair else None
    quality_stats = [0., 0., 0., 0.]
    if all_scenes:
        # Strided rollouts give each rank exclusive ownership of its global scene rows.
        # Column 4 holds the mean relinquished fraction of that scene's equal-weight repair rows.
        info = torch.zeros((global_scenes, 5), device=device, dtype=torch.float64)
        if local_tokens:
            local_info = info[rank::world]
            local_info[expert_ids.to(device), 0] = 1
            local_info[:, 1] = qualified.any(1).to(device)
            accepted_ids = torch.tensor(repair_batch[0].scene_ids, dtype=torch.long)
            counts = torch.bincount(accepted_ids, minlength=len(local_tokens))
            retention, errors = repair_discount_factors(repair_batch[0])
            forfeited = torch.bincount(accepted_ids, weights=1. - retention, minlength=len(local_tokens))
            local_info[:, 2] = (counts > 0).to(device)
            local_info[:, 3] = safe.sum(1).to(device)
            local_info[:, 4] = (forfeited / counts.clamp_min(1)).to(device)
            quality_stats = [*errors.sum(0).tolist(), (retention < 1.).sum().item(),
                             (retention == .1).sum().item()]
        if world > 1:
            dist.all_reduce(info)
        info = info.cpu()
        groups, positive_units = round_positive_shares(info)
        base_repair_units = positive_units[:, 2].clone()
        transferred = base_repair_units * info[:, 4]
        positive_units[:, 0] += transferred
        positive_units[:, 2] -= transferred
        expert_units, old_units, repair_units = positive_units.unbind(1)
    if local_tokens:
        expert_safe = torch.zeros(len(local_tokens), dtype=torch.bool)
        expert_safe[expert_ids] = True
        num_safe = safe.sum(1)
        repair_share = None
        if with_repair:
            repairs, = repair_batch
            repair_ids = torch.tensor(repairs.scene_ids, dtype=torch.long)
            repair_slots = torch.tensor(repairs.slots, dtype=torch.long)
            if (repair_slots.shape != repair_ids.shape or len((repair_ids * k + repair_slots).unique()) != len(repair_ids)
                    or ((repair_ids < 0) | (repair_ids >= len(local_tokens))).any()
                    or ((repair_slots < 0) | (repair_slots >= k)).any()):
                raise ValueError("Expected at most one repair per valid scene/candidate pair")
            if not expert_safe[repair_ids].all() or safe[repair_ids, repair_slots].any():
                raise ValueError("Road repairs require an unsafe seed and a safe expert")
            repair_share = torch.zeros(len(local_tokens))
            if all_scenes:
                repair_share = repair_units[rank::world]
            else:
                if num_safe[repair_ids].any():
                    raise ValueError("The original road repair scheme requires an all-unsafe scene")
                repair_share[repair_ids] = 0.10
        if all_scenes:
            old_per_row = k * old_units[rank::world] / qualified.sum(1).clamp_min(1)
            negative_mass = .60 * total / max(1, global_negatives)
            rollout_mass = qualified * old_per_row[:, None] + (~safe) * negative_mass
            expert_mass = k * expert_units[rank::world]
        else:
            rollout_mass, expert_mass = scheme_b_multipliers(safe, qualified, expert_safe, global_scenes,
                                                             global_negatives, repair_share)
        # Only unsafe or explicitly qualified rollouts enter the NFT objective.
        # Safe unselected rows have zero weight, not a negative preference.
        scene_ids, slots = (~safe | qualified).nonzero(as_tuple=True)
        row_scene_ids = torch.cat((scene_ids, expert_ids))
        weights = torch.cat((qualified[scene_ids, slots].float(), torch.ones(len(expert_ids))))
        multipliers = torch.cat((rollout_mass[scene_ids, slots], expert_mass[expert_ids]))
        terminals = torch.cat((terminal[scene_ids, slots], experts))
        rows = (scene, ego, terminals, row_scene_ids, weights, multipliers)
        if with_repair:
            if event_windows or repairs.scene_ids:
                masks = torch.ones_like(terminals)
            if event_windows:
                events = repairs.failure_windows
                step_weights = torch.stack([event.step_weights for event in events])
                if step_weights.shape != (len(local_tokens), k, terminal.size(2)) or not torch.allclose(
                        step_weights.sum(-1), (~safe).float()):
                    raise ValueError("Every original unsafe candidate needs one normalized event window")
                negative_rows, = (~safe[scene_ids, slots]).nonzero(as_tuple=True)
                step_mass = step_weights[scene_ids[negative_rows], slots[negative_rows]]
                masks[negative_rows] = step_mass.unsqueeze(-1) / terminal.size(-1)
                rows = (*rows, masks)
                event_stats = torch.tensor([sum(e.dac_candidates for e in events), sum(e.dac_frames for e in events),
                                            sum(e.dac_frames_outside for e in events),
                                            sum(e.dac_longest_span_sum_s for e in events)],
                                           dtype=torch.float64, device=device)
            if repairs.scene_ids:
                # The negative keeps its original row and round-wide mass.
                repaired = torch.stack(repairs.targets)
                local_masks = torch.stack(repairs.masks)
                if not event_windows:
                    negative_rows = torch.searchsorted(scene_ids * k + slots, repair_ids * k + repair_slots)
                    masks[negative_rows] = local_masks
                repairs_per_scene = torch.bincount(repair_ids, minlength=len(local_tokens))
                base_share = base_repair_units[rank::world] if all_scenes else repair_share
                repair_mass = k * base_share[repair_ids] / repairs_per_scene[repair_ids]
                if all_scenes:
                    repair_mass *= retention
                multipliers = torch.cat((multipliers, repair_mass))
                weights = torch.cat((weights, torch.ones_like(repair_mass)))
                rows = (scene, ego, torch.cat((terminals, repaired)), torch.cat((row_scene_ids, repair_ids)),
                        weights, multipliers, torch.cat((masks, local_masks)))
            repair_stats = torch.tensor([
                int((expert_safe & ~safe.any(1)).sum()), repairs.seed_scenes, repairs.generated, repairs.four_second_scenes,
                len(repairs.scene_ids), repair_share.double().sum().item() * k, repairs.mean_distance_sum,
                repairs.terminal_distance_sum, repairs.progress_delta_sum, repairs.comparable_seeds,
                repairs.center_delta_sum, repairs.end_delta_sum, len(repair_ids.unique()), repairs.seed_candidates,
                repairs.evaluated, repairs.exhaustive_fallbacks, *quality_stats,
            ], dtype=torch.float64, device=device)
        has_old = qualified.any(1)
        expert_only = expert_safe & ~has_old
        if with_repair:
            expert_only[repair_ids] = False
        pdm = reward.double()
        stats = torch.stack((
            pdm.sum(), pdm.square().sum(), pdm.max(1).values.sum(), (reward == 0).sum(),
            good.sum(), good.any(1).sum(), (~safe.any(1)).sum(), qualified.sum(), has_old.sum(),
            expert_safe.sum(), expert_only.sum(), (~expert_safe & has_old).sum(),
            (~expert_safe & ~has_old).sum(), rollout_mass[~safe].double().sum(),
            rollout_mass[qualified].double().sum(), expert_mass.double().sum(), multipliers.new_tensor(len(weights)),
        )).to(device=device, dtype=torch.float64)
    metrics = update_from_rows(args, policy, current, old, rows, world, device, optimizer, total)
    if world > 1:
        dist.all_reduce(stats)
    (pdm_sum, square_sum, best_sum, zeros, good_count, hit_count, all_unsafe,
     old_count, old_scenes, expert_count, expert_only, old_only, no_positive,
     negative_mass_sum, old_mass_sum, expert_mass_sum, expected_rows) = stats.tolist()
    if metrics["training_candidates_in_round"] != int(expected_rows):
        raise RuntimeError("Round accumulation did not consume all Scheme B training rows")
    mean = pdm_sum / total
    repair_metrics = {}
    if with_repair:
        if world > 1:
            dist.all_reduce(repair_stats)
        (eligible, seeds, generated, four, accepted, mass, mean_d, end_d, delta,
         comparable, center_delta, end_delta, accepted_scenes, seed_candidates, evaluated, fallbacks,
         error_05_sum, error_1_sum, discounted_count, floor_count) = repair_stats.tolist()
        repair_metrics = {
            "repair_all_unsafe_safe_expert_scenes": int(eligible), "repair_dac_seed_scenes": int(seeds),
            "repair_generated_candidates": int(generated), "repair_evaluated_candidates": int(evaluated),
            "repair_full_fallback_seeds": int(fallbacks), "repair_4s_pass_scenes": int(four),
            "repair_accepted_candidates": int(accepted), "repair_accepted_scenes": int(accepted_scenes),
            "repair_dac_seed_candidates": int(seed_candidates), "repair_positive_loss_fraction": mass / total,
            "repair_last_second_mean_center_distance_m": mean_d / accepted if accepted else None,
            "repair_endpoint_mean_center_distance_m": end_d / accepted if accepted else None,
            "repair_mean_progress_delta_m": delta / accepted if accepted else None,
            "repair_comparable_center_pairs": int(comparable),
            "repair_last_second_center_delta_m": center_delta / comparable if comparable else None,
            "repair_endpoint_center_delta_m": end_delta / comparable if comparable else None,
        }
        if getattr(args, "event_repair_search", False):
            local_repairs = repair_batch[0] if local_tokens else RepairRows()
            counts = torch.tensor(local_repairs.failure_counts, device=device, dtype=torch.long)
            times = torch.tensor([local_repairs.rollout_seconds, local_repairs.scoring_repair_seconds],
                                 device=device, dtype=torch.float64)
            if world > 1:
                dist.all_reduce(counts)
                dist.all_reduce(times, op=dist.ReduceOp.MAX)
            types = ("nc", "dac", "nc_dac", "ttc", "nc_ttc", "dac_ttc", "nc_dac_ttc")
            failure_counts = {name: dict(zip(("seeds", "accepted", "scenes"), row))
                              for name, row in zip(types, counts.tolist()[1:])}
            repair_metrics.update(repair_seed_candidates=int(seed_candidates), repair_seed_scenes=int(seeds),
                                  repair_by_failure=failure_counts,
                                  repair_dac_seed_candidates=failure_counts["dac"]["seeds"],
                                  repair_dac_seed_scenes=failure_counts["dac"]["scenes"],
                                  rollout_input_and_sampling_max_rank_s=times[0].item(),
                                  rollout_scoring_and_repair_max_rank_s=times[1].item())
        if not all_scenes:
            repair_metrics["repair_5s_pass_scenes"] = int(accepted_scenes)
            repair_metrics["repair_comparable_center_scenes"] = int(comparable)
        if all_scenes:
            repair_metrics.update(
                repair_positive_loss_fraction_before_discount=base_repair_units.sum().item() / global_scenes,
                repair_transfer_to_expert_loss_fraction=transferred.sum().item() / global_scenes,
                repair_discounted_candidates=int(discounted_count), repair_discount_floor_candidates=int(floor_count),
                repair_tracking_error_05s_mean_m=error_05_sum / accepted if accepted else None,
                repair_tracking_error_1s_mean_m=error_1_sum / accepted if accepted else None,
            )
            group_metrics = {}
            positive_total = positive_units.sum().item() / global_scenes
            for index_in_groups, label in enumerate(POSITIVE_SCENE_WEIGHTS):
                selected = groups == index_in_groups
                expert, old_share, repaired = (positive_units[selected].sum(0) / global_scenes).tolist()
                positive = expert + old_share + repaired
                negatives = int((k - info[selected, 3]).sum())
                negative = .60 * negatives / max(global_negatives, 1)
                group_metrics[label] = {
                    "scenes": int(selected.sum()), "positive_scenes": int(info[selected, :3].any(1).sum()),
                    "accepted_scenes": int(info[selected, 2].sum()), "unsafe_candidates": negatives,
                    "expert_loss_fraction": expert, "old_positive_loss_fraction": old_share,
                    "repair_positive_loss_fraction": repaired, "positive_loss_fraction": positive,
                    "repair_transfer_to_expert_loss_fraction": transferred[selected].sum().item() / global_scenes,
                    "fraction_of_positive_weight": positive / positive_total if positive_total else 0.,
                    "unsafe_loss_fraction": negative, "total_loss_fraction": positive + negative,
                }
            repair_metrics["repair_by_safe_count"] = group_metrics
    if event_windows:
        if world > 1:
            dist.all_reduce(event_stats)
        dac_rows, dac_frames, outside, span_sum = event_stats.tolist()
        repair_metrics.update(negative_event_window_candidates=global_negatives,
                              dac_failed_candidates=int(dac_rows), dac_offroad_frames=int(dac_frames),
                              dac_offroad_frames_outside_window=int(outside),
                              dac_offroad_fraction_outside_window=outside / dac_frames if dac_frames else None,
                              dac_mean_longest_offroad_span_s=span_sum / dac_rows if dac_rows else None)
    return {
        "scenes_in_round": global_scenes, "candidates_in_round": total,
        "rollout_mean_pdm": mean, "rollout_pdm_std": math.sqrt(max(0.0, square_sum / total - mean ** 2)),
        "rollout_oracle_mean": best_sum / global_scenes, "rollout_good_fraction": good_count / total,
        "rollout_hit_fraction": hit_count / global_scenes, "zero_pdm_candidates": int(zeros),
        "rollout_safe_fraction": 1 - global_negatives / total, "all_unsafe_scenes": int(all_unsafe),
        "unsafe_candidates": global_negatives, "qualified_old_candidates": int(old_count),
        "qualified_old_scenes": int(old_scenes), "safe_unselected_candidates": total - global_negatives - int(old_count),
        "expert_scored_scenes": global_scenes, "expert_scenes": int(expert_count),
        "expert_only_scenes": int(expert_only), "old_only_scenes": int(old_only),
        "expert_and_old_scenes": int(old_scenes - old_only), "no_positive_scenes": int(no_positive),
        "unsafe_loss_fraction": negative_mass_sum / total, "old_positive_loss_fraction": old_mass_sum / total,
        "expert_loss_fraction": expert_mass_sum / total, **repair_metrics, **metrics,
    }


def optimize_round(args, agent, policy, current, old, scorer, index, tokens, rank, world, device, optimizer):
    if getattr(args, "training_scheme", "legacy") in SCHEME_B_MODES:
        return optimize_scheme_b(args, agent, policy, current, old, scorer, index, tokens, rank, world, device, optimizer)
    # Each scene stays on one rank. Its K rewards define one preference group;
    # the scene encoding is stored only once and indexed lazily per microbatch.
    safety_aux_weight = getattr(args, "safety_aux_weight", 0.0)
    local_tokens = tokens[rank::world]
    total = len(tokens) * args.num_candidates
    rows = None
    rollout_stats = torch.zeros(21, dtype=torch.float64, device=device)
    if local_tokens:
        scene, ego, terminal, reward, good, safe, expert_ids, experts = collect(
            agent, old, scorer, index, local_tokens, args, device)
        base, scale = reward_weights(reward, args.scale_floor, args.std_factor, absolute_bounds=args.absolute_bounds)
        # Center and scale only the K genuine rollouts. Append one positive target
        # per triggered scene, reserving its share without changing any scene's total mass.
        k = args.num_candidates
        candidate_mass, rare_eligible, safe_high = rare_good_multipliers(
            reward, safe, args.rare_good_loss_share, args.rare_good_max_safe)
        rare_boosted = (candidate_mass > 1).any(1)
        preference = base
        safety_active = torch.zeros_like(rare_eligible)
        if safety_aux_weight:
            preference, candidate_mass, safety_active = safety_aux_coefficients(base, safe, safety_aux_weight)
        candidate_mass[expert_ids] *= 1 - args.expert_loss_weight
        expert_mass = base.new_full((len(expert_ids),), k * args.expert_loss_weight)
        multipliers = torch.cat((candidate_mass.flatten(), expert_mass))
        weights = torch.cat((preference.flatten(), torch.ones_like(expert_mass)))
        row_scene_ids = torch.cat((torch.arange(len(local_tokens)).repeat_interleave(k), expert_ids))
        terminal = torch.cat((terminal.flatten(0, 1), experts))
        rows = (scene, ego, terminal, row_scene_ids, weights, multipliers)
        pdm = reward.double()
        rollout_stats = torch.stack([
            pdm.sum(), pdm.square().sum(), pdm.max(1).values.sum(), good.sum(), good.any(1).sum(),
            (reward == 0).sum(), (base.double() - 0.5).abs().sum(), scale.sum(), (scale == args.scale_floor).sum(),
            (~(safe & (reward > HIGH_PDM)).any(1)).sum() * int(args.expert_loss_weight > 0),
            expert_ids.new_tensor(len(expert_ids)), (~safe.any(1)).sum(), (~safe[expert_ids].any(1)).sum(),
            (multipliers.double() * (2 * weights.double() - 1).abs()).sum(),
            rare_eligible.sum(), safe_high[rare_eligible].sum(), rare_boosted.sum(), safe_high[rare_boosted].sum(),
            safe.sum(), safety_active.sum(), safety_active[expert_ids].sum(),
        ]).to(device)
    metrics = update_from_rows(args, policy, current, old, rows, world, device, optimizer, total)
    if world > 1:
        dist.all_reduce(rollout_stats)
    (reward_sum, square_sum, best_sum, good_count, hit_count, zeros, deviation, scale_sum, floor_count,
     scored, expert_count, all_unsafe_count, expert_no_safe, coefficient_sum, rare_eligible_count,
     eligible_high_count, rare_active, boosted_high_count, safe_count, safety_aux_scenes,
     safety_aux_expert_scenes) = rollout_stats.tolist()
    total_rows = total + int(expert_count)
    if metrics["training_candidates_in_round"] != total_rows:
        raise RuntimeError("Round accumulation did not consume all rollout and expert rows")
    mean = reward_sum / total
    boost_fraction = args.rare_good_loss_share * rare_active / len(tokens)
    added_fraction = boost_fraction - boosted_high_count / total
    return {"scenes_in_round": len(tokens), "candidates_in_round": total, "rollout_mean_pdm": mean,
            "rollout_pdm_std": math.sqrt(max(0.0, square_sum / total - mean ** 2)),
            "rollout_oracle_mean": best_sum / len(tokens), "rollout_good_fraction": good_count / total,
            "rollout_hit_fraction": hit_count / len(tokens), "zero_pdm_candidates": int(zeros),
            "mean_abs_weight_deviation": deviation / total, "reward_scale": scale_sum / len(tokens),
            "reward_scale_floor_fraction": floor_count / len(tokens),
            "expert_scored_scenes": int(scored), "expert_scenes": int(expert_count),
            "expert_no_safe_candidate_scenes": int(expert_no_safe),
            "expert_loss_fraction": args.expert_loss_weight * expert_count / len(tokens),
            "rare_good_eligible_scenes": int(rare_eligible_count), "rare_good_scenes": int(rare_active),
            "rare_good_candidates": int(boosted_high_count), "rare_good_loss_fraction": boost_fraction,
            "rare_good_eligible_high_loss_fraction": eligible_high_count / total + added_fraction,
            "rare_good_added_loss_fraction": added_fraction,
            "rollout_safe_fraction": safe_count / total, "safety_aux_scenes": int(safety_aux_scenes),
            "safety_aux_expert_scenes": int(safety_aux_expert_scenes),
            "safety_aux_loss_fraction": (safety_aux_weight
                                         * (safety_aux_scenes - args.expert_loss_weight * safety_aux_expert_scenes)
                                         / len(tokens)),
            "all_unsafe_scenes": int(all_unsafe_count), "mean_abs_weighted_preference_coefficient": coefficient_sum / total,
            **metrics}


@contextmanager
def rank_zero_io(rank, world):
    """Make filesystem failures on the writer visible to every rank before continuing."""
    failure = [None]
    try:
        yield rank == 0
    except Exception as exc:
        if world == 1:
            raise
        failure[0] = f"{type(exc).__name__}: {exc}"
    if world > 1:
        dist.broadcast_object_list(failure, src=0)
    if failure[0] is not None:
        raise RuntimeError(f"Training output operation failed: {failure[0]}")


def lock_run_directory(output, resume, cleanup):
    import fcntl

    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    fd = os.open(output, os.O_RDONLY)
    cleanup.callback(os.close, fd)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError(f"Another trainer is writing to {output}") from exc


def prepare_resume_history(output, completed, continue_training):
    for checkpoint in output.glob("round_*.ckpt"):
        suffix = checkpoint.stem.removeprefix("round_")
        if suffix.isdigit() and int(suffix) > completed:
            raise ValueError(f"A later checkpoint already exists in this run: {checkpoint}")

    journal = output / "rounds.jsonl"
    data = journal.read_bytes()
    end = 0
    for expected_id in range(1, completed + 1):
        newline = data.find(b"\n", end)
        if newline < 0 or json.loads(data[end:newline]).get("round") != expected_id:
            raise ValueError(f"{journal} is missing the committed record for round {expected_id}")
        end = newline + 1
    if end < len(data) and continue_training:
        # Lines after the checkpoint can also be incomplete after an interrupted append.
        # Preserve the previous journal before replaying its uncheckpointed rounds.
        with tempfile.NamedTemporaryFile(dir=output, prefix="rounds.interrupted.", suffix=".jsonl",
                                         delete=False) as backup:
            backup.write(data)
            backup.flush()
            os.fsync(backup.fileno())
        with atomic_output(journal) as handle:
            handle.write(data[:end])
        print(f"Archived uncheckpointed round history in {backup.name}", flush=True)


def train(args):
    with ExitStack() as cleanup:
        _train(args, cleanup)


def _train(args, cleanup):
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda", local_rank) if args.device == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo", timeout=timedelta(minutes=60))
    torch.manual_seed(args.seed)
    random.seed(args.seed + rank)
    np.random.seed((args.seed + rank) % 2**32)
    index = load_train_index(args.data_root, args.metric_cache)
    pool = sorted(index)
    if not pool:
        raise ValueError("Empty train split")
    digest = hashlib.sha256("\n".join(pool).encode()).hexdigest()
    if world > 1:
        digests = [None] * world
        dist.all_gather_object(digests, digest)
        if len(set(digests)) != 1:
            raise ValueError("Ranks loaded different training scene pools")
    rounds_per_epoch = math.ceil(len(pool) / args.scenes_per_round)
    total_rounds = args.rounds if args.epochs is None else args.epochs * rounds_per_epoch
    output = args.output_dir.resolve()
    resume = getattr(args, "resume_from", None)
    if resume is not None:
        resume = resume.resolve()
        if resume.parent != output:
            raise ValueError("--output-dir must be the run directory containing --resume-from")
    metadata = {key: str(v.resolve()) if isinstance(v, Path) else v for key, v in vars(args).items()}
    metadata.update(rounds=total_rounds, rounds_per_epoch=rounds_per_epoch, world_size=world,
                    training_scenes=len(pool), train_token_sha256=digest, inference_steps=8,
                    update_mode="round", safety_criterion="nc == 1 and dac == 1 and ttc == 1")
    if getattr(args, "training_scheme", "legacy") in SCHEME_B_MODES:
        for key in ("scale_floor", "std_factor", "absolute_bounds", "expert_loss_weight", "safety_aux_weight",
                    "rare_good_loss_share", "rare_good_max_safe"):
            metadata.pop(key, None)
        metadata.update(candidate_selection="all_qualifying", reward_mode="binary", negative_round_share=0.60,
                        expert_positive_scene_share=0.20, old_positive_scene_share=0.20,
                        positive_fallback="single available source takes 0.40; no source takes zero",
                        old_selection="safe, PDMS >= expert + .01, EP >= expert, 41-frame adaptive clearance, "
                                      "terminal margin/route/heading with terminal trend veto")
        if args.training_scheme in ROAD_REPAIR_SCHEMES:
            metadata.update(repair_family="road direction", repair_horizon_seconds=5,
                            repair_clearance="whole footprint covered, margin >= clip(GT - .01 m, 0, .30 m)",
                            repair_ranking="last-second and endpoint vehicle-center distances + "
                                           "10m * (heading error + outward drift angle) in radians",
                            repair_selection="best ranked 4s-valid repair passing the 1s route continuation",
                            repair_negative_mask="same encoded XY increment and heading-change weights as repair")
            if args.training_scheme == ALL_SCENE_REPAIR:
                for key in ("expert_positive_scene_share", "old_positive_scene_share"):
                    metadata.pop(key)
                metadata.update(repair_scope="every DAC-only failure with a safe expert",
                                repair_horizon_seconds=4, repair_selection="best 4s-valid variant per seed",
                                positive_round_share=.40, positive_scene_weights=POSITIVE_SCENE_WEIGHTS,
                                positive_type_weights=POSITIVE_TYPE_WEIGHTS,
                                positive_allocation="eligible scene coefficient, weighted available types, "
                                                    "equal base mass per trajectory of each type",
                                repair_weight_discount="continuous max(0.1, 1 - 10 * max(0, expert_PDMS - repair_PDMS)); "
                                                       "PDMS on [0,1], transfer withheld mass to the same expert, r=1",
                                repair_tracking_error="absolute rear-axle error along planned waypoint normal at "
                                                      "0.5s and 1s, mean over accepted repair candidates in metres",
                                positive_fallback="exclude scenes without positives; empty round pools carry zero weight")
                if getattr(args, "fast_repair_search", False):
                    metadata["repair_selection"] = "best 4s-valid repair among 64 diverse + 64 nearby; exhaust on first-stage miss"
                if getattr(args, "event_repair_search", False):
                    metadata.update(repair_scope="all unsafe candidates with safe expert and eligible route",
                                    repair_family="DAC-only fast road repair; NC/TTC lateral, retiming and combined",
                                    repair_selection="failure-conditioned shortlist with fallback on unresolved seeds",
                                    dynamic_progress="4s >= max(1.0m, 0.8 * expert route progress); "
                                                     "if expert 3-4s >= 0.5m then require repair 3-4s >= 0.5m",
                                    dac_progress="4s >= seed route progress - 0.20m",
                                    rollout_references="batched native-equivalent interpolation")
                if getattr(args, "negative_event_windows", False):
                    metadata.update(repair_negative_mask="first-failure windows for every unsafe seed, paired or unpaired",
                                    negative_window_seconds=list(NEGATIVE_EVENT_WINDOW_SECONDS), negative_window_merge="union",
                                    negative_window_channels="equal", repair_positive_mask="encoded repair change")
            else:
                metadata.update(repair_share_per_accepted_scene=0.10, expert_share_per_accepted_scene=0.30)
    else:
        metadata.update(reward_scale_mode="scene", zero_pdm_negative=True, candidate_selection="all",
                    high_pdm_strict_gt=HIGH_PDM, low_pdm_strict_lt=LOW_PDM,
                    high_reward_floor=HIGH_REWARD_FLOOR, low_reward_ceiling=LOW_REWARD_CEILING,
                    safety_aux_max_safe=SAFETY_AUX_MAX_SAFE,
                    safety_aux_group_share=args.safety_aux_weight / 2,
                    rare_good_criterion=f"1 to {args.rare_good_max_safe} safe rollouts, fewer than K, "
                                        "including at least one with PDMS > 0.90",
                    rare_good_high_share="max(rare_good_loss_share, safe_high_count / K)",
                    expert_trigger="no safe rollout PDMS > 0.90, expert safe, and expert beats every safe rollout")
    with rank_zero_io(rank, world) as writer:
        if writer:
            lock_run_directory(output, resume is not None, cleanup)
    checkpoint = load_training_checkpoint(resume, metadata) if resume is not None else None
    completed = checkpoint["global_step"] if checkpoint is not None else 0
    if completed > total_rounds:
        raise ValueError(f"Checkpoint already finished round {completed}; target is {total_rounds}")
    native_source = resume if resume is not None else args.base_checkpoint
    agent = load_agent(args.agent_config, native_source, device).eval().requires_grad_(False)
    current = agent._drivor_model.fm_generator.requires_grad_(True)
    if current.inference_steps != 8 or current.num_candidates != args.num_candidates:
        raise ValueError("NFT must use the base FM1 8-step sampling and configured proposal count")
    old = copy.deepcopy(current).eval().requires_grad_(False)
    policy = NFTPolicy(current, old, args.beta)
    if world > 1:
        policy = DistributedDataParallel(policy, device_ids=[local_rank] if device.type == "cuda" else None,
                                         broadcast_buffers=False)
    optimizer = torch.optim.AdamW(current.parameters(), lr=args.lr, weight_decay=0)
    scorer = make_reward(args.metric_cache, args.reward_workers,
                         fast_repair_search=getattr(args, "fast_repair_search", False),
                         event_repair_search=getattr(args, "event_repair_search", False))
    if checkpoint is not None:
        restore_training_checkpoint(checkpoint, current, old, optimizer, device, rank)
        del checkpoint
    with rank_zero_io(rank, world) as writer:
        if writer:
            if resume is not None:
                prepare_resume_history(output, completed, completed < total_rounds)
            if completed < total_rounds:
                with atomic_output(output / "config.json") as handle:
                    handle.write((json.dumps(metadata, indent=2) + "\n").encode("utf-8"))
                print(json.dumps(metadata), flush=True)
            if resume is not None:
                print(f"Restored round {completed} from {resume}; target round {total_rounds}", flush=True)

    for round_id in range(completed + 1, total_rounds + 1):
        epoch, slot = divmod(round_id - 1, rounds_per_epoch)
        if round_id == completed + 1 or slot == 0:
            order = list(pool)
            random.Random(f"fm1-nft/scenes/{args.seed}/{epoch}").shuffle(order)
        start = slot * args.scenes_per_round
        tokens = order[start:start + args.scenes_per_round]
        torch.manual_seed(args.seed + 100003 * round_id + rank)
        round_start = time.monotonic()
        metrics = optimize_round(args, agent, policy, current, old, scorer, index, tokens, rank, world, device, optimizer)
        metrics["round_compute_seconds"] = time.monotonic() - round_start
        save_round = round_id in args.save_rounds or round_id == total_rounds
        rng_states = gather_rng_states(device) if save_round else None
        with rank_zero_io(rank, world) as writer:
            if writer:
                record = {"round": round_id, "epoch": epoch + 1, "scene_offset_start": start,
                          "scene_offset_end": start + len(tokens), **metrics}
                line = json.dumps(record, allow_nan=False)
                with (output / "rounds.jsonl").open("a", encoding="utf-8") as journal:
                    journal.write(line + "\n")
                    if save_round:
                        journal.flush()
                        os.fsync(journal.fileno())
                if save_round:
                    path = output / f"round_{round_id:03d}.ckpt"
                    payload = make_checkpoint(native_source, current, round_id, epoch, metadata)
                    payload["nft_training_state"] = training_state(old, optimizer, rng_states)
                    save_checkpoint(path, payload)
                    del payload
                    print(f"Saved {path}", flush=True)
                print(line, flush=True)


def main():
    try:
        train(arguments())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

