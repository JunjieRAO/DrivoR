"""Experiment A: NFT on native four-draw mixed goals, with only the FM DiT trainable."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from dataclasses import dataclass
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist

from navsim.agents.drivoR.fm_goal_nft_model import (
    get_native_goals, goal_nft_loss, prepare_goal_generators, sample_fixed_goals,
)
from navsim.agents.drivoR import fm_goal_online_scorer as online_scoring
from navsim.agents.drivoR import fm_goal_multilabel as multilabel
from navsim.agents.drivoR import fm_goal_adaptive_rescue as adaptive
from navsim.agents.drivoR.fm_goal_training_scorer import TrainingFMGoalNFTScorer
from navsim.agents.drivoR.fm_goal_scene_sampling import scene_token_record, shuffled_scene_rounds
from navsim.agents.drivoR import fm_goal_planning_rescue as planning
from navsim.agents.drivoR.fm_nft_checkpoint import (
    gather_rng_states, load_training_checkpoint, restore_training_checkpoint, training_state,
)
from navsim.agents.drivoR.fm_nft_runtime import (
    NEGATIVE_EVENT_WINDOW_SECONDS, expert_poses_batch, load_agent, load_train_index, scene_features_batch, scene_inputs,
)
from navsim.planning.script.run_training_drivor_fm1_nft import (
    atomic_output, lock_run_directory, make_checkpoint, prepare_resume_history,
    rank_zero_io, save_checkpoint, update_old,
)


GROUPS = ("0", "1-4", "5-16", "17-64")
DRAWS = 4
RESCUE_DRAWS = 12
ADAPTIVE_DRAWS = 20
ADAPTIVE_BUDGETS = tuple(range(DRAWS, ADAPTIVE_DRAWS + 1, DRAWS))
TRIGGER_TYPES = ("all_negative", "mixed_no_positive")
RESCUE_GROUPS = GROUPS[:3]
PACK_FIELDS = ("safe", "positive", "negative", "pdm", "ep", "first_failure_s")
POSITIVE_FAILURE_REASONS = (
    "route_projection", "negative_goal_progress", "short_endpoint",
    "plan_heading", "plan_endpoint", "comfort",
)
# Upper-inclusive distance bins: 1 cm up to 5 m, with wider intervals in the far tail.
ABS_PROGRESS_ERROR_UPPER_M = np.asarray((
    *range(1, 501), *range(510, 2001, 10), *range(2100, 10001, 100), 20000, 50000, 100000,
)) / 100.
LONG_GOAL_POPULATIONS = ("all", "positive", "active_positive")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base-checkpoint", "agent-config", "data-root", "metric-cache", "pools", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--allow-partial-pools", action="store_true", help="Use a navtrain subset for a smoke test")
    parser.add_argument("--scene-quotas", type=int, nargs=4, default=[8, 24, 32, 64], metavar=("H0", "H1", "H2", "CONTROL"))
    parser.add_argument("--online-scorer", action="store_true",
                        help="Separately adapt the five scorer heads on one native draw per goal")
    parser.add_argument("--full-scorer-component-rank", action="store_true",
                        help="Train the whole score path and add within-scene NC/DAC/TTC/EP ranking")
    parser.add_argument("--full-scorer-absolute", action="store_true",
                        help="Update the full scorer path with the five absolute targets only")
    parser.add_argument("--offline-goal-library", type=Path,
                        help="Root containing the token index and per-log NAVSIM goal shards")
    parser.add_argument("--goal-targets", choices=("static", "rotating"), default="static")
    parser.add_argument("--goal-lr", type=float, default=1e-5)
    parser.add_argument("--goal-diversity-weight", type=float, default=0.)
    parser.add_argument("--scene-sampling", choices=("independent", "shuffled_cycles"), default="independent",
                        help="Shuffle each bucket without replacement until it is exhausted")
    parser.add_argument("--goal-caps", type=int, nargs=4, default=[64, 32, 32, 16])
    parser.add_argument("--active-floor", type=int, default=32)
    parser.add_argument("--winner-replay-weight", type=float, default=0.,
                        help="Mix native winner supervised replay over every scheduled scene into experiment A")
    parser.add_argument("--positive-endpoint-weight", type=float, default=0.,
                        help="Endpoint dead-zone penalty on positive NFT rows")
    parser.add_argument("--winner-distance-weighting", choices=("none", "linear_1m_2m"), default="none",
                        help="Weight winner replay by its physical XY distance to the expert endpoint")
    parser.add_argument("--rescue-draws", type=int, choices=(0, RESCUE_DRAWS, ADAPTIVE_DRAWS), default=0,
                        help="Extra candidate budget per triggered goal in the first three difficulty groups")
    parser.add_argument("--rescue-strategy", choices=("independent", "planning", "random", "adaptive"), default="independent")
    parser.add_argument("--sampling-steps", type=int, choices=(4, 8), default=8,
                        help="Euler updates for each FM rollout and scorer candidate; each trajectory has eight poses")
    parser.add_argument("--rescue-fork-step", type=int, choices=planning.FORK_STEPS, default=planning.FORK_STEP,
                        help="Native Euler updates completed before the planning intervention (default 4)")
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--save-rounds", type=int, nargs="+", default=[25, 50, 100])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rollout-batch-size", type=int, default=2, help="Scenes per encoder/scorer batch on each rank")
    parser.add_argument("--minibatch-size", type=int, default=32, help="Local denoiser loss rows per gradient microbatch")
    parser.add_argument("--reward-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--ema-decay", type=float, default=.9)
    parser.add_argument("--beta", type=float, default=1.)
    parser.add_argument("--max-grad-norm", type=float, default=1.)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.full_scorer_absolute and (not args.online_scorer or args.full_scorer_component_rank):
        parser.error("--full-scorer-absolute requires the online scorer with component ranking disabled")
    if not math.isfinite(args.goal_lr) or args.goal_lr <= 0 or not math.isfinite(args.goal_diversity_weight) or args.goal_diversity_weight < 0:
        parser.error("Multi-goal learning rate must be positive and diversity weight nonnegative")
    if not args.offline_goal_library and (args.goal_targets != "static" or args.goal_diversity_weight):
        parser.error("--goal-targets rotating and --goal-diversity-weight require --offline-goal-library")
    if args.full_scorer_component_rank and not args.online_scorer:
        parser.error("--full-scorer-component-rank requires --online-scorer")
    if min(args.scene_quotas) < 0 or sum(args.scene_quotas) == 0:
        parser.error("Scene quotas must be nonnegative and request at least one scene")
    if min(args.goal_caps) < 1 or max(args.goal_caps) > 64:
        parser.error("Each goal cap must be in [1, 64]")
    if min(args.rounds, args.rollout_batch_size, args.minibatch_size, args.active_floor, *args.save_rounds) < 1:
        parser.error("Round counts, batch sizes and denominator floor must be positive")
    if args.reward_workers < 0 or not 0 <= args.ema_decay < 1:
        parser.error("Expected nonnegative workers and EMA decay in [0,1)")
    if not 0 <= args.winner_replay_weight <= 1:
        parser.error("--winner-replay-weight must be in [0,1]")
    if not math.isfinite(args.positive_endpoint_weight) or args.positive_endpoint_weight < 0:
        parser.error("--positive-endpoint-weight must be finite and nonnegative")
    if args.winner_distance_weighting != "none" and not args.winner_replay_weight:
        parser.error("--winner-distance-weighting requires positive --winner-replay-weight")
    if args.rescue_strategy == "adaptive" and (args.rescue_draws != ADAPTIVE_DRAWS or args.rescue_fork_step != 7):
        parser.error("Adaptive rescue requires --rescue-draws 20 --rescue-fork-step 7")
    if args.rescue_draws == ADAPTIVE_DRAWS and args.rescue_strategy != "adaptive":
        parser.error("--rescue-draws 20 requires --rescue-strategy adaptive")
    if args.rescue_strategy in ("planning", "random") and not args.rescue_draws:
        parser.error("A paired branch strategy requires --rescue-draws 12")
    if args.rescue_strategy in ("planning", "random", "adaptive") and not planning.valid_fork(
            args.sampling_steps, args.rescue_fork_step):
        parser.error("Paired branching supports 4 steps/fork 3 or 8 steps/fork 4 or 7")
    if args.rescue_strategy == "independent" and args.rescue_fork_step != planning.FORK_STEP:
        parser.error("--rescue-fork-step requires a paired branch strategy")
    if not all(math.isfinite(x) and x > 0 for x in (args.lr, args.beta, args.max_grad_norm)):
        parser.error("Invalid optimizer or loss settings")
    return args


def bucket(count):
    if count == 0:
        return GROUPS[0]
    if count <= 4:
        return GROUPS[1]
    if count <= 16:
        return GROUPS[2]
    return GROUPS[3]


def read_pools(path, index, quotas, allow_partial):
    pools = {g: [] for g in GROUPS}
    expected = set(index)
    seen = set()
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            token = row["token"]
            count = int(row["baseline_safe"])
            group = row["group"]
            passing = int(row["passing_goals"])
            eligible = int(row["eligible_goals"])
            if (token in seen or token not in expected or not 0 <= count <= 64 or group != bucket(count)
                    or not 0 <= eligible <= passing <= 64):
                raise ValueError(f"Invalid frozen navtrain screening row: {row}")
            seen.add(token)
            if eligible:
                pools[group].append(token)
    if not allow_partial and seen != expected:
        raise ValueError(f"Frozen screening covers {len(seen)} of {len(expected)} navtrain scenes")
    for group, quota in zip(GROUPS, quotas):
        pools[group].sort()
        if quota > len(pools[group]):
            raise ValueError(f"{group} requires {quota} distinct scenes, pool contains {len(pools[group])}")
    return pools


def sample_round(pools, quotas, seed, round_id):
    rng = random.Random(f"drivor-goal-nft-a/{seed}/round/{round_id}")
    selected = [(token, group) for group, quota in zip(GROUPS, quotas)
                for token in rng.sample(pools[group], quota)]
    rng.shuffle(selected)
    return selected


def failure_component_weights(first_s):
    """First NC/DAC/TTC windows on the scorer's 100 ms grid; normalize each negative once."""
    dt = .1
    first_s = np.asarray(first_s, dtype=np.float64)
    if (first_s.ndim != 2 or first_s.shape[1] != 3 or np.any(np.isnan(first_s))
            or not np.all(np.isfinite(first_s).any(axis=1))):
        raise ValueError("Each selected negative needs at least one first failure time")
    finite = first_s[np.isfinite(first_s)]
    if np.any(finite < 0) or np.any(finite > 4 + 1e-6) or not np.allclose(finite / dt, np.rint(finite / dt)):
        raise ValueError("Invalid first failure time on the 4 s simulator grid")
    ticks = np.rint(first_s / dt)[:, :, None]
    left, right = np.rint(np.asarray(NEGATIVE_EVENT_WINDOW_SECONDS) / dt)
    frame = np.arange(40)
    union = ((ticks + left <= frame) & (frame < ticks + right)).any(axis=1)
    bins = union.reshape(-1, 8, 5).sum(axis=2)
    if (bins.sum(axis=1) == 0).any():
        raise ValueError("Empty negative event window")
    weights = torch.tensor(bins / bins.sum(axis=1, keepdims=True), dtype=torch.float32)
    return weights[:, :, None].expand(-1, -1, 4) / 4


@dataclass
class MixedRows:
    scene: torch.Tensor
    ego: torch.Tensor
    source: torch.Tensor
    slot: torch.Tensor
    raw_goals: torch.Tensor
    terminals: torch.Tensor
    rewards: torch.Tensor
    weights: torch.Tensor
    masks: torch.Tensor


def record_positive_rejections(scores, stats):
    """Count overlapping failures and exact single-gate gains for this scene's sampled goals."""
    safe = np.asarray(scores["safe"], dtype=bool).reshape(-1, DRAWS)
    positive = np.asarray(scores["positive"], dtype=bool).reshape(safe.shape)
    masks = scores["positive_failure_masks"]
    if set(masks) != set(POSITIVE_FAILURE_REASONS):
        raise ValueError(f"Unexpected positive failure masks: {tuple(masks)}")

    failures = np.stack([masks[reason] for reason in POSITIVE_FAILURE_REASONS])
    valid = np.asarray(scores["positive_relaxation_valid"])
    if (failures.shape != (len(POSITIVE_FAILURE_REASONS), safe.size) or failures.dtype != np.bool_
            or valid.shape != (safe.size,) or valid.dtype != np.bool_):
        raise ValueError("Expected boolean positive diagnostics for every sampled trajectory")
    failures = failures.reshape(len(POSITIVE_FAILURE_REASONS), *safe.shape)
    fail_count = failures.sum(axis=0)
    if not np.array_equal(positive, safe & (fail_count == 0)):
        raise ValueError("Positive labels disagree with the per-gate rejection diagnostics")

    rejected = safe & ~positive
    has_negative = (~safe).any(axis=1)
    mixed_rejected = rejected & has_negative[:, None]
    stats["rejected_safe_draws"] += int(rejected.sum())
    stats["mixed_rejected_safe_draws"] += int(mixed_rejected.sum())
    has_positive = positive.any(axis=1)
    scene_already_active = (has_positive & has_negative).any()
    # A new pair needs an existing unsafe draw and a safe draw failing only this gate.
    # An undefined measurement cannot establish that the goal would qualify.
    recoverable = mixed_rejected & ~has_positive[:, None] & (fail_count == 1) & valid.reshape(safe.shape)
    for reason, failed in zip(POSITIVE_FAILURE_REASONS, failures, strict=True):
        new_goals = (recoverable & failed).any(axis=1)
        stats[(reason, "safe_draws")] += int((rejected & failed).sum())
        stats[(reason, "mixed_safe_draws")] += int((mixed_rejected & failed).sum())
        stats[(reason, "extra_active_goals_if_removed")] += int(new_goals.sum())
        stats[(reason, "extra_active_scenes_if_removed")] += int(not scene_already_active and new_goals.any())


def record_long_goal_progress(scores, stats):
    """Observe simulated progress independently of labels, using mergeable fixed-size histograms."""
    observation = scores["long_goal_progress"]
    moving = np.asarray(observation["moving"])
    error = np.asarray(observation["error_m"], dtype=np.float64)
    tolerance = np.asarray(observation["tolerance_m"], dtype=np.float64)
    safe = np.asarray(scores["safe"], dtype=bool)
    positive = np.asarray(scores["positive"], dtype=bool)
    if (moving.dtype != np.bool_ or moving.ndim != 1
            or not (error.shape == tolerance.shape == safe.shape == positive.shape == moving.shape)):
        raise ValueError("Expected one moving-goal flag, signed error and tolerance per sampled trajectory")
    has_negative = (~safe).reshape(-1, DRAWS).any(axis=1).repeat(DRAWS)
    valid = np.isfinite(error) & np.isfinite(tolerance) & (tolerance >= 0.)
    long_positive = moving & positive
    for scope, included in (("all", moving), ("positive", long_positive), ("active_positive", long_positive & has_negative)):
        measured = included & valid
        observed = error[measured]
        absolute = np.abs(observed)
        stats[(scope, "long_draws")] += int(included.sum())
        stats[(scope, "valid_draws")] += len(observed)
        stats[(scope, "undershoot_draws")] += int((observed < -tolerance[measured]).sum())
        stats[(scope, "overshoot_draws")] += int((observed > tolerance[measured]).sum())
        stats[(scope, "signed_error_sum")] += float(observed.sum())
        stats[(scope, "abs_error_sum")] += float(absolute.sum())
        indices, frequencies = np.unique(np.searchsorted(ABS_PROGRESS_ERROR_UPPER_M, absolute), return_counts=True)
        for index, frequency in zip(indices, frequencies, strict=True):
            stats[(scope, "abs_error_bin", int(index))] += int(frequency)


def pack_active_goals(scene, ego, goals, slots, terminal, scores, stats, *, adaptive_draws=False):
    """Within each active scene: equal goal masses, then 1:1 signs, then equal same-sign draws."""
    slots = np.asarray(slots, dtype=np.int64)
    goal_ids, inverse, sizes = np.unique(slots, return_inverse=True, return_counts=True)
    permitted = (DRAWS, *(DRAWS + k for k in ADAPTIVE_BUDGETS)) if adaptive_draws else (DRAWS, DRAWS + RESCUE_DRAWS)
    if (slots.ndim != 1 or not len(slots) or not np.isin(sizes, permitted).all()
            or np.any(slots < 0) or np.any(slots >= len(goals))
            or np.count_nonzero(slots[1:] != slots[:-1]) + 1 != len(goal_ids)):
        raise ValueError(f"Each sampled native slot must have one contiguous group with a supported size {permitted}")
    pos = np.asarray(scores["positive"], dtype=bool)
    neg = np.asarray(scores["negative"], dtype=bool)
    safe = np.asarray(scores["safe"], dtype=bool)
    if pos.shape != slots.shape or neg.shape != slots.shape or (pos & neg).any() or not np.array_equal(neg, ~safe):
        raise ValueError("Inconsistent full-trajectory safety/quality labels")
    p = np.bincount(inverse[pos], minlength=len(sizes))
    n = np.bincount(inverse[neg], minlength=len(sizes))
    active = (p > 0) & (n > 0)
    count = int(active.sum())
    stats.update(sampled_goals=len(goal_ids), draws=len(slots), safe_draws=int(safe.sum()),
                 positive_draws=int(pos.sum()), all_unsafe_goals=int((n == sizes).sum()),
                 all_safe_goals=int((n == 0).sum()), mixed_no_positive_goals=int(((n > 0) & (n < sizes) & (p == 0)).sum()),
                 active_goals=count, active_scenes=int(count > 0),
                 sum_pdm=float(np.asarray(scores["pdm"]).sum()), sum_ep=float(np.asarray(scores["ep"]).sum()))
    if not count:
        return None
    keep = active[inverse] & (pos | neg)
    weights = .5 / count * (pos / np.maximum(p[inverse], 1) + neg / np.maximum(n[inverse], 1))
    weights = weights[keep]
    rewards = pos[keep]
    if not (np.isclose(weights[rewards].sum(), .5) and np.isclose(weights[~rewards].sum(), .5)):
        raise ValueError("Per-scene positive and negative loss mass must each be 0.5")
    stats.update(active_positive_draws=int(rewards.sum()), active_negative_draws=int((~rewards).sum()))
    masks = torch.full((len(weights), 8, 4), 1 / 32, dtype=torch.float32)
    masks[~rewards] = failure_component_weights(np.asarray(scores["first_failure_s"])[keep][~rewards])
    return (scene, ego, torch.as_tensor(slots[keep]), goals, terminal[keep], torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(weights, dtype=torch.float32), masks)


def rescue_noise(seed, round_id, token, slot, draws, device, dtype):
    key = f"drivor-independent-rescue-v1/{seed}/{round_id}/{token}/{int(slot)}".encode()
    private_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % (2**63-1)
    rng = torch.Generator(device=device).manual_seed(private_seed)
    return torch.randn(draws, 8, 4, generator=rng, device=device, dtype=dtype)


def record_initial_four(initial_slots, initial_scores, stats):
    raw = np.asarray(initial_slots).reshape(-1, DRAWS)
    safe = np.asarray(initial_scores["safe"], dtype=bool).reshape(raw.shape)
    positive = np.asarray(initial_scores["positive"], dtype=bool).reshape(raw.shape)
    active = positive.any(axis=1) & (~safe).any(axis=1)
    for key, value in dict(goals=len(raw), draws=safe.size, safe_draws=safe.sum(), positive_draws=positive.sum(),
                           all_unsafe_goals=(~safe.any(axis=1)).sum(), active_goals=active.sum(),
                           active_scenes=active.any()).items():
        stats[("initial_four", key)] += int(value)
    return raw, safe, positive, active


def record_rescue(initial_slots, initial_scores, extra_slots, extra_scores, stats):
    """Per-scene nested +4/+8/+12 outcomes. A safe but neutral draw does not recover a pair."""
    raw, safe, _, active = record_initial_four(initial_slots, initial_scores, stats)
    extra = np.asarray(extra_slots).reshape(-1, RESCUE_DRAWS)
    stats[("rescue", "trigger_goals")] += len(extra)
    stats[("rescue", "trigger_scenes")] += int(bool(len(extra)))
    stats[("rescue", "draws")] += extra.size
    if not len(extra):
        return
    if not np.array_equal(extra, np.repeat(raw[~safe.any(axis=1), :1], RESCUE_DRAWS, axis=1)):
        raise ValueError("Extra draws must correspond exactly to all initially four-unsafe selected slots")
    add_positive = np.asarray(extra_scores["positive"], dtype=bool).reshape(extra.shape)
    add_safe = np.asarray(extra_scores["safe"], dtype=bool).reshape(extra.shape)
    stats[("rescue", "safe_draws")] += int(add_safe.sum())
    stats[("rescue", "positive_draws")] += int(add_positive.sum())
    for k in (4, 8, 12):
        recovered = int(add_positive[:, :k].any(axis=1).sum())
        stats[("rescue", k, "goals")] += recovered
        stats[("rescue", k, "scenes")] += int(recovered > 0)
        stats[("rescue", k, "new_active_scenes")] += int(recovered > 0 and not active.any())
    good = add_positive.any(axis=1)
    if good.any():
        # Each now-active rescued slot has four initial negatives; only extra draws can be positives.
        goal_mass = 1. / (active.sum() + good.sum())
        positive_mass = .5 * goal_mass * good.sum()
        initial_negative_mass = .5 * goal_mass * (DRAWS / (DRAWS + (~add_safe[good]).sum(axis=1))).sum()
        stats[("rescue", "positive_mass")] += positive_mass
        stats[("rescue", "initial_negative_mass")] += initial_negative_mass
        stats[("rescue", "extra_negative_mass")] += positive_mass - initial_negative_mass


def restore_planning_labels(extra, original, parent_rows, meta, stats):
    """Keep true parent labels for null interventions, and the first real measurement for repeated branches."""
    parent = parent_rows[np.arange(len(parent_rows))[:, None], meta["parents"]]
    zero, duplicate = meta["zero"], meta["duplicate_of"]
    repeated = duplicate >= 0
    for key, values in extra.items():
        grid = values.reshape(*zero.shape, *values.shape[1:])
        grid[zero] = original[key][parent[zero]]
        for g, j in zip(*np.nonzero(repeated), strict=True):
            grid[g, j] = grid[g, duplicate[g, j]]
    positive = extra["positive"].reshape(zero.shape)
    if extra["safe"].reshape(zero.shape)[zero].any():
        raise RuntimeError("A null planning intervention must retain the original parent's unsafe outcome")
    unique = ~zero & ~repeated
    stats[("planning", "zero_draws")] += int(zero.sum())
    stats[("planning", "duplicate_draws")] += int(repeated.sum())
    stats[("planning", "unique_nonzero_draws")] += int(unique.sum())
    stats[("planning", "unique_positive_draws")] += int((positive & unique).sum())
    stats[("planning", "goals_without_nonzero_direction")] += int(zero.all(axis=1).sum())
    if "reference_l2" in meta:
        reference, actual, cosine = (meta[k] for k in ("reference_l2", "random_l2", "direction_cosine"))
        nonzero = reference > 0
        if (not np.isfinite(cosine).all() or not np.array_equal(actual == 0, ~nonzero)
                or not np.allclose(reference, actual, atol=0, rtol=1.e-6)):
            raise ValueError("Random and reference directions have inconsistent norms")
        stats[("random_direction", "pairs")] += int(reference.size)
        stats[("random_direction", "nonzero_pairs")] += int(nonzero.sum())
        stats[("random_direction", "cosine")] += float(cosine[nonzero].sum())
        stats[("random_direction", "abs_cosine")] += float(np.abs(cosine[nonzero]).sum())
        stats[("random_direction", "relative_norm_error")] += float(np.abs(actual[nonzero] / reference[nonzero] - 1).sum())
    for e, name in enumerate(planning.EVENTS):
        choices = meta["event"] == e
        recovered = (choices & positive & unique).any(axis=1)
        for k, v in dict(draws=choices.sum(), trigger_goals=choices.any(axis=1).sum(),
                         trigger_scenes=choices.any(), zero_draws=(choices & zero).sum(),
                         duplicate_draws=(choices & repeated).sum(), unique_positive_draws=(choices & positive & unique).sum(),
                         recovered_goals=recovered.sum(), recovered_scenes=recovered.any()).items():
            stats[("planning", name, k)] += int(v)


def record_planning_displacement(extra_poses, original_poses, parent_rows, first_failure_s, meta, stats):
    """Final physical plan change vs its actual failed parent, including nulls and repeated branches."""
    parent = parent_rows[np.arange(len(parent_rows))[:, None], meta["parents"]].ravel()
    kinds = meta["event"].ravel()
    event_s = np.asarray(first_failure_s)[parent, kinds]
    original_xy = np.asarray(original_poses)[parent, :, :2]
    delta = np.linalg.norm(np.asarray(extra_poses)[:, :, :2].astype(np.float64) - original_xy, axis=-1)
    if not np.isfinite(delta).all() or not np.isfinite(event_s).all():
        raise ValueError("Invalid planning displacement or parent event time")
    # Eight future knots at 0.5 ... 4 s. Equidistant events use the earlier future knot.
    nearest = np.abs(.5 * np.arange(1, 9) - event_s[:, None]).argmin(axis=1)
    at_event = delta[np.arange(len(delta)), nearest]
    for k, name in enumerate(planning.EVENTS):
        match = kinds == k
        stats[("planning", name, "distance_draws")] += int(match.sum())
        stats[("planning", name, "ade_sum_m")] += float(delta[match].sum() / 8)
        stats[("planning", name, "fde_sum_m")] += float(delta[match, -1].sum())
        stats[("planning", name, "event_xy_sum_m")] += float(at_event[match].sum())


def planning_event_report(counts, name):
    metrics = {k: int(counts[("planning", name, k)]) for k in (
        "draws", "trigger_goals", "trigger_scenes", "zero_draws", "duplicate_draws", "unique_positive_draws",
        "recovered_goals", "recovered_scenes", "distance_draws")}
    n = metrics["distance_draws"]
    for output, total in (("mean_ade_to_parent_m", "ade_sum_m"), ("mean_fde_to_parent_m", "fde_sum_m"),
                          ("mean_event_xy_to_parent_m", "event_xy_sum_m")):
        metrics[output] = counts[("planning", name, total)] / n if n else None
    return metrics


def record_adaptive(slots, score, extra_slots, extra, modes, stats, *, enabled):
    """Track real batches and their loss mass. A safe-but-neutral draw can change the next batch's mode."""
    native, safe, pos, active = record_initial_four(slots, score, stats)
    negative = np.asarray(score["negative"], dtype=bool).reshape(native.shape)
    if (not np.array_equal(negative, ~safe) or (pos & negative).any()
            or not np.all(native == native[:, :1]) or len(set(native[:, 0])) != len(native)):
        raise ValueError("Invalid four-draw slot grouping or native rescue labels")
    trigger = negative.any(axis=1) & ~pos.any(axis=1)
    stats[("initial_four", "any_negative_no_positive")] += int(trigger.sum())
    ids = np.flatnonzero(trigger) if enabled else []
    extra_slots = np.asarray(extra_slots)
    modes = np.asarray(modes)
    if extra_slots.shape != modes.shape or set(extra_slots) != set(native[ids, 0]):
        raise RuntimeError("Adaptive rescue slots do not match the eligible native triggers")
    stats[("rescue", "trigger_goals")] += len(ids)
    stats[("rescue", "trigger_scenes")] += int(bool(len(ids)))
    if not len(ids):
        return
    new_pos = np.asarray(extra["positive"], dtype=bool)
    new_safe = np.asarray(extra["safe"], dtype=bool)
    if (new_pos.shape != extra_slots.shape or new_safe.shape != extra_slots.shape or (new_pos & ~new_safe).any()
            or not np.array_equal(extra["negative"], ~new_safe)):
        raise ValueError("Invalid safety/quality labels on adaptive rescue draws")
    stats[("rescue", "draws")] += len(extra_slots)
    stats[("rescue", "safe_draws")] += int(new_safe.sum())
    stats[("rescue", "positive_draws")] += int(new_pos.sum())
    first_hits = []
    native_negative_shares = []
    for i in ids:
        rows = extra_slots == native[i, 0]
        size = int(rows.sum())
        if size not in ADAPTIVE_BUDGETS:
            raise RuntimeError("Adaptive rescue must return between one and five complete four-draw batches")
        positives = new_pos[rows].reshape(-1, DRAWS).any(1)
        if positives[:-1].any() or (size < ADAPTIVE_DRAWS and not positives[-1]):
            raise RuntimeError("Adaptive rescue stopped early or continued after finding a positive")
        already_safe = bool(safe[i].any())
        kind = "mixed_no_positive" if already_safe else "all_negative"
        stats[("adaptive", kind, "trigger_goals")] += 1
        stats[("adaptive", kind, "draws")] += size
        for batch, (safe_batch, mode_batch) in enumerate(zip(
                new_safe[rows].reshape(-1, DRAWS), modes[rows].reshape(-1, DRAWS), strict=True)):
            mode = "random1" if batch == 0 else "random2"
            if already_safe:
                mode = "directed"
            if not np.all(mode_batch == mode):
                raise RuntimeError("Adaptive rescue phase disagrees with the previously observed safety labels")
            k = ADAPTIVE_BUDGETS[batch]
            stats[("adaptive", k, mode)] += 1
            stats[("adaptive", k, "first_safe_goals")] += int(not already_safe and safe_batch.any())
            already_safe |= bool(safe_batch.any())
        if positives[-1]:
            first_hits.append(size)
            stats[("adaptive", kind, "recovered_goals")] += 1
            stats[("adaptive", kind, size, "first_positive_goals")] += 1
            stats[("adaptive", size, "first_positive_goals")] += 1
            stats[("adaptive", "early_stop_goals")] += int(size < ADAPTIVE_DRAWS)
            native_negatives = negative[i].sum()
            native_negative_shares.append(native_negatives / (native_negatives + (~new_safe[rows]).sum()))
        else:
            stats[("adaptive", kind, "budget_exhausted_no_positive")] += 1
    for k in ADAPTIVE_BUDGETS:
        recovered = sum(n <= k for n in first_hits)
        stats[("rescue", k, "goals")] += recovered
        stats[("rescue", k, "scenes")] += int(recovered > 0)
        stats[("rescue", k, "new_active_scenes")] += int(recovered > 0 and not active.any())
    if first_hits:
        sign_mass = .5 / (active.sum() + len(first_hits))
        positive_mass = sign_mass * len(first_hits)
        original_negative_mass = sign_mass * sum(native_negative_shares)
        stats[("rescue", "positive_mass")] += positive_mass
        stats[("rescue", "initial_negative_mass")] += original_negative_mass
        stats[("rescue", "extra_negative_mass")] += positive_mass - original_negative_mass


def combine_rescue_rows(slots, terminal, score, extra_slots, extra_terminal, extra, stats):
    stats.update(sum_plan_error=float(extra["plan_goal_error_m"].sum()),
                 sum_sim_error=float(extra["sim_goal_error_m"].sum()))
    combined_slots = np.concatenate((slots, extra_slots))
    order = np.argsort(combined_slots, kind="stable")
    combined_scores = {k: np.concatenate((score[k], extra[k]))[order] for k in PACK_FIELDS}
    return combined_slots[order], torch.cat([terminal, extra_terminal])[order], combined_scores


def extend_adaptive_goals(args, scorer, old, scene, ego, goals, slots, terminal, score, token, group, round_id,
                          stats, forks, original_poses):
    negative = score["negative"].reshape(-1, DRAWS)
    positive = score["positive"].reshape(-1, DRAWS)
    enabled = group in RESCUE_GROUPS
    trigger = negative.any(axis=1) & ~positive.any(axis=1)
    if not enabled or not trigger.any():
        record_adaptive(slots, score, [], {}, [], stats, enabled=enabled)
        return slots, terminal, score
    rows = np.arange(len(slots)).reshape(-1, DRAWS)[trigger]
    extra_slots, extra_terminal, extra, modes = adaptive.search_adaptive(
        old, scene, ego, goals, slots[rows[:, 0]], forks[rows], terminal[rows], original_poses[rows],
        {k: score[k][rows] for k in adaptive.SCORE_FIELDS}, scorer, args.seed, round_id, token)
    record_adaptive(slots, score, extra_slots, extra, modes, stats, enabled=enabled)
    return combine_rescue_rows(slots, terminal, score, extra_slots, extra_terminal, extra, stats)


def extend_unsafe_goals(args, scorer, old, scene, ego, goals, slots, terminal, score, token, group, round_id, stats,
                        *, forks=None, original_poses=None):
    """Use the native sampler and labels; batch only additional work and leave the initial noise stream untouched."""
    if getattr(args, "rescue_strategy", "independent") == "adaptive":
        return extend_adaptive_goals(args, scorer, old, scene, ego, goals, slots, terminal, score, token, group,
                                     round_id, stats, forks, original_poses)
    safe4 = np.asarray(score["safe"]).reshape(-1, DRAWS)
    triggers = slots.reshape(-1, DRAWS)[~safe4.any(axis=1), 0] if group in RESCUE_GROUPS else []
    extra_slots = np.repeat(triggers, RESCUE_DRAWS).astype(np.int64)
    if not len(extra_slots):
        record_rescue(slots, score, extra_slots, {}, stats)
        return slots, terminal, score
    meta = None
    strategy = getattr(args, "rescue_strategy", "independent")
    if strategy in ("planning", "random"):
        parent_rows = np.arange(len(slots)).reshape(-1, DRAWS)[~safe4.any(axis=1)]
        extra_terminal, extra_poses, meta = planning.planning_branches(
            old, scene, ego, goals, triggers, forks[parent_rows], terminal[parent_rows],
            original_poses[parent_rows], score["first_failure_s"][parent_rows], args.seed, round_id, token,
            fork_step=getattr(args, "rescue_fork_step", planning.FORK_STEP), strategy=strategy)
        extra_terminals = [extra_terminal.flatten(0, 1)]
        poses = extra_poses.flatten(0, 1).numpy()
    else:
        noise = torch.cat([rescue_noise(args.seed, round_id, token, slot, RESCUE_DRAWS, goals.device, goals.dtype)
                           for slot in triggers])
        extra_terminals, extra_poses = [], []
        for start in range(0, len(noise), 64):
            rows = slice(start, start + 64)
            ids = torch.as_tensor(extra_slots[rows], device=goals.device)
            target, poses = sample_fixed_goals(old, scene, ego, goals.index_select(1, ids), noise[None, rows])
            if not torch.isfinite(poses).all() or not torch.isfinite(target).all():
                raise FloatingPointError(f"Nonfinite independent rollout for {token}")
            extra_terminals.append(target[0].cpu())
            extra_poses.append(poses[0].cpu())
        poses = torch.cat(extra_poses).numpy()
    # Simulator/score metrics compare each candidate independently to the reference. Use bounded batches.
    chunks = [slice(j, j + 128) for j in range(0, len(extra_slots), 128)]
    extra_score_chunks = scorer.score([token] * len(chunks), [poses[s] for s in chunks],
                                      [goals[0].cpu().numpy()] * len(chunks), [extra_slots[s] for s in chunks])
    extra = {k: np.concatenate([s[k] for s in extra_score_chunks])
             for k in (*PACK_FIELDS, "plan_goal_error_m", "sim_goal_error_m")}
    if meta is not None:
        restore_planning_labels(extra, score, parent_rows, meta, stats)
        record_planning_displacement(poses, original_poses, parent_rows, score["first_failure_s"], meta, stats)
    record_rescue(slots, score, extra_slots, extra, stats)
    return combine_rescue_rows(slots, terminal, score, extra_slots, torch.cat(extra_terminals), extra, stats)


@torch.no_grad()
def collect(args, agent, old, scorer, index, shard, round_id, device, *, replay_batches=None, active_tokens=None, online_scorer=None, goal_supervision=None):
    stats = {g: Counter() for g in GROUPS}
    caps = dict(zip(GROUPS, args.goal_caps))
    active_rows = []
    for start in range(0, len(shard), args.rollout_batch_size):
        batch = shard[start:start + args.rollout_batch_size]
        tokens = [token for token, _ in batch]
        if online_scorer is None:
            scene, ego = scene_inputs(agent, index, tokens, device)
        else:
            features = scene_features_batch(agent, index, tokens, device)
            scene = agent._drivor_model.encode_visual_scene(features)
            history = features["ego_status"]
            ego = history[:, -1]
        # Snapshot the live goal decoder once per round/batch. Both old and current
        # denoisers consume these identical detached raw goals on rollout and NFT.
        source = agent._drivor_model.fm_generator if goal_supervision is not None else old
        goals = get_native_goals(source, scene, ego)
        if goal_supervision is not None:
            goal_supervision.accumulate(tokens, scene, ego)
        if online_scorer is not None:
            # The scorer sees every current native goal and its pre-update DiT sample.
            online_scorer.accumulate(batch, scene, history, goals, scorer, args.seed, round_id)
        goals_cpu = goals.cpu()
        if replay_batches is not None:
            # Replay covers every scheduled scene, even when screening or the mixed-pair test yields none.
            expert = expert_poses_batch(index, tokens)
            replay = (scene.cpu(), ego.cpu(), expert)
            if getattr(args, "positive_endpoint_weight", 0.) or getattr(args, "winner_distance_weighting", "none") != "none":
                replay += (torch.tensor([GROUPS.index(group) for _, group in batch]),)
            replay_batches.append(replay)
        checks = scorer.screen(tokens, goals_cpu.numpy(), ego[:, -4:].cpu().numpy())
        pending = []
        for i, ((token, group), check) in enumerate(zip(batch, checks, strict=True)):
            eligible = np.flatnonzero(check["eligible"])
            terminal_pass = np.asarray(check["goal_pass"], dtype=bool)
            excluded = terminal_pass & np.asarray(check["navigation_veto"], dtype=bool)
            if not np.array_equal(terminal_pass & ~excluded, check["eligible"]):
                raise ValueError(f"Navigation veto and terminal eligibility disagree for {token}")
            stats[group].update(scenes=1, terminal_passing_goals=int(terminal_pass.sum()),
                                eligible_goals=len(eligible), navigation_veto_goals=int(excluded.sum()))
            if not len(eligible):
                continue
            slot_rng = random.Random(f"drivor-goal-nft-a/{args.seed}/{round_id}/goals/{token}")
            selected = sorted(slot_rng.sample(eligible.tolist(), min(caps[group], len(eligible))))
            slots = np.repeat(selected, DRAWS)
            target_chunks, pose_chunks, fork_chunks = [], [], []
            # Keep activations comparable to a native K=64 call, including when up to 256 draws are needed.
            for block in np.array_split(slots, math.ceil(len(slots) / 64)):
                raw = goals[i:i+1].index_select(1, torch.as_tensor(block, device=device))
                noise = torch.randn(1, len(block), 8, 4, device=device, dtype=goals.dtype)
                if getattr(args, "rescue_strategy", "independent") in ("planning", "random", "adaptive") and group in RESCUE_GROUPS:
                    target, poses, fork = planning.sample_with_fork(
                        old, scene[i:i+1], ego[i:i+1], raw, noise,
                        fork_step=getattr(args, "rescue_fork_step", planning.FORK_STEP))
                    fork_chunks.append(fork[0].cpu())
                else:
                    target, poses = sample_fixed_goals(old, scene[i:i+1], ego[i:i+1], raw, noise)
                if not torch.isfinite(poses).all() or not torch.isfinite(target).all():
                    raise FloatingPointError(f"Nonfinite rollout for {token}")
                target_chunks.append(target[0].cpu())
                pose_chunks.append(poses[0].cpu())
            pending.append((i, slots, torch.cat(target_chunks), torch.cat(pose_chunks),
                            torch.cat(fork_chunks) if fork_chunks else None))
        if not pending:
            continue
        scores = scorer.score([tokens[i] for i, *_ in pending], [p.numpy() for _, _, _, p, _ in pending],
                              [goals_cpu[i].numpy() for i, *_ in pending], [slots for _, slots, *_ in pending])
        pairs = torch.triu_indices(DRAWS, DRAWS, offset=1)
        for (i, slots, terminal, poses, forks), score in zip(pending, scores, strict=True):
            record_positive_rejections(score, stats[batch[i][1]])
            record_long_goal_progress(score, stats[batch[i][1]])
            xy = poses[:, :, :2].reshape(-1, DRAWS, 8, 2)
            pair_distance = torch.linalg.vector_norm(xy[:, pairs[0]] - xy[:, pairs[1]], dim=-1)
            stats[batch[i][1]].update(
                pairs=pair_distance.shape[0] * pair_distance.shape[1],
                sum_ade=float(pair_distance.mean(dim=-1).sum()), sum_fde=float(pair_distance[:, :, -1].sum()),
                sum_plan_error=float(np.asarray(score["plan_goal_error_m"]).sum()),
                sum_sim_error=float(np.asarray(score["sim_goal_error_m"]).sum()),
            )
            if getattr(args, "rescue_draws", 0):
                slots, terminal, score = extend_unsafe_goals(
                    args, scorer, old, scene[i:i+1], ego[i:i+1], goals[i:i+1], slots, terminal, score,
                    tokens[i], batch[i][1], round_id, stats[batch[i][1]], forks=forks, original_poses=poses,
                )
            rows = pack_active_goals(scene[i].cpu(), ego[i].cpu(), goals_cpu[i], slots, terminal,
                                     score, stats[batch[i][1]], adaptive_draws=getattr(args, "rescue_strategy", None) == "adaptive")
            if rows is not None:
                active_rows.append(rows)
                if active_tokens is not None:
                    active_tokens.append(tokens[i])
    if not active_rows:
        return None, stats
    scenes, egos, slots, banks, terminals, rewards, weights, masks = zip(*active_rows)
    sources = torch.repeat_interleave(torch.arange(len(scenes)), torch.tensor([len(s) for s in slots]))
    return MixedRows(torch.stack(scenes), torch.stack(egos), sources, torch.cat(slots), torch.stack(banks),
                     torch.cat(terminals), torch.cat(rewards), torch.cat(weights), torch.cat(masks)), stats


def merge_stats(local, world):
    shards = [local]
    if world > 1:
        shards = [None] * world
        dist.all_gather_object(shards, local)
    result = {g: Counter() for g in GROUPS}
    total = Counter()
    for shard in shards:
        for group, counts in shard.items():
            result[group].update(counts)
            total.update(counts)
    return result, total


def sum_gradients(parameters, device):
    """One global sum after variable numbers of local microbatches, including entirely idle ranks."""
    present = torch.tensor([p.grad is not None for p in parameters], dtype=torch.int32, device=device)
    buffer = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in parameters])
    dist.all_reduce(present, op=dist.ReduceOp.MAX)
    dist.all_reduce(buffer, op=dist.ReduceOp.SUM)
    offset = 0
    for param, received in zip(parameters, present.tolist()):
        if received:
            param.grad = buffer[offset:offset + param.numel()].view_as(param)
        offset += param.numel()


def backward_winner_replay(args, current, batches, scene_count, device, round_id, rank, *, group_stats=None):
    sums = torch.zeros(3, dtype=torch.float64, device=device)
    if not batches:
        return sums
    stream = f"drivor-winner-sft-v1/{args.seed}/{round_id}/{rank}".encode()
    seed = int.from_bytes(hashlib.sha256(stream).digest()[:8], "little") % (2**63-1)
    private_state = torch.Generator(device=device).manual_seed(seed).get_state()
    # Native compute_losses samples its own time and Gaussian from the default generator.
    # Lend it a private deterministic stream, restoring the caller's CPU and local GPU RNG on exit.
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        if device.type == "cuda":
            torch.cuda.set_rng_state(private_state, device)
        else:
            torch.set_rng_state(private_state)
        # Keep the same frozen scene features and batch shape that yielded the round's original goals.
        for batch in batches:
            scene, ego, expert = batch[:3]
            for start in range(0, len(expert), args.minibatch_size):
                sl = slice(start, start + args.minibatch_size)
                count = len(expert[sl])
                inputs = scene[sl].to(device), ego[sl].to(device), expert[sl].to(device)
                native = current.compute_losses(*inputs, return_per_scene=True) if group_stats is not None else current.compute_losses(*inputs)
                fm, traj = native["fm_loss"], native["trajectory_loss"]
                if group_stats is not None:
                    heading = native["winner_heading_error_deg"].detach()
                    distance = native["winner_distance_m"].detach()
                    if not (torch.isfinite(heading).all() and torch.isfinite(distance).all()):
                        raise FloatingPointError("Nonfinite winner distance or heading for replay")
                    ones = torch.ones_like(distance)
                    q = ones
                    if args.winner_distance_weighting == "linear_1m_2m":
                        q = (2. - distance).clamp(0., 1.)
                        fm = (q * native["fm_loss_per_scene"]).mean()
                        traj = (q * native["trajectory_loss_per_scene"]).mean()
                    group_stats.index_add_(0, batch[3][sl].to(device), torch.stack((
                        ones, q, distance, heading, (heading > 8).float(), (heading > 15).float(),
                        (q > 0).float(), (distance <= 1).float(),
                    ), dim=1).double())
                loss = fm + current.traj_loss_weight * traj
                (loss * (args.winner_replay_weight * count / scene_count)).backward()
                sums[:2] += torch.stack((fm.detach(), traj.detach())).double() * count
                sums[2] += count
    return sums


def gradient_vector(parameters):
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().flatten()
                      for p in parameters])


def optimize(args, current, old, optimizer, rows, active_scenes, world, device, *,
             replay_batches=None, scene_count=0, round_id=0, rank=0, diagnose_gradients=False):
    metrics = ("nft_loss", "positive_loss", "negative_loss", "old_deviation_mse")
    endpoint_weight = getattr(args, "positive_endpoint_weight", 0.)
    distance_weighting = getattr(args, "winner_distance_weighting", "none") != "none"
    if endpoint_weight:
        metrics += ("endpoint_loss",)
    info = dict.fromkeys(metrics, 0.)
    info.update(optimizer_steps=0, grad_norm=0.)
    optimizer.zero_grad(set_to_none=True)
    alpha = getattr(args, "winner_replay_weight", 0.)
    if alpha and (scene_count < 1 or replay_batches is None):
        raise ValueError("Winner replay requires all scheduled scene batches and the global scene count")
    if not active_scenes and not alpha:
        return info
    divisor = max(args.active_floor, active_scenes)
    totals = torch.zeros(len(metrics) + 1, device=device, dtype=torch.float64)
    if endpoint_weight:
        endpoint_counts = torch.zeros(3, device=device, dtype=torch.long)
        endpoint_scenes = torch.zeros(len(rows.scene) if rows is not None else 0, dtype=torch.bool, device=device)
    if rows is not None:
        for ix in torch.randperm(len(rows.rewards)).split(args.minibatch_size):
            scene_ids = rows.source[ix]
            # Always recover the exact source slot from the same immutable, frozen scene goal bank.
            source_goals = rows.raw_goals[scene_ids, rows.slot[ix]]
            loss, logs = goal_nft_loss(
                current, old, rows.scene[scene_ids].to(device), rows.ego[scene_ids].to(device), source_goals.to(device),
                rows.terminals[ix].to(device), rows.rewards[ix].to(device), beta=args.beta,
                candidate_multipliers=rows.weights[ix].to(device), component_weights=rows.masks[ix].to(device),
                **({"positive_endpoint_weight": endpoint_weight} if endpoint_weight else {}),
            )
            if endpoint_weight:
                outside = logs["endpoint_active_rows"]
                endpoint_counts[0] += logs["endpoint_positive_count"]
                endpoint_counts[1] += outside.sum()
                endpoint_scenes[scene_ids.to(device)[outside]] = True
            weighted = loss * (len(ix) / divisor)
            (weighted * (1.-alpha) if alpha else weighted).backward()
            totals[:-1] += torch.stack([logs[key].detach().double() for key in metrics]) * len(ix)
            totals[-1] += len(ix)
    parameters = [p for p in current.dit.parameters() if p.requires_grad]
    nft_gradient = None
    replay_denominator = scene_count
    if alpha:
        if diagnose_gradients:
            nft_gradient = gradient_vector(parameters)
            if world > 1:
                dist.all_reduce(nft_gradient, op=dist.ReduceOp.SUM)
        # The same native forward supplies both per-scene losses and q. Isolate
        # the replay gradient so its global normalization cannot rescale NFT.
        if distance_weighting:
            nft_grads = [p.grad for p in parameters]
            for p in parameters:
                p.grad = None
        group_stats = torch.zeros((len(GROUPS), 8), dtype=torch.float64, device=device) if endpoint_weight or distance_weighting else None
        replay_sums = backward_winner_replay(args, current, replay_batches, scene_count, device, round_id, rank,
                                             group_stats=group_stats)
        if world > 1:
            dist.all_reduce(replay_sums, op=dist.ReduceOp.SUM)
            if group_stats is not None:
                dist.all_reduce(group_stats, op=dist.ReduceOp.SUM)
        if int(replay_sums[2]) != scene_count:
            raise RuntimeError(f"Expected {scene_count} SFT scenes across ranks, got {int(replay_sums[2])}")
        if group_stats is not None:
            if int(group_stats[:, 0].sum().item()) != scene_count:
                raise RuntimeError("Winner replay group count does not match the scheduled round")
            replay_denominator = group_stats[:, 1].sum().item()
            info["winner_replay_q_sum"] = replay_denominator
            info["winner_replay_groups"] = {
                group: dict(scenes=int(n), scenes_q_positive=int(positive), distance_le_1m_scenes=int(near),
                            q_sum=q, weight_before=alpha * n / scene_count,
                            weight_after=alpha * q / replay_denominator if replay_denominator else 0.,
                            mean_distance_m=d / n if n else None, mean_heading_error_deg=h / n if n else None,
                            heading_le_8_deg=int(n - over8), heading_8_to_15_deg=int(over8 - over15),
                            heading_gt_15_deg=int(over15))
                for group, (n, q, d, h, over8, over15, positive, near) in zip(GROUPS, group_stats.tolist())
            }
        if distance_weighting:
            for p, nft_grad in zip(parameters, nft_grads):
                if p.grad is None or not replay_denominator:
                    p.grad = nft_grad
                else:
                    p.grad.mul_(scene_count / replay_denominator)
                    if nft_grad is not None:
                        p.grad.add_(nft_grad)
            del nft_grads
    if endpoint_weight:
        endpoint_counts[2] = endpoint_scenes.sum()
    if world > 1:
        sum_gradients(parameters, device)
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        if endpoint_weight:
            dist.all_reduce(endpoint_counts, op=dist.ReduceOp.SUM)
    if nft_gradient is not None:
        replay_gradient = gradient_vector(parameters).sub_(nft_gradient)
        nft_norm, replay_norm = nft_gradient.norm().item(), replay_gradient.norm().item()
        cosine = None if not nft_norm or not replay_norm else (nft_gradient @ replay_gradient).item() / (nft_norm * replay_norm)
        info.update(weighted_nft_grad_norm=nft_norm, weighted_sft_grad_norm=replay_norm, nft_sft_grad_cosine=cosine)
        del nft_gradient, replay_gradient
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, args.max_grad_norm, error_if_nonfinite=True).item()
    step = bool((active_scenes and alpha < 1.) or (alpha and replay_denominator))
    if step:
        optimizer.step()
        update_old(old.dit, current.dit, args.ema_decay)
    count = totals[-1].item()
    if active_scenes and count <= 0:
        raise RuntimeError("Active scenes reported but no training rows were materialized")
    if count:
        info.update(zip(metrics, (totals[:-1] / count).tolist()))
    info.update(nft_loss=totals[0].item() / divisor, optimizer_steps=int(step), grad_norm=grad_norm)
    weighted_endpoint = 0.
    if endpoint_weight:
        raw_endpoint = totals[metrics.index("endpoint_loss")].item() / divisor
        weighted_endpoint = (1.-alpha) * endpoint_weight * raw_endpoint
        positives, outside_rows, outside_scenes = endpoint_counts.tolist()
        info.update(endpoint_loss=raw_endpoint, positive_endpoint_weight=endpoint_weight,
                    endpoint_positive_rows=positives, endpoint_outside_deadzone_rows=outside_rows,
                    endpoint_positive_scenes=active_scenes, endpoint_outside_deadzone_scenes=outside_scenes,
                    weighted_endpoint_loss=weighted_endpoint, optimization_loss=info["nft_loss"] + weighted_endpoint)
    if alpha:
        fm, traj = (replay_sums[:2] / replay_denominator).tolist() if replay_denominator else (0., 0.)
        sft = fm + current.traj_loss_weight * traj
        weighted_nft = (1.-alpha)*info["nft_loss"]
        weighted_sft = alpha*sft
        combined = weighted_nft + weighted_endpoint + weighted_sft
        info.update(winner_replay_scenes=scene_count, winner_replay_weight=alpha,
                    winner_sft_fm_loss=fm, winner_sft_trajectory_loss=traj,
                    winner_sft_trajectory_weight=current.traj_loss_weight, winner_sft_loss=sft,
                    weighted_nft_loss=weighted_nft, weighted_winner_sft_loss=weighted_sft, optimization_loss=combined,
                    winner_sft_fraction_of_loss=weighted_sft/combined if combined else None)
    return info


def long_goal_progress_report(counts, scope):
    draws = counts[(scope, "long_draws")]
    valid = counts[(scope, "valid_draws")]
    under = counts[(scope, "undershoot_draws")]
    over = counts[(scope, "overshoot_draws")]
    edges = ABS_PROGRESS_ERROR_UPPER_M
    cumulative = np.cumsum([counts[(scope, "abs_error_bin", i)] for i in range(len(edges) + 1)])
    if cumulative[-1] != valid:
        raise ValueError("Long-goal error histogram and number of finite observations disagree")

    def percentile_interval(percent):
        if valid == 0:
            return None
        rank = (percent * valid + 99) // 100
        index = np.searchsorted(cumulative, rank)
        return [float(edges[index - 1]) if index else 0., float(edges[index]) if index < len(edges) else None]

    return {
        "draws": draws, "valid_draws": valid, "invalid_draws": draws - valid,
        "undershoot_draws": under, "overshoot_draws": over, "within_tolerance_draws": valid - under - over,
        "mean_signed_error_m": counts[(scope, "signed_error_sum")] / valid if valid else None,
        "mean_abs_error_m": counts[(scope, "abs_error_sum")] / valid if valid else None,
        "abs_error_p50_interval_m": percentile_interval(50), "abs_error_p90_interval_m": percentile_interval(90),
    }


def rescue_report(counts, divisor, winner_weight, strategy="independent"):
    # Values here are coefficients in the complete objective, including the 0.9 NFT mixture.
    def coefficient(key):
        return float((1. - winner_weight) * counts[("rescue", key)] / divisor)
    positive = coefficient("positive_mass")
    initial_negative = coefficient("initial_negative_mass")
    extra_negative = coefficient("extra_negative_mass")
    nonzero = counts[("random_direction", "nonzero_pairs")]
    adaptive_mode = strategy == "adaptive"
    prefixes = ADAPTIVE_BUDGETS if adaptive_mode else (4, 8, 12)
    adaptive_report = {}
    if adaptive_mode:
        adaptive_report = {
            "early_stop_goals": int(counts[("adaptive", "early_stop_goals")]),
            "by_native_outcome": {
                kind: {**{k: int(counts[("adaptive", kind, k)]) for k in
                           ("trigger_goals", "draws", "recovered_goals", "budget_exhausted_no_positive")},
                       "first_positive_by_extra_budget": {
                           f"plus_{k}": int(counts[("adaptive", kind, k, "first_positive_goals")]) for k in prefixes}}
                for kind in TRIGGER_TYPES
            },
            "batches": {
                f"plus_{k}": {v: int(counts[("adaptive", k, v)]) for v in
                              ("random1", "random2", "directed", "first_safe_goals", "first_positive_goals")}
                for k in prefixes
            },
        }
    initial_keys = ("goals", "draws", "safe_draws", "positive_draws", "all_unsafe_goals", "active_goals", "active_scenes")
    if adaptive_mode:
        initial_keys += ("any_negative_no_positive",)
    return {
        "initial_four": {k: int(counts[("initial_four", k)]) for k in initial_keys},
        f"{strategy}_rescue": {
            **{k: int(counts[("rescue", k)]) for k in
               ("trigger_goals", "trigger_scenes", "draws", "safe_draws", "positive_draws")},
            "prefix": {f"plus_{k}": {v: int(counts[("rescue", k, v)]) for v in
                                     ("goals", "scenes", "new_active_scenes")} for k in prefixes},
            **adaptive_report,
            "recovered_goal_positive_objective_mass": positive,
            "recovered_goal_initial_negative_objective_mass": initial_negative,
            "recovered_goal_extra_negative_objective_mass": extra_negative,
            "all_extra_draws_objective_mass": positive + extra_negative,
            "all_recovered_goals_objective_mass": positive + initial_negative + extra_negative,
        },
        **({"planning_events": {
            **{k: int(counts[("planning", k)]) for k in ("zero_draws", "duplicate_draws", "unique_nonzero_draws",
                                                         "unique_positive_draws", "goals_without_nonzero_direction")},
            "by_parent_first_failure": {name: planning_event_report(counts, name) for name in planning.EVENTS},
        }} if strategy in ("planning", "random") else {}),
        **({"random_direction_audit": {
            "pairs": int(counts[("random_direction", "pairs")]), "nonzero_pairs": int(nonzero),
            **{f"mean_{key}": (counts[("random_direction", key)] / nonzero if nonzero else None)
               for key in ("cosine", "abs_cosine", "relative_norm_error")},
        }} if strategy == "random" else {}),
        "final": {k: int(counts[k]) for k in ("sampled_goals", "draws", "safe_draws", "positive_draws",
                                             "all_unsafe_goals", "active_goals", "active_scenes")},
        "diagnostic_scope": "Pairwise distances, positive rejection diagnostics and long-goal histograms use the initial four draws. Top-level active counts, sampled quality and endpoint errors use all final draws.",
    }


def check_rescue_counts(counts, strategy="independent"):
    def initial(key):
        return counts[("initial_four", key)]
    extra = counts[("rescue", "draws")]
    adaptive_mode = strategy == "adaptive"
    budget = ADAPTIVE_DRAWS if adaptive_mode else RESCUE_DRAWS
    if adaptive_mode:
        expected_draws = DRAWS * sum(counts[("adaptive", k, mode)] for k in ADAPTIVE_BUDGETS
                                      for mode in ("random1", "random2", "directed"))
    else:
        expected_draws = budget * counts[("rescue", "trigger_goals")]
    if (counts["draws"] != initial("draws") + extra or extra != expected_draws
            or counts["sampled_goals"] != initial("goals")
            or counts["active_goals"] != initial("active_goals") + counts[("rescue", budget, "goals")]
            or counts["active_scenes"] != initial("active_scenes") + counts[("rescue", budget, "new_active_scenes")]):
        raise RuntimeError("Initial/extended draw counts and recovered pair counts disagree")


def report(counts, divisor, rescue_draws=0, winner_weight=0., rescue_strategy="independent"):
    def mean(key):
        return counts[key] / counts["draws"] if counts["draws"] else None
    return {
        **(rescue_report(counts, divisor, winner_weight, rescue_strategy) if rescue_draws else {}),
        **{key: int(counts[key]) for key in (
            "scenes", "terminal_passing_goals", "eligible_goals", "navigation_veto_goals", "sampled_goals", "draws", "safe_draws",
            "positive_draws", "all_unsafe_goals", "all_safe_goals", "mixed_no_positive_goals",
            "active_scenes", "active_goals", "active_positive_draws", "active_negative_draws",
        )},
        "positive_loss_mass": .5 * counts["active_scenes"] / divisor,
        "negative_loss_mass": .5 * counts["active_scenes"] / divisor,
        "long_goal_progress": {scope: long_goal_progress_report(counts, scope) for scope in LONG_GOAL_POPULATIONS},
        "positive_rejections": {
            "safe_draws": int(counts["rejected_safe_draws"]),
            "mixed_safe_draws": int(counts["mixed_rejected_safe_draws"]),
            "by_reason": {
                reason: {key: int(counts[(reason, key)]) for key in (
                    "safe_draws", "mixed_safe_draws", "extra_active_goals_if_removed", "extra_active_scenes_if_removed",
                )} for reason in POSITIVE_FAILURE_REASONS
            },
        },
        "sampled_safe_fraction": mean("safe_draws"), "sampled_mean_pdm": mean("sum_pdm"),
        "sampled_mean_ep": mean("sum_ep"),
        "plan_goal_error_m": mean("sum_plan_error"), "sim_goal_error_m": mean("sum_sim_error"),
        "same_goal_pair_ade_m": counts["sum_ade"] / counts["pairs"] if counts["pairs"] else None,
        "same_goal_pair_fde_m": counts["sum_fde"] / counts["pairs"] if counts["pairs"] else None,
    }


def train(args, cleanup):
    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank) if args.device == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo", timeout=timedelta(hours=1))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed % 2**32)
    random.seed(args.seed)
    index = load_train_index(args.data_root, args.metric_cache)
    pools = read_pools(args.pools, index, args.scene_quotas, args.allow_partial_pools)
    pool_hash = hashlib.sha256(args.pools.read_bytes()).hexdigest()
    if world > 1:
        hashes = [None] * world
        dist.all_gather_object(hashes, pool_hash)
        if len(set(hashes)) != 1:
            raise ValueError("Ranks loaded different frozen training pools")
    metadata = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()}
    source_hash = os.environ.get("E10_SUPERVISED_BASE_SHA256")
    if source_hash:
        metadata["supervised_base_sha256"] = source_hash
    adapt_scorer = getattr(args, "online_scorer", False)
    ranked_scorer = getattr(args, "full_scorer_component_rank", False)
    absolute_full = getattr(args, "full_scorer_absolute", False)
    if not absolute_full:
        metadata.pop("full_scorer_absolute", None)
    if ranked_scorer:
        metadata.update(scorer_trainable="pos_embed,scorer_attention,scorer.pred_score.active_heads",
                        scorer_component_rank_weight=online_scoring.COMPONENT_RANK_WEIGHT,
                        scorer_ep_min_gap=online_scoring.EP_MIN_GAP,
                        scorer_rank_components=list(online_scoring.RANK_COMPONENTS))
    else:
        metadata.pop("full_scorer_component_rank", None)
    if absolute_full:
        metadata.update(scorer_trainable="pos_embed,scorer_attention,scorer.pred_score.active_heads",
                        scorer_component_rank_weight=0., scorer_rank_components=[])
    if adapt_scorer:
        metadata.update(scorer_lr=online_scoring.SCORER_LR, scorer_ema_decay=online_scoring.EMA_DECAY,
                        scorer_candidates=64, scorer_pair_weight=0., scorer_bank_source="current_pre_update",
                        scorer_rng=online_scoring.RNG_NAMESPACE, scorer_heads=list(online_scoring.HEADS))
    else:
        metadata.pop("online_scorer", None)
    shuffled_cycles = getattr(args, "scene_sampling", "independent") == "shuffled_cycles"
    if not shuffled_cycles:
        metadata.pop("scene_sampling", None)
    if not args.positive_endpoint_weight and args.winner_distance_weighting == "none":
        # Preserve the identity of existing configs and resumable checkpoints.
        metadata.pop("positive_endpoint_weight")
        metadata.pop("winner_distance_weighting")
    # Native checkpoints need a nominal epoch index; each bucket has its own sampling schedule.
    nominal_rounds_per_epoch = math.ceil(sum(len(p) for p in pools.values()) / sum(args.scene_quotas))
    metadata.update(training_scheme="goal-nft-experiment-a-v1", rounds_per_epoch=nominal_rounds_per_epoch,
                    world_size=world, draws_per_goal=DRAWS, sampling_steps=getattr(args, "sampling_steps", 8), pool_sha256=pool_hash,
                    pool_scenes={k: len(v) for k, v in pools.items()}, trainable="fm_generator.dit",
                    negative_window_seconds=list(NEGATIVE_EVENT_WINDOW_SECONDS), short_goal_error_m=.50,
                    short_goal_progress_m=2., long_goal_progress_rule="monitor_only",
                    near_stop_min_goal_progress_m=-.50,
                    near_stop_max_goal_displacement_m=.50, positive_goal_mass=.5, negative_goal_mass=.5,
                    goal_filter="terminal safety plus veto only definite navigation conflicts")
    if args.winner_replay_weight:
        metadata.update(training_scheme="goal-nft-winner-replay-v1", winner_supervision="native",
                        winner_rng="drivor-winner-sft-v1/seed/round/rank",
                        winner_config_sha256=hashlib.sha256(args.agent_config.read_bytes()).hexdigest())
    else:
        # Exact original experiment identity allows unmodified A checkpoints to resume.
        metadata.pop("winner_replay_weight")
    if args.rescue_draws:
        metadata.update(training_scheme="goal-nft-independent-rescue-v1", rescue_groups=list(RESCUE_GROUPS),
                        rescue_rng="drivor-independent-rescue-v1/seed/round/token/slot")
        if args.rescue_strategy in ("planning", "random"):
            metadata.update(training_scheme=f"goal-nft-{args.rescue_strategy}-rescue-v1", rescue_fork_step=args.rescue_fork_step,
                            rescue_rng="drivor-planning-rescue-v1/seed/round/token/slot",
                            rescue_lateral_m=list(planning.LATERAL_M), rescue_lag_s=list(planning.LAG_S),
                            rescue_parent_policy="permuted_four_then_two_distinct_opposite_amplitude")
            if args.rescue_strategy == "random":
                metadata.update(rescue_random_rng="drivor-random-rescue-v1/seed/round/token/slot/pair",
                                rescue_direction="smooth_xy_first_harmonic_tangent_yaw",
                                rescue_norm_match="per_pair_encoded_l2")
        if args.rescue_strategy == "adaptive":
            metadata.update(training_scheme="goal-nft-adaptive-rescue-v1", rescue_batch_size=DRAWS,
                            rescue_trigger="native_four_any_negative_no_positive",
                            rescue_early_stop="first_batch_with_full_positive", rescue_random_scales=[1., 2.],
                            rescue_rng="paired_random_rescue_seed_round_token_slot",
                            rescue_direction="fresh_random_until_safe_then_target_safe_parent")
    else:
        metadata.pop("rescue_draws")
    if args.rescue_strategy == "independent":
        metadata.pop("rescue_strategy")
        metadata.pop("rescue_fork_step")
    goal_bank = None
    if getattr(args, "offline_goal_library", None):
        goal_bank = multilabel.OfflineGoalBank(args.offline_goal_library, set().union(*pools.values()))
        metadata.update(training_scheme="e10-multigoal-v1", trainable="fm_generator.dit + goal_queries/goal_decoder/goal_head",
                        goal_library_index_sha256=goal_bank.index_hash, goal_library_signature=goal_bank.signature,
                        goal_rotation_anchors="qualified_expert_then_best_separated_ep", goal_matching="hungarian_native_xy_unit_heading",
                        goal_normalization="mean_targets_then_mean_valid_scenes", goal_target_min_spacing_m=multilabel.MIN_SPACING_M,
                        goal_diversity_start_mps=multilabel.DIVERSITY_START_MPS,
                        goal_diversity_full_mps=multilabel.DIVERSITY_FULL_MPS,
                        goal_diversity_margin_m=multilabel.DIVERSITY_MARGIN_M)
    else:
        for key in ("offline_goal_library", "goal_targets", "goal_lr", "goal_diversity_weight"):
            metadata.pop(key, None)
    output = args.output_dir.resolve()
    resume = args.resume_from.resolve() if args.resume_from else None
    if resume and resume.parent != output:
        raise ValueError("Resume checkpoint must be located in --output-dir")
    with rank_zero_io(rank, world) as writer:
        if writer:
            lock_run_directory(output, bool(resume), cleanup)
    checkpoint = load_training_checkpoint(resume, metadata) if resume else None
    completed = checkpoint["global_step"] if checkpoint is not None else 0
    if completed > args.rounds:
        raise ValueError("Requested stopping round precedes the resume checkpoint")
    native_source = resume or args.base_checkpoint
    agent = load_agent(args.agent_config, native_source, device)
    current, old = prepare_goal_generators(agent, sampling_steps=metadata["sampling_steps"])
    online_scorer = (online_scoring.OnlineScorer(agent, full=absolute_full or ranked_scorer,
                                                 component_rank=ranked_scorer) if adapt_scorer else None)
    goal_supervision = (multilabel.GoalSupervision(current, goal_bank, args.goal_targets, args.seed,
                                                  args.goal_lr, args.goal_diversity_weight) if goal_bank else None)
    optimizer = torch.optim.AdamW(current.dit.parameters(), lr=args.lr, weight_decay=0.)
    scorer = TrainingFMGoalNFTScorer(args.metric_cache, args.reward_workers)
    if args.rescue_strategy == "adaptive":
        scorer.track_rescue_endpoints = True
    if rank == 0:
        print(f"Goal NFT scoring: {args.reward_workers if args.reward_workers > 1 else 1} execution thread(s) per rank; "
              "one private deserialized metric-cache LRU (capacity 4) per execution thread.", flush=True)
    cleanup.callback(scorer.close)
    if checkpoint is not None:
        restore_training_checkpoint(checkpoint, current, old, optimizer, device, rank)
        if online_scorer is not None:
            online_scorer.restore(checkpoint["online_scorer_state"], completed)
        if goal_supervision is not None:
            goal_supervision.restore(checkpoint["goal_training_state"], completed * sum(args.scene_quotas))
        del checkpoint
    with rank_zero_io(rank, world) as writer:
        if writer:
            if resume:
                prepare_resume_history(output, completed, completed < args.rounds)
            with atomic_output(output / "config.json") as handle:
                handle.write((json.dumps(metadata, indent=2) + "\n").encode())
            print(json.dumps(metadata), flush=True)

    cycle_rounds = shuffled_scene_rounds(pools, GROUPS, args.scene_quotas, args.seed,
                                         completed=completed) if shuffled_cycles else None
    for round_id in range(completed + 1, args.rounds + 1):
        start = time.monotonic()
        selected = next(cycle_rounds) if shuffled_cycles else sample_round(pools, args.scene_quotas, args.seed, round_id)
        torch.manual_seed(args.seed + 100003 * round_id + rank)
        replay_batches = [] if args.winner_replay_weight else None
        active_tokens = [] if shuffled_cycles else None
        if online_scorer is not None:
            online_scorer.start_round(GROUPS, len(selected))
        if goal_supervision is not None:
            goal_supervision.start_round(selected)
        rows, local = collect(args, agent, old, scorer, index, selected[rank::world], round_id, device,
                              replay_batches=replay_batches, active_tokens=active_tokens, online_scorer=online_scorer,
                              goal_supervision=goal_supervision)
        groups, total = merge_stats(local, world)
        if shuffled_cycles:
            rank_active = [active_tokens]
            if world > 1:
                rank_active = [None] * world
                dist.all_gather_object(rank_active, active_tokens)
            token_record = scene_token_record(selected, rank_active, groups)
        if total["scenes"] != len(selected):
            raise RuntimeError("Distributed scene count differs from the scheduled round")
        if args.rescue_draws:
            for group in GROUPS:
                counts = groups[group]
                check_rescue_counts(counts, args.rescue_strategy)
                trigger_key = "any_negative_no_positive" if args.rescue_strategy == "adaptive" else "all_unsafe_goals"
                expected = counts[("initial_four", trigger_key)] if group in RESCUE_GROUPS else 0
                if counts[("rescue", "trigger_goals")] != expected:
                    raise RuntimeError(f"Rescue trigger count differs from {trigger_key} goals in {group}")
        active = total["active_scenes"]
        divisor = max(args.active_floor, active)
        rollout_seconds = time.monotonic() - start
        save = round_id in args.save_rounds or round_id == args.rounds
        metrics = optimize(args, current, old, optimizer, rows, active, world, device, replay_batches=replay_batches,
                           scene_count=len(selected), round_id=round_id, rank=rank,
                           diagnose_gradients=(round_id==1 or save))
        if online_scorer is not None:
            metrics["online_scorer"] = online_scorer.finish_round(world, device, sum_gradients, merge_stats)
        if goal_supervision is not None:
            metrics["goal_supervision"] = goal_supervision.finish_round(world, device, sum_gradients, args.max_grad_norm)
        rng_states = gather_rng_states(device) if save else None
        with rank_zero_io(rank, world) as writer:
            if writer:
                report_options = (divisor, args.rescue_draws, args.winner_replay_weight, args.rescue_strategy)
                record = {"round": round_id, **report(total, *report_options), **metrics, "normalization_scenes": divisor,
                          "groups": {g: report(groups[g], *report_options) for g in GROUPS},
                          "rollout_seconds": rollout_seconds, "round_compute_seconds": time.monotonic() - start}
                if shuffled_cycles:
                    record["scene_tokens"] = token_record
                line = json.dumps(record, allow_nan=False)
                with (output / "rounds.jsonl").open("a", encoding="utf-8") as journal:
                    journal.write(line + "\n")
                    if save:
                        journal.flush()
                        os.fsync(journal.fileno())
                if save:
                    epoch = (round_id - 1) // nominal_rounds_per_epoch
                    payload = make_checkpoint(native_source, current, round_id, epoch, metadata)
                    payload["nft_training_state"] = training_state(old, optimizer, rng_states)
                    if goal_supervision is not None:
                        payload["goal_training_state"] = goal_supervision.checkpoint()
                    if online_scorer is not None:
                        state = online_scorer.checkpoint(round_id)
                        payload["online_scorer_state"] = state
                        save_checkpoint(output / f"scorer_round_{round_id:03d}.pt", state)
                    save_checkpoint(output / f"round_{round_id:03d}.ckpt", payload)
                    del payload
                print(line, flush=True)


def main():
    try:
        with ExitStack() as cleanup:
            train(arguments(), cleanup)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
