"""Event-directed, paired mid-flow proposals for fixed native goals during NFT rollout."""
import hashlib

import numpy as np
import torch
from diffusers import FlowMatchEulerDiscreteScheduler

from navsim.agents.drivoR.fm_goal_nft_model import sample_fixed_goals


FORK_STEP = 4
FORK_STEPS = (3, 4, 7)
STEPS = 8
LATERAL_M = (.30, .70)
LAG_S = (.25, .50)
EVENTS = ("NC", "DAC", "TTC")
POSES = 8


def valid_fork(steps, fork_step):
    return (steps == 4 and fork_step == 3) or (steps == 8 and fork_step in (4, 7))


@torch.no_grad()
def sample_with_fork(gen, scene, ego, raw_goals, noise, *, fork_step=FORK_STEP):
    """Capture the next DiT input after the requested number of native Euler updates."""
    if gen.training or gen.dit.training or len(scene) != 1:
        raise ValueError("Expected one scene in eval mode")
    if not valid_fork(gen.inference_steps, fork_step):
        raise ValueError(f"Invalid fork {fork_step} for {gen.inference_steps} denoising steps")
    calls, captured = 0, []
    def capture(_module, inputs):
        nonlocal calls
        if calls == fork_step:
            captured.append(inputs[0].reshape_as(noise).detach().clone())
        calls += 1
    handle = gen.dit.register_forward_pre_hook(capture)
    try:
        terminal, poses = sample_fixed_goals(gen, scene, ego, raw_goals, noise)
    finally:
        handle.remove()
    if calls != gen.inference_steps or len(captured) != 1:
        raise RuntimeError(f"Unexpected number of native DiT calls: {calls}")
    return terminal, poses, captured[0]


def _scheduler(gen, device, fork_step=FORK_STEP):
    if not valid_fork(gen.inference_steps, fork_step):
        raise ValueError(f"Invalid fork {fork_step} for {gen.inference_steps} denoising steps")
    scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=gen.train_timesteps)
    scheduler.set_timesteps(gen.inference_steps, device=device)
    scheduler.set_begin_index(fork_step)
    return scheduler


@torch.no_grad()
def advance_suffix(gen, scene, ego, raw_goals, mid, *, fork_step=FORK_STEP):
    """Continue the native Euler velocity update from the captured sigma, at a fixed source goal."""
    device = scene.device
    with torch.autocast(device.type, enabled=torch.is_autocast_enabled(device.type),
                        dtype=torch.get_autocast_dtype(device.type), cache_enabled=False):
        status = ego[:, -1] if ego.ndim == 3 else ego
        condition, ego_cond, origin = gen.denoising_conditions(scene, status)
        scheduler = _scheduler(gen, device, fork_step)
        x = mid.float()
        for i in range(fork_step, gen.inference_steps):
            sigma = scheduler.sigmas[i].to(device)
            pred = gen.predict_data(x, sigma.expand(len(scene)), condition, ego_cond, raw_goals, origin)
            x = scheduler.step((x-pred.float())/sigma, scheduler.timesteps[i], x).prev_sample
        return x


def _event_window(event_s):
    time = np.arange(POSES+1, dtype=np.float64) * .5
    peak = np.clip(event_s, .5, 3.)
    left, right = max(0., peak-1.5), min(3.5, peak+1.5)
    u = np.clip(np.where(time <= peak, (time-left)/(peak-left), (right-time)/(right-peak)), 0., 1.)
    bump = u**3 * (10. + u*(-15. + 6.*u))
    return time, bump


def _tangent_yaw(xy, new_xy, yaw):
    before, after = xy[2:]-xy[:-2], new_xy[2:]-new_xy[:-2]
    cross = before[:, 0]*after[:, 1] - before[:, 1]*after[:, 0]
    valid = (np.linalg.norm(before, axis=1) > .05) & (np.linalg.norm(after, axis=1) > .05)
    delta_yaw = np.where(valid, np.arctan2(cross, (before*after).sum(axis=1)), 0.)
    return yaw[1:] + np.r_[delta_yaw, 0.]


def _encode_template(xy, yaw, std):
    return np.column_stack((np.diff(xy, axis=0)/std, np.cos(yaw), np.sin(yaw)))


def _direction(plan, origin, std, event_s, event, level):
    """Encoded central difference of two smooth deformations with fixed initial/final pose."""
    time, bump = _event_window(event_s)
    xy = np.vstack((origin[:2], plan[:, :2]))
    yaw = np.unwrap(np.r_[origin[2], plan[:, 2]])
    templates = []
    for sign in (1., -1.):
        if event == 1:
            normal = np.column_stack((-np.sin(yaw), np.cos(yaw)))
            new_xy = xy + sign * LATERAL_M[level] * bump[:, None] * normal
            new_yaw = _tangent_yaw(xy, new_xy, yaw)
        else:
            # Keep local time dilation in [0.5x,1.5x] even when the available window is short.
            max_slope = np.abs(np.diff(bump)).max() / .5
            shift = min(LAG_S[level], .5 / max(max_slope, 1e-8))
            t = time - sign * shift * bump
            new_xy = np.column_stack([np.interp(t, time, column) for column in xy.T])
            new_yaw = np.interp(t[1:], time, yaw)
        templates.append(_encode_template(new_xy, new_yaw, std))
    # The shared per-channel normalization mean cancels. The physical offset sets the magnitude.
    return .5 * (templates[0] - templates[1])


def random_direction(plan, origin, std, event_s, rng):
    """Smooth random displacement of physical XY; each signed path supplies its own tangent yaw."""
    time, bump = _event_window(event_s)
    angle = rng.uniform(-np.pi, np.pi)
    base = np.array([np.cos(angle), np.sin(angle)])
    harmonics = rng.standard_normal((2, 2))
    # Bound the modulation so a draw always has nonzero displacement inside the window.
    harmonics *= .65 / max(1., np.linalg.norm(harmonics, axis=1).sum())
    phase = 2*np.pi*time/4.
    field = base + np.column_stack((np.cos(phase), np.sin(phase))) @ harmonics
    offset = bump[:, None] * field
    xy = np.vstack((origin[:2], plan[:, :2]))
    yaw = np.unwrap(np.r_[origin[2], plan[:, 2]])
    plus, minus = xy + offset, xy - offset
    return .5 * (_encode_template(plus, _tangent_yaw(xy, plus, yaw), std)
                 - _encode_template(minus, _tangent_yaw(xy, minus, yaw), std))


def plan_directions(seed, round_id, token, slots, poses, first_failure, origin, std, *,
                    strategy="planning", audit=None):
    if strategy not in ("planning", "random"):
        raise ValueError(f"Unknown paired-branch strategy: {strategy}")
    slots = np.asarray(slots, dtype=np.int64)
    poses, failures = np.asarray(poses, dtype=np.float64), np.asarray(first_failure, dtype=np.float64)
    if (poses.shape != (len(slots), 4, POSES, 3) or failures.shape != (len(slots), 4, 3)
            or not np.isfinite(poses).all() or not np.isfinite(failures).any(axis=-1).all()
            or np.isnan(failures).any() or np.any(failures < 0) or np.any(failures[np.isfinite(failures)] > 4)):
        raise ValueError("Expected four real failed parent plans per triggered native goal, with timestamps in [0,4]")
    parents = np.empty((len(slots), 6), dtype=np.int64)
    kinds = np.empty_like(parents)
    directions = np.empty((*parents.shape, POSES, 4), dtype=np.float32)
    if strategy == "random" and audit is not None:
        for key in ("reference_l2", "random_l2", "direction_cosine"):
            audit[key] = np.zeros(parents.shape, dtype=np.float64)
    for g, slot in enumerate(slots):
        key = f"drivor-planning-rescue-v1/{seed}/{round_id}/{token}/{slot}".encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
        first = rng.permutation(4)
        parents[g] = [*first, rng.choice(first[1::2]), rng.choice(first[::2])]
        for pair, parent in enumerate(parents[g]):
            failure = failures[g, parent]
            first_s = float(failure.min())
            kinds[g, pair] = rng.choice(np.flatnonzero(np.isclose(failure, first_s, atol=1e-8, rtol=0.)))
            reference = _direction(poses[g, parent], origin, std, first_s, kinds[g, pair], pair % 2).astype(np.float32)
            directions[g, pair] = reference
            if strategy == "random":
                target = float(np.linalg.norm(reference.astype(np.float64)))
                if target == 0.:
                    continue
                key = f"drivor-random-rescue-v1/{seed}/{round_id}/{token}/{slot}/{pair}".encode()
                direction_rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
                vector = random_direction(poses[g, parent], origin, std, first_s, direction_rng)
                directions[g, pair] = vector * (target / np.linalg.norm(vector))
                if audit is not None:
                    actual = directions[g, pair].astype(np.float64)
                    length = np.linalg.norm(actual)
                    audit["reference_l2"][g,pair] = target
                    audit["random_l2"][g,pair] = length
                    audit["direction_cosine"][g,pair] = np.sum(reference * actual) / (target * length)
    return parents, kinds, directions


@torch.no_grad()
def planning_branches(gen, scene, ego, goals, slots, forks, parent_ends, parent_poses, first_failure, seed, round_id, token,
                      *, fork_step=FORK_STEP, strategy="planning"):
    """Use six +/- pairs at the four native parent midpoints. Return CPU tensors and draw-aligned lineage."""
    slots = np.asarray(slots, dtype=np.int64)
    device = scene.device
    status = ego[:, -1] if ego.ndim == 3 else ego
    origin = status[0, :3].detach().cpu().numpy()
    std = gen.delta_std.detach().cpu().numpy().reshape(2)
    parent_ends = torch.as_tensor(parent_ends).detach().cpu()
    parent_poses = torch.as_tensor(parent_poses).detach().cpu()
    audit = {}
    parents, kinds, vectors = plan_directions(seed, round_id, token, slots, parent_poses.numpy(),
                                              first_failure, origin, std, strategy=strategy, audit=audit)
    g = len(slots)
    row = torch.arange(g, device=device)[:, None]
    states = forks.to(device)[row, torch.as_tensor(parents, device=device)]
    sigma = _scheduler(gen, device, fork_step).sigmas[fork_step].item()
    offset = torch.as_tensor(vectors, device=device) * (1.-sigma)
    starts = torch.stack((states+offset, states-offset), dim=2).reshape(g, 12, POSES, 4)
    parents = np.repeat(parents, 2, axis=1)
    kinds = np.repeat(kinds, 2, axis=1)
    raw = goals.index_select(1, torch.as_tensor(np.repeat(slots, 12), device=device))
    terminals = []
    flat = starts.reshape(1, -1, POSES, 4)
    for j in range(0, flat.shape[1], 64):
        terminals.append(advance_suffix(gen, scene, status, raw[:, j:j+64], flat[:, j:j+64], fork_step=fork_step))
    terminal = torch.cat(terminals, dim=1)
    poses = gen.decode_candidates(terminal, status).reshape(g, 12, POSES, 3).cpu()
    terminal = terminal.reshape(g, 12, POSES, 4).cpu()
    if not torch.isfinite(terminal).all() or not torch.isfinite(poses).all():
        raise FloatingPointError(f"Nonfinite planning rescue at {token}")
    starts, forks = starts.cpu().numpy(), forks.cpu().numpy()
    zero = np.zeros((g, 12), dtype=bool)
    duplicate = np.full((g, 12), -1, dtype=np.int64)
    for i in range(g):
        seen = {}
        for j, parent in enumerate(parents[i]):
            x = starts[i, j]
            zero[i, j] = np.linalg.norm(x - forks[i, parent]) <= 1e-6
            key = (parent, b"") if zero[i, j] else (parent, x.tobytes())
            if key in seen:
                prev = seen[key]
                duplicate[i, j] = prev
                poses[i, j], terminal[i, j] = poses[i, prev], terminal[i, prev]
            elif zero[i, j]:
                # A new batch shape may move a replayed float across a safety threshold.
                # Restore the actual observed trajectory and its original labels for a null intervention.
                poses[i, j], terminal[i, j] = parent_poses[i, parent], parent_ends[i, parent]
            seen.setdefault(key, j)
    return terminal, poses, {"parents": parents, "event": kinds, "zero": zero, "duplicate_of": duplicate, **audit}
