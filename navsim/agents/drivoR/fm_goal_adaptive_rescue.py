"""Search in five batches at the seventh Euler step, using a goal's observed labels."""
from dataclasses import dataclass, replace

import numpy as np
import torch

from navsim.agents.drivoR import fm_goal_planning_rescue as planning


SCORE_FIELDS = ("safe", "positive", "negative", "pdm", "ep", "first_failure_s",
                "plan_goal_error_m", "sim_goal_error_m", "plan_goal_heading_error_deg",
                "goal_progress_m", "comfort", "sim_endpoint_local_xy")
FORK_STEP = 7
BATCH_SIZE = 4
MAX_BATCHES = 5
TIMES = np.arange(9) * .5

# For each batch, try four (error gain, start time) combinations. Lags for
# short-range goals and smoothing gains use the same four proposal positions.
ENDPOINT_STEPS = (
    ((.5, 2.), (1., 2.), (.5, 1.), (1., 1.)),
    ((.75, 1.5), (1.25, 2.5), (.75, .5), (1.25, 1.5)),
    ((.375, 1.), (.75, 2.5), (1.25, .5), (1.5, 1.)),
)
SHORT_LAGS = ((.25, .5, -.25, .5), (.15, .40, -.40, .60), (.20, .35, -.35, .65))
SMOOTH_GAINS = ((.35, .65, .85, 1.), (.25, .55, .75, .95), (.20, .45, .70, .90))


@dataclass
class Candidate:
    fork: np.ndarray
    terminal: np.ndarray
    poses: np.ndarray
    score: dict
    batch: int = 0


def _safe_key(candidate):
    s = candidate.score
    xy, yaw = s["plan_goal_error_m"], s["plan_goal_heading_error_deg"]
    sim, short = s["sim_goal_error_m"], s["goal_progress_m"] < 2.
    failures = int(s["comfort"] != 1) + int(xy > .5) + int(yaw > 8.) + int(short and sim > .5)
    excess = max(0., xy/.5-1.) + max(0., yaw/8.-1.) + (max(0., sim/.5-1.) if short else 0.)
    return failures, excess, xy+.02*yaw


def _safe_parents(bank):
    ordered = sorted((candidate for candidate in bank if candidate.score["safe"]), key=_safe_key)
    best = ordered[0]
    # Prefer a genuinely different second safe path; the fourth trial uses it.
    for candidate in ordered[1:]:
        ade = np.linalg.norm(best.poses[:, :2]-candidate.poses[:, :2], axis=1).mean()
        if ade >= .30:
            return best, candidate
    return best, ordered[1] if len(ordered) > 1 else best


def _directed_starts(bank, goal, batch, std, factor):
    best, second = _safe_parents(bank)
    stage = max(0, batch-3)
    starts = []
    for i, (gain, start) in enumerate(ENDPOINT_STEPS[stage]):
        parent = second if i == 3 else best
        score = parent.score
        xy = np.vstack(([0., 0.], parent.poses[:, :2]))
        yaw = np.unwrap(np.r_[0., parent.poses[:, 2]])
        if score["plan_goal_error_m"] > .5 or score["plan_goal_heading_error_deg"] > 8.:
            if batch == 3 and parent.batch == 2:
                start = min(2.5, start+.35)
            u = np.clip((TIMES-start)/(4.-start), 0., 1.)
            w = u*u*(3.-2.*u)
            adjusted = xy + gain*w[:, None]*(goal[:2]-xy[-1])
            angles = planning._tangent_yaw(xy, adjusted, yaw)
            heading_error = np.arctan2(goal[3], goal[2])-angles[-1]
            angles += w[1:]*gain*np.arctan2(np.sin(heading_error), np.cos(heading_error))
        elif score["goal_progress_m"] < 2. and score["sim_goal_error_m"] > .5:
            toward_goal = (goal[:2]-score["sim_endpoint_local_xy"]) @ goal[:2] >= 0.
            lag = SHORT_LAGS[stage][i] * (1. if toward_goal else -1.)
            sample_times = np.clip(TIMES+lag*np.sin(TIMES*np.pi/4.), 0., 4.)
            adjusted = np.column_stack([np.interp(sample_times, TIMES, c) for c in xy.T])
            angles = np.interp(sample_times[1:], TIMES, yaw)
        else:
            smooth = xy.copy()
            smooth[1:-1] = (xy[:-2]+2*xy[1:-1]+xy[2:])/4
            adjusted = xy+(smooth-xy)*SMOOTH_GAINS[stage][i]
            angles = planning._tangent_yaw(xy, adjusted, yaw)
        change = planning._encode_template(adjusted, angles, std)-planning._encode_template(xy, yaw[1:], std)
        starts.append(parent.fork + factor*change.astype(np.float32))
    return starts


def _random_schedule(seed, round_id, token, slots, poses, failures, origin, std):
    parents, vectors = [], []
    # The E5 stream has six +/- pairs, followed by four pairs from a fresh stream.
    for stream, take in ((round_id, 6), (round_id+1, 4)):
        indices, _, directions = planning.plan_directions(seed, stream, token, slots, poses, failures,
                                                         origin, std, strategy="random")
        parents.append(np.repeat(indices[:, :take], 2, axis=1))
        signed = np.stack((directions[:, :take], -directions[:, :take]), axis=2)
        vectors.append(signed.reshape(len(slots), 2*take, 8, 4))
    return np.concatenate(parents, axis=1), np.concatenate(vectors, axis=1)


def _decode_and_score(gen, scene, ego, goals, scorer, token, pending, known):
    """Simulate a new (slot, fork state) once, even when several branches propose it."""
    keys = list(pending)
    poses, terminals = [], []
    raw_goals = goals[0].detach().cpu().numpy()
    status = ego[:, -1] if ego.ndim == 3 else ego
    slot_ids = np.array([key[0] for key in keys], dtype=np.int64)
    for off in range(0, len(keys), 64):
        block = keys[off:off+64]
        ids = torch.as_tensor(slot_ids[off:off+64], device=scene.device)
        forks = torch.from_numpy(np.stack([pending[k] for k in block])).to(scene.device)
        end = planning.advance_suffix(gen, scene, status, goals.index_select(1, ids), forks[None], fork_step=FORK_STEP)
        plan = gen.decode_candidates(end, status)
        if not torch.isfinite(plan).all() or not torch.isfinite(end).all():
            raise FloatingPointError(f"Nonfinite adaptive rescue at {token}")
        terminals.append(end[0].cpu().numpy())
        poses.append(plan[0].cpu().numpy())
    if not keys:
        return
    groups = [slice(off, off+128) for off in range(0, len(keys), 128)]
    poses, terminals = np.concatenate(poses), np.concatenate(terminals)
    scores = scorer.score([token]*len(groups), [poses[g] for g in groups],
                          [raw_goals]*len(groups), [slot_ids[g] for g in groups])
    for block, metrics in zip(groups, scores, strict=True):
        for j, key in enumerate(keys[block]):
            row = block.start+j
            known[key] = Candidate(pending[key], terminals[row], poses[row],
                                   {k: metrics[k][j] for k in SCORE_FIELDS})


@torch.no_grad()
def search_adaptive(old, scene, ego, goals, trigger_slots, forks, terminals, poses, initial_scores,
                    scorer, seed, round_id, token):
    """Return only attempted branches, preserving chronological order within every source slot."""
    slots = np.asarray(trigger_slots, dtype=np.int64)
    native_shape = (len(slots), BATCH_SIZE)
    if (len(set(slots.tolist())) != len(slots) or tuple(forks.shape) != (*native_shape, 8, 4)
            or tuple(terminals.shape) != tuple(forks.shape) or tuple(poses.shape) != (*native_shape, 8, 3)):
        raise ValueError("Expected four distinct native draw positions per triggered goal")
    for name in SCORE_FIELDS:
        if np.shape(initial_scores[name])[:2] != native_shape:
            raise ValueError(f"Misaligned initial adaptive rescue label: {name}")
    negative = np.asarray(initial_scores["negative"], dtype=bool)
    positive = np.asarray(initial_scores["positive"], dtype=bool)
    safe = np.asarray(initial_scores["safe"], dtype=bool)
    if (not np.array_equal(negative, ~safe) or not negative.any(axis=1).all() or positive.any()):
        raise ValueError("Adaptive rescue requires a negative and no positive in every initial group")
    if not len(slots):
        empty = {k: np.asarray(v).reshape((-1, *np.shape(v)[2:])) for k, v in initial_scores.items()}
        return slots, torch.empty((0, 8, 4), dtype=terminals.dtype), empty, []
    raw = goals[0].detach().cpu().numpy()
    status = ego[:, -1] if ego.ndim == 3 else ego
    origin = status[0, :3].detach().cpu().numpy()
    std = old.delta_std.detach().cpu().numpy().reshape(2)
    factor = 1.-float(planning._scheduler(old, scene.device, FORK_STEP).sigmas[FORK_STEP])
    forks, terminals, poses = [x.detach().cpu().numpy() for x in (forks, terminals, poses)]
    banks, known = {}, {}
    for i, slot in enumerate(slots):
        bank = [Candidate(forks[i, j], terminals[i, j], poses[i, j],
                          {k: initial_scores[k][i, j] for k in SCORE_FIELDS}) for j in range(BATCH_SIZE)]
        banks[slot] = bank
        for parent in bank:
            known.setdefault((slot, parent.fork.tobytes()), parent)

    no_safe = ~safe.any(axis=1)
    random_by_slot = {}
    if no_safe.any():
        ids = slots[no_safe]
        parents, vectors = _random_schedule(seed, round_id, token, ids, poses[no_safe],
                                            initial_scores["first_failure_s"][no_safe], origin, std)
        random_by_slot = dict(zip(ids, zip(parents, vectors, strict=True), strict=True))

    extra_slots, extra, modes = [], [], []
    for batch in range(1, MAX_BATCHES+1):
        pending, requests = {}, []
        for slot, bank in banks.items():
            if any(c.score["positive"] for c in bank):
                continue
            if any(c.score["safe"] for c in bank):
                mode = "directed"
                starts = _directed_starts(bank, raw[slot], batch, std, factor)
            else:
                mode = "random1" if batch == 1 else "random2"
                parents, vectors = random_by_slot[slot]
                start = (batch-1)*BATCH_SIZE
                starts = []
                for j in range(start, start+BATCH_SIZE):
                    parent = bank[parents[j]]
                    delta = factor*vectors[j]
                    z = parent.fork + (delta if batch == 1 else 2.*delta)
                    if batch == 1 and np.linalg.norm(z-parent.fork) <= 1e-6:
                        z = parent.fork  # E5 restores the original label for a null intervention.
                    starts.append(z)
            for z in starts:
                key = (slot, z.tobytes())
                if key not in known:
                    pending.setdefault(key, z)
                requests.append((mode, key))
        if not requests:
            break
        _decode_and_score(old, scene, ego, goals, scorer, token, pending, known)
        for mode, key in requests:
            slot = key[0]
            candidate = replace(known[key], batch=batch)
            banks[slot].append(candidate)
            extra.append(candidate)
            extra_slots.append(slot)
            modes.append(mode)
    scores = {k: np.stack([c.score[k] for c in extra]) for k in SCORE_FIELDS}
    return np.asarray(extra_slots, dtype=np.int64), torch.from_numpy(np.stack([c.terminal for c in extra])), scores, modes
