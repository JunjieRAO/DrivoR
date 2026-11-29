"""Scene-balanced multi-goal supervision from independently simulated navtrain labels."""
from collections import Counter
import csv
from functools import lru_cache
import hashlib
import json

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.distributed as dist
import torch.nn.functional as F


EXPERT_INDEX = 7
MIN_SPACING_M = 1.
DIVERSITY_START_MPS = 1.
DIVERSITY_FULL_MPS = 8.
DIVERSITY_MARGIN_M = 1.


def target_indices(goals, qualified, static, visit, *, rotate, seed, token):
    """Visit 0 equals static. Later visits prefer least-seen feasible alternatives.

    Replace one static slot at a time, preserving target count and all pairwise
    spacing throughout. This avoids selecting an isolated first target that
    prevents fitting the original number of labels. Keep the qualified expert and best separated EP anchor. In the
    absence of a qualified expert the leading static label is the best EP anchor.
    """
    original = [int(i) for i in static if i >= 0]
    if len(original) != len(set(original)) or any(i >= len(goals) or not qualified[i] for i in original):
        raise ValueError(f"Invalid static goal indices for {token}")
    # The offline extractor writes [qualified expert?, max-EP separated target?, FPS...].
    # Its ordering includes progress and lateral-offset tie breaks for saturated EP.
    fixed_count = 2 if original and original[0] == EXPERT_INDEX else 1
    if not rotate or visit == 0 or len(original) <= fixed_count:
        return original
    distances = np.linalg.norm(goals[:, None, :2] - goals[None, :, :2], axis=-1)
    choices = np.flatnonzero(qualified).tolist()
    counts = Counter(original)
    for turn in range(1, visit + 1):
        selected = original.copy()
        private_seed = hashlib.sha256(f"multigoal/{seed}/{token}/{turn}".encode()).digest()[:8]
        rng = np.random.default_rng(int.from_bytes(private_seed, "little"))
        tie_order = rng.random(len(goals))
        for position in fixed_count + rng.permutation(len(selected) - fixed_count):
            others = selected[:position] + selected[position + 1:]
            feasible = [idx for idx in choices if idx not in others and
                        (not others or np.all(distances[idx, others] >= MIN_SPACING_M))]
            # The current slot is valid by construction. A float32 archive can round
            # an exactly-one-metre pair slightly inward; retain its validated slot.
            if selected[position] not in feasible:
                feasible.append(selected[position])
            selected[position] = min(feasible, key=lambda i: (counts[i], tie_order[i]))
        counts.update(selected)
    return selected


class OfflineGoalBank:
    def __init__(self, root, expected_tokens):
        self.root = root
        self.signature = json.loads((root / "manifest.json").read_text())["signature"]
        if json.loads((root / "summary.json").read_text())["signature"] != self.signature:
            raise ValueError("Offline goal library summary does not match its manifest")
        self.rows = {}
        index = root / "index.csv"
        self.index_hash = hashlib.sha256(index.read_bytes()).hexdigest()
        with index.open(newline="") as stream:
            for record in csv.DictReader(stream):
                token = record["token"]
                if token not in expected_tokens:
                    continue
                if token in self.rows:
                    raise ValueError(f"Duplicate offline goal index row for {token}")
                self.rows[token] = ((record["log_name"], int(record["row_index"]))
                                    if record["status"] == "ok" else None)
        absent = expected_tokens - self.rows.keys()
        if absent:
            raise ValueError(f"Offline index is missing {len(absent)} training tokens, e.g. {min(absent)}")

    @lru_cache(maxsize=12)
    def _shard(self, log_name):
        with np.load(self.root / "shards" / (log_name + ".npz"), allow_pickle=False) as shard:
            return {key: shard[key] for key in ("tokens", "goals", "qualified", "selected_idx", "num_selected")}

    def targets(self, token, visit, rotate, seed):
        location = self.rows[token]
        if location is None:
            return torch.empty((0, 4)), [], False
        log_name, row = location
        shard = self._shard(log_name)
        if shard["tokens"][row] != token:
            raise ValueError(f"Offline index and log shard disagree for {token}")
        goals = shard["goals"][row]
        static = shard["selected_idx"][row]
        chosen = target_indices(goals, shard["qualified"][row], static, visit,
                                rotate=rotate, seed=seed, token=token)
        if goals.shape != (21, 4) or len(chosen) != shard["num_selected"][row] or len(chosen) > 5:
            raise ValueError(f"Unexpected number or shape of offline goals for {token}")
        target = torch.from_numpy(goals[chosen]).float()
        if not target.isfinite().all():
            raise ValueError(f"Nonfinite offline target for {token}")
        return target, chosen, set(chosen) != set(static[static >= 0].tolist())


@torch.no_grad()
def _goal_assignment_cost(pred, target, initial_heading):
    raw_headings = pred[..., 2:]
    length = raw_headings.norm(dim=-1, keepdim=True)
    unit = torch.where(length > 1e-6, raw_headings / length.clamp_min(1e-6), initial_heading)
    return torch.cdist(pred[..., :2], target[..., :2], p=1) + torch.cdist(unit, target[..., 2:])


def match_goals(pred, target, initial_heading):
    """Use the native winner cost and native XY-L1 plus heading-MSE on unique matches."""
    pred = pred.float()
    cost = _goal_assignment_cost(pred, target, initial_heading)
    slot, label = linear_sum_assignment(cost.cpu().numpy())
    aligned_pred = pred[slot.tolist()]
    aligned_target = target[label.tolist()]
    xy = F.l1_loss(aligned_pred[:, :2], aligned_target[:, :2])
    orientation = F.mse_loss(aligned_pred[:, 2:], aligned_target[:, 2:])
    return aligned_pred, xy, orientation


def match_pretraining_goals(pred, target, valid, initial_heading):
    """Match [expert, slow, fast] jointly; return a slot per source (-1 if absent) and loss per scene."""
    batch, num_queries = pred.shape[:2]
    if target.shape != (batch, 3, 4) or valid.shape != (batch, 3) or valid.dtype != torch.bool:
        raise ValueError("P2 expects goal poses [B,3,4] and bool validity [B,3] in expert/slow/fast order")
    pred = pred.float()
    target = torch.where(valid[..., None], target.float(), 0.0)
    costs = _goal_assignment_cost(pred, target, initial_heading[:, None]).cpu().numpy()
    all_sources = valid.detach().cpu().numpy()
    slots = np.full((batch, 3), -1, dtype=np.int64)
    for b, mask in enumerate(all_sources):
        sources = np.flatnonzero(mask)
        if len(sources) > num_queries:
            raise ValueError("Fewer queries than available P2 targets")
        if len(sources):
            query, label = linear_sum_assignment(costs[b][:, sources])
            slots[b, sources[label]] = query
    slots = torch.from_numpy(slots).to(pred.device)
    aligned = pred[torch.arange(batch, device=pred.device)[:, None], slots.clamp_min(0)]
    xy = (aligned[..., :2] - target[..., :2]).abs().mean(-1)
    heading = (aligned[..., 2:] - target[..., 2:]).square().mean(-1)
    scene_loss = ((xy + heading) * valid).sum(1) / valid.sum(1).clamp_min(1)
    return slots, scene_loss


def speed_diversity(matched, speed):
    """Only slots with distinct verified targets repel; saturated minimum spacing is 1 metre."""
    if len(matched) < 2:
        return matched.new_zeros(())
    factor = ((speed - DIVERSITY_START_MPS) / (DIVERSITY_FULL_MPS - DIVERSITY_START_MPS)).clamp(0, 1)
    margin = factor * DIVERSITY_MARGIN_M
    distances = torch.pdist(matched[:, :2])
    return F.relu(margin - distances).mean()


class GoalSupervision:
    def __init__(self, generator, bank, mode, seed, lr, diversity_weight):
        self.generator = generator
        self.bank = bank
        self.rotate = mode == "rotating"
        self.seed = seed
        self.diversity_weight = diversity_weight
        self.visits = Counter()
        self.params = []
        for block in (generator.goal_queries, generator.goal_decoder, generator.goal_head):
            self.params.extend(block.requires_grad_(True).parameters())
        self.optimizer = torch.optim.AdamW(self.params, lr=lr, weight_decay=0.)

    def start_round(self, selected):
        # Each rank sees the same global ordered token list. A token changing rank still
        # gets its correct per-token visit. No model RNG is consumed by target rotation.
        self.round_visits = {}
        for token, _ in selected:
            if token in self.round_visits:
                raise ValueError(f"Scene repeated within a scheduled round: {token}")
            self.round_visits[token] = self.visits[token]
            self.visits[token] += 1
        self.optimizer.zero_grad(set_to_none=True)
        self.stats = Counter()

    def accumulate(self, tokens, scene, ego):
        targets = []
        for token in tokens:
            values, indices, changed = self.bank.targets(token, self.round_visits[token], self.rotate, self.seed)
            self.stats.update(scenes=1, archive_unavailable=int(self.bank.rows[token] is None),
                              labeled_scenes=int(bool(len(indices))), labels=len(indices),
                              revisited=int(self.round_visits[token] > 0), changed_sets=int(changed))
            targets.append(values)
        if not any(len(t) for t in targets):
            return
        with torch.no_grad():
            cond, ego_cond, start = self.generator.denoising_conditions(scene.detach(), ego.detach())
        with torch.enable_grad():
            pred = self.generator.predict_goals(cond, ego_cond)
            scene_losses = []
            for i, target in enumerate(targets):
                if not len(target):
                    continue
                poses, xy, heading = match_goals(pred[i], target.to(pred.device), start[i, 2:])
                diversity = (speed_diversity(poses, ego[i, 3:5].detach().norm()) if self.diversity_weight
                             else pred.new_zeros(()))
                scene_losses.append(xy + heading + self.diversity_weight * diversity)
                self.stats.update(xy=float(xy.detach()), heading=float(heading.detach()),
                                  diversity=float(diversity.detach()))
            torch.stack(scene_losses).sum().backward()

    def finish_round(self, world, device, sum_gradients, max_grad_norm):
        fields = ("scenes", "archive_unavailable", "labeled_scenes", "labels", "revisited", "changed_sets",
                  "xy", "heading", "diversity")
        stats = torch.tensor([self.stats[k] for k in fields], dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(stats)
        n, unavailable, valid, labels, revisited, changed, xy, heading, diversity = stats.tolist()
        norm = 0.
        if valid:
            if world > 1:
                sum_gradients(self.params, device)
            for parameter in self.params:
                parameter.grad.div_(valid)
            norm = float(torch.nn.utils.clip_grad_norm_(self.params, max_grad_norm, error_if_nonfinite=True))
            self.optimizer.step()
        return dict(scenes=int(n), labeled_scenes=int(valid), zero_target_scenes=int(n - valid),
                    archive_unavailable_scenes=int(unavailable), no_qualified_scenes=int(n - valid - unavailable),
                    targets=int(labels), revisited=int(revisited), changed_sets=int(changed),
                    xy_l1_m=xy / valid if valid else None, heading_mse=heading / valid if valid else None,
                    diversity=diversity / valid if valid else None, grad_norm=norm, optimizer_steps=int(valid > 0))

    def checkpoint(self):
        return {"optimizer": self.optimizer.state_dict(), "visits": dict(self.visits)}

    def restore(self, state, expected_visits):
        if sum(state["visits"].values()) != expected_visits:
            raise ValueError("Incomplete multi-goal visit history for the completed rounds")
        self.visits = Counter(state["visits"])
        self.optimizer.load_state_dict(state["optimizer"])
