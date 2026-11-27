"""Fit the deployment scorer on the current generator's unfiltered 64 slots."""
from collections import Counter
import hashlib

import numpy as np
import torch
import torch.nn.functional as F

from navsim.agents.drivoR.fm_goal_nft_model import sample_fixed_goals
from navsim.agents.drivoR.fm_goal_scorer_adaptation import HEADS, STATE_PREFIX, component_losses


EMA_DECAY = 0.95
SCORER_LR = 1e-5
RNG_NAMESPACE = "drivor-e5-online-scorer-native-v1"
COMPONENT_RANK_WEIGHT = 0.25
EP_MIN_GAP = 0.05
RANK_COMPONENTS = ("nc", "dac", "ttc", "ep")


def scorer_parameters(model, full=False):
    """Only modules on the score path. Ego/scene encoders are shared with FM."""
    heads = model.scorer.pred_score
    params = {f"{STATE_PREFIX}{head}.{key}": param
              for head in HEADS for key, param in heads[head].named_parameters()}
    if full:
        for name in ("pos_embed", "scorer_attention"):
            for key, param in getattr(model, name).named_parameters():
                params[f"agent._drivor_model.{name}.{key}"] = param
    return params


def component_ranks(logits, labels):
    """Mean over ordered pairs per scene and head. Rows without pairs contribute zero."""
    losses, counts = {}, {}
    safe = labels["safe"].bool()
    for head, label in HEADS.items():
        if label not in RANK_COMPONENTS:
            continue
        target = labels[label]
        if label == "ep":
            gap = target[:, :, None] - target[:, None, :]
            better = safe[:, :, None] & safe[:, None, :] & (gap >= EP_MIN_GAP)
        else:
            passed = target == 1
            better = passed[:, :, None] & ~passed[:, None, :]
        score = logits[head]
        penalties = F.softplus(score[:, None, :] - score[:, :, None])
        counts[label] = better.sum(dim=(1, 2))
        losses[label] = penalties.masked_fill(~better, 0.).sum(dim=(1, 2)) / counts[label].clamp_min(1)
    return losses, counts


def deployment_noise(tokens, goals, seed, round_id):
    noise = []
    for token in tokens:
        key = f"{RNG_NAMESPACE}/{seed}/{round_id}/{token}".encode()
        stream = torch.Generator(device=goals.device)
        stream.manual_seed(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
        noise.append(torch.randn((64, 8, 4), dtype=goals.dtype, device=goals.device, generator=stream))
    return torch.stack(noise)


class OnlineScorer:
    def __init__(self, agent, *, full=False, component_rank=None):
        self.model = agent._drivor_model
        self.full = full
        self.component_rank = full if component_rank is None else component_rank
        if self.component_rank and not full:
            raise ValueError("Component ranking requires the full score path")
        # The existing NFT optimizer must retain exclusive ownership of the DiT.
        self.params = scorer_parameters(self.model, full)
        if self.model.training or not self.params:
            raise RuntimeError("Expected native evaluation-mode scorer with five trainable heads")
        for parameter in self.params.values():
            parameter.requires_grad_(True)
        self.ema = {key: value.detach().clone() for key, value in self.params.items()}
        self.optimizer = torch.optim.AdamW(self.params.values(), lr=SCORER_LR, weight_decay=0.)

    def start_round(self, groups, size):
        self.stats = {group: Counter() for group in groups}
        self.size = size
        self.optimizer.zero_grad(set_to_none=True)

    @torch.no_grad()
    def accumulate(self, batch, scene, history, goals, reward_scorer, seed, round_id):
        tokens, groups = zip(*batch, strict=True)
        if goals.shape != (len(tokens), 64, 4):
            raise ValueError("Scorer adaptation requires all 64 native goals in slot order")
        noise = deployment_noise(tokens, goals, seed, round_id)
        _, poses = sample_fixed_goals(self.model.fm_generator, scene, history, goals, noise)
        poses = poses.detach()
        if poses.shape != (len(tokens), 64, 8, 3) or not torch.isfinite(poses).all():
            raise FloatingPointError("Invalid native scorer deployment bank")
        rewards = reward_scorer.score(tokens, poses.cpu().numpy(), goals.cpu().numpy(),
                                      [None] * len(tokens), safety_only=True)
        labels = {key: torch.as_tensor(np.stack([r[key] for r in rewards]), device=poses.device)
                  for key in (*HEADS.values(), "safe", "pdm")}
        safe = labels["safe"].bool()
        if not torch.equal(safe, (labels["nc"] == 1) & (labels["dac"] == 1) & (labels["ttc"] == 1)):
            raise ValueError("Inconsistent NC/DAC/TTC deployment labels")
        ego_token = self.model.encode_ego(history)
        with torch.enable_grad():
            result = self.model.score_proposals(poses, ego_token.detach(), scene.detach())
            bces = component_losses(result["pred_logit"], labels, (len(tokens), 64))
            losses = torch.stack(list(bces.values())).mean(0)
            rank_records = {}
            if self.component_rank:
                ranks, counts = component_ranks(result["pred_logit"], labels)
                losses = losses + COMPONENT_RANK_WEIGHT * torch.stack(list(ranks.values())).mean(0)
                for label in RANK_COMPONENTS:
                    rank_records[label + "_rank_loss"] = ranks[label].detach()
                    rank_records[label + "_rank_pairs"] = counts[label]
                    rank_records[label + "_rank_scenes"] = counts[label] > 0
            (losses.sum() / self.size).backward()
        selected = result["pdm_score"].detach().argmax(1, keepdim=True)
        records = {"scenes": torch.ones_like(losses), "candidates": torch.full_like(losses, 64),
                   "safe_candidates": safe.sum(1), "all_safe_scenes": safe.all(1),
                   "all_unsafe_scenes": ~safe.any(1), "objective": losses.detach(),
                   "selected_safe": safe.gather(1, selected)[:, 0],
                   "selected_pdm": labels["pdm"].gather(1, selected)[:, 0],
                   "selected_ep": labels["ep"].gather(1, selected)[:, 0],
                   **{key + "_bce": value.detach() for key, value in bces.items()}, **rank_records}
        for group, values in zip(groups, torch.stack(list(records.values()), dim=1).cpu().tolist(), strict=True):
            self.stats[group].update(dict(zip(records, values, strict=True)))

    @torch.no_grad()
    def finish_round(self, world, device, sum_gradients, merge_stats):
        params = tuple(self.params.values())
        if world > 1:
            sum_gradients(params, device)
        scope_stats = {}
        if self.full:
            for name in ("pos_embed", "scorer_attention", "scorer.pred_score"):
                prefix = f"agent._drivor_model.{name}."
                grads = [p.grad for key, p in self.params.items() if key.startswith(prefix)]
                if not grads or any(g is None for g in grads):
                    raise RuntimeError(f"Missing scorer gradient in {name}")
                scope_stats[name + "_grad_norm"] = float(torch.linalg.vector_norm(
                    torch.stack([torch.linalg.vector_norm(g.detach()) for g in grads])))
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
        self.optimizer.step()
        for key, live in self.params.items():
            self.ema[key].lerp_(live, 1. - EMA_DECAY)
        groups, total = merge_stats(self.stats, world)
        if total["scenes"] != self.size or total["candidates"] != self.size * 64:
            raise RuntimeError("Online scorer did not train on the entire selected deployment bank")
        return {**self.report(total), **scope_stats, "groups": {g: self.report(c) for g, c in groups.items()},
                "optimizer_steps": 1, "ema_updates": 1, "grad_norm_before_clip": grad_norm}

    def report(self, stats):
        n = stats["scenes"]
        counts = ("scenes", "candidates", "safe_candidates", "all_safe_scenes", "all_unsafe_scenes", "selected_safe")
        means = ("objective", "selected_pdm", "selected_ep", *(name + "_bce" for name in HEADS.values()))
        if self.component_rank:
            counts += tuple(k + suffix for k in RANK_COMPONENTS for suffix in ("_rank_pairs", "_rank_scenes"))
            means += tuple(k + "_rank_loss" for k in RANK_COMPONENTS)
        return {**{k: int(stats[k]) for k in counts},
                **{k: stats[k] / n if n else None for k in means}}

    def metadata(self, round_id):
        values = {"version": 2 if self.full else 1, "round": round_id, "ema_decay": EMA_DECAY,
                  "scorer_lr": SCORER_LR, "pair_weight": 0., "bank_source": "current_pre_update",
                  "heads": list(HEADS)}
        if self.full:
            values.update(component_rank_weight=COMPONENT_RANK_WEIGHT if self.component_rank else 0.,
                          rank_components=list(RANK_COMPONENTS) if self.component_rank else [],
                          scope="full_score_path")
            if self.component_rank:
                values["ep_min_gap"] = EP_MIN_GAP
        return values

    def checkpoint(self, round_id):
        return {**self.metadata(round_id),
                "online": {k: v.detach().cpu().clone() for k, v in self.params.items()},
                "ema": {k: v.cpu().clone() for k, v in self.ema.items()},
                "optimizer": self.optimizer.state_dict()}

    @torch.no_grad()
    def restore(self, saved, completed):
        expected = self.metadata(completed)
        if any(saved.get(k) != v for k, v in expected.items()):
            raise ValueError("Incompatible scorer state at the NFT resume round")
        for name, live in (("online", self.params), ("ema", self.ema)):
            src = saved[name]
            if (src.keys() != live.keys() or
                    any(t.shape != src[k].shape or t.dtype != src[k].dtype for k, t in live.items())):
                raise ValueError(f"Incompatible {name} scorer head tensors")
            for key, tensor in live.items():
                tensor.copy_(src[key])
        self.optimizer.load_state_dict(saved["optimizer"])
