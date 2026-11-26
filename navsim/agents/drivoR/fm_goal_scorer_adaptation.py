"""Adapt the five native NAVSIM ranking heads on the frozen E4 proposal distribution."""
import math

import torch
import torch.nn.functional as F


HEADS = {
    "no_at_fault_collisions": "nc",
    "drivable_area_compliance": "dac",
    "time_to_collision_within_bound": "ttc",
    "ego_progress": "ep",
    "comfort": "comfort",
}
STATE_PREFIX = "agent._drivor_model.scorer.pred_score."
RANK_WEIGHTS = {"noc": 1., "dac": 1., "ddc": 0., "ttc": 5., "ep": 5., "comfort": 2.}


def freeze_for_scorer(agent):
    agent.eval().requires_grad_(False)
    heads = agent._drivor_model.scorer.pred_score
    params = []
    for key in HEADS:
        heads[key].requires_grad_(True)
        params.extend(heads[key].parameters())
    if not params:
        raise ValueError("No native scorer output parameters")
    return tuple(params)


def stable_rank(pred_logit):
    """The native NAVSIM log-ranking formula evaluated stably for the pairwise gradient."""
    log_nc = F.logsigmoid(pred_logit["no_at_fault_collisions"])
    log_dac = F.logsigmoid(pred_logit["drivable_area_compliance"])
    terms = torch.stack([F.logsigmoid(pred_logit[key]) for key in (
        "time_to_collision_within_bound", "ego_progress", "comfort")])
    weights = terms.new_tensor([5., 5., 2.]).log().view(3, 1, 1)
    return log_nc + log_dac + torch.logsumexp(terms + weights, dim=0)


def component_losses(logits, labels, shape):
    """Native five-head BCE, averaged within each scene's deployment slots."""
    bces = {}
    for key, label in HEADS.items():
        logit = logits[key]
        if logit.shape != shape or not torch.isfinite(logit).all():
            raise ValueError(f"Invalid output head {key}")
        target = labels[label]
        if target.shape != shape or not torch.isfinite(target).all() or ((target < 0) | (target > 1)).any():
            raise ValueError(f"Invalid official {label} label")
        target = (labels[label] == 1) if label == "nc" else labels[label]
        bces[label] = F.binary_cross_entropy_with_logits(logit,target.to(logit),reduction="none").mean(1)
    return bces


def adaptation_loss(output, labels, pair_weight=.25):
    """Return the sum of per-scene objectives. The caller divides by the global scene count."""
    logits, native_rank = output["pred_logit"], output["pdm_score"].detach()
    if native_rank.ndim != 2 or native_rank.size(1) == 0:
        raise ValueError("Expected a nonempty [scene,slot] native rank matrix")
    if not math.isfinite(pair_weight) or pair_weight < 0 or (native_rank.isnan() | native_rank.isposinf()).any():
        raise ValueError("Invalid native ranking scores or pair coefficient")
    for key in (*HEADS.values(), "pdm", "safe"):
        target = labels[key]
        if (target.shape != native_rank.shape or not torch.isfinite(target).all() or
                ((target < 0) | (target > 1)).any()):
            raise ValueError(f"Invalid official {key} label")
    safe = (labels["nc"] == 1) & (labels["dac"] == 1) & (labels["ttc"] == 1)
    if not torch.equal(labels["safe"],safe):
        raise ValueError("Official safety disagrees with NC/DAC/TTC")
    pdm = labels["pdm"]
    chosen = native_rank.argmax(1,keepdim=True)
    chosen_unsafe = ~safe.gather(1,chosen)
    chosen_pdm = pdm.gather(1,chosen)
    better = chosen_unsafe & safe & (pdm > chosen_pdm)
    pairs = better.sum(1)
    rank = stable_rank(logits)
    pair = F.softplus(rank.gather(1,chosen)-rank).masked_fill(~better,0.).sum(1) / pairs.clamp_min(1)
    bces = component_losses(logits, labels, native_rank.shape)
    component = torch.stack(tuple(bces.values())).mean(0)
    total = component + pair_weight*pair
    stats = {"scenes": len(pairs), "selected_unsafe": chosen_unsafe.sum(), "selected_safe": (~chosen_unsafe).sum(),
             "all_unsafe_scenes": (~safe.any(1)).sum(), "safe_candidates": safe.sum(), "candidates": safe.numel(),
             "paired_scenes": (pairs>0).sum(), "pairs": pairs.sum(), "selected_pdm": chosen_pdm.sum(),
             "selected_ep": labels["ep"].gather(1,chosen).sum(), "oracle_pdm": pdm.amax(1).sum(),
             "component_loss": component.detach().sum(), "pair_loss": pair.detach().sum(),
             "objective": total.detach().sum(), **{k+"_bce": v.detach().sum() for k,v in bces.items()}}
    return total.sum(), stats


def _head_state(agent):
    heads = agent._drivor_model.scorer.pred_score
    return {STATE_PREFIX + key + "." + name: tensor for key in HEADS for name,tensor in heads[key].state_dict().items()}


def _head_key(key):
    return any(key.startswith(STATE_PREFIX+h+".") for h in HEADS)


def make_scorer_checkpoint(base_path, agent, optimizer, round_id, metadata):
    base = torch.load(base_path,map_location="cpu",weights_only=False,mmap=True)
    state = base["state_dict"].copy()
    updates = _head_state(agent)
    if set(updates) != {k for k in state if _head_key(k)}:
        raise ValueError("Checkpoint scorer keys differ from the native five output heads")
    for key, tensor in updates.items():
        if tensor.shape != state[key].shape or tensor.dtype != state[key].dtype:
            raise ValueError(f"Checkpoint scorer architecture mismatch at {key}")
        state[key] = tensor.detach().cpu().clone()
    return {"state_dict": state,"epoch": 0,"global_step": round_id,"nft": {**metadata,"round": round_id},
            "pytorch-lightning_version": base["pytorch-lightning_version"],
            "scorer_training_state": {"version":1, "optimizer":optimizer.state_dict()}}


def restore_scorer_checkpoint(ckpt, agent, optimizer, metadata):
    completed = ckpt["global_step"]
    if (completed < 1 or ckpt["nft"] != {**metadata,"round":completed}
            or ckpt["scorer_training_state"]["version"] != 1):
        raise ValueError("Resume checkpoint round or scorer training identity differs")
    source = ckpt["state_dict"]
    current = {"agent."+k:v for k,v in agent.state_dict().items()}
    if source.keys() != current.keys():
        raise ValueError("Resume checkpoint model keys differ")
    # The caller has already strictly loaded and identified the E4 generator.
    # Validate the complete frozen backbone before copying only the five trained heads.
    with torch.no_grad():
        for key,value in current.items():
            other=source[key]
            if (other.shape != value.shape or other.dtype != value.dtype or
                    (not _head_key(key) and not torch.equal(other.cpu(),value.cpu()))):
                raise ValueError(f"Resume checkpoint differs from E4 at {key}")
        for key,value in _head_state(agent).items():
            value.copy_(source[key])
    optimizer.load_state_dict(ckpt["scorer_training_state"]["optimizer"])
    return completed
