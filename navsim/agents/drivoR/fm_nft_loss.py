"""DiffusionNFT objective for the FM1 native clean trajectory predictor."""

import math

import torch


@torch.no_grad()
def make_repair_target(seed_encoded, seed_poses, repaired_poses, delta_std):
    """Construct a paired local target and mask from physical rear-axle poses.

    Inputs end in [T,4], [T,3], [T,3]. Identical initial states cancel in
    the increment difference. Retain the old rollout's native heading-vector
    magnitude so that changing orientation does not also supervise magnitude.
    """
    seed = seed_encoded.detach().float()
    original = torch.as_tensor(seed_poses, device=seed.device, dtype=seed.dtype)
    repaired = torch.as_tensor(repaired_poses, device=seed.device, dtype=seed.dtype)
    std = torch.as_tensor(delta_std, device=seed.device, dtype=seed.dtype)
    if (seed.ndim < 2 or seed.shape[-1] != 4 or original.shape != seed.shape[:-1] + (3,)
            or repaired.shape != original.shape or std.shape != (2,)):
        raise ValueError("Expected aligned encoded rollouts, physical [x,y,yaw] poses and two delta scales")
    if not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError("FM1 delta scales must be finite and positive")

    offset = repaired[..., :2] - original[..., :2]
    xy_change = torch.diff(offset, dim=-2, prepend=torch.zeros_like(offset[..., :1, :])) / std
    yaw = repaired[..., 2:3]
    # Length of the chord between unit heading vectors, independent of angle wrapping.
    heading_change = 2 * torch.sin((yaw - original[..., 2:3]) * 0.5).abs()
    heading_change = torch.where(heading_change > 1e-6, heading_change, 0.0)
    old_heading = seed[..., 2:]
    radius = old_heading.norm(dim=-1, keepdim=True)
    # A native zero vector decodes to the initial orientation. Give a changed
    # orientation a unit vector in this degenerate case so it decodes correctly.
    radius = torch.where(radius > 1e-6, radius, 1.0)
    new_heading = radius * torch.cat((yaw.cos(), yaw.sin()), dim=-1)
    target = torch.cat((seed[..., :2] + xy_change,
                        torch.where(heading_change > 0, new_heading, old_heading)), dim=-1)
    mask = torch.cat((xy_change.abs(), heading_change / 2, heading_change / 2), dim=-1)
    total = mask.sum(dim=(-2, -1), keepdim=True)
    if not torch.isfinite(target).all() or not torch.isfinite(total).all() or (total <= 0).any():
        raise ValueError("A local repair must have a finite target and change at least one FM1 component")
    return target, mask / total


def _normalized_mse(prediction, target, component_weights=None):
    error = prediction - target
    if component_weights is not None:
        normalizer = (error.detach().abs() * component_weights).sum(dim=(-2, -1)).clamp_min(1e-5)
        return (error.square() * component_weights).sum(dim=(-2, -1)) / normalizer
    normalizer = error.detach().abs().mean(dim=(-2, -1)).clamp_min(1e-5)
    return error.square().mean(dim=(-2, -1)) / normalizer


def nft_loss(current_gen, old_gen, scene_features, ego_status, terminal, weights, beta=1.0,
             candidate_multipliers=None, component_weights=None, *, source_goals=None,
             positive_endpoint_weight=0.):
    """Train on one encoded rollout [T,4] and one positive probability per row."""
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("NFT beta must be positive and finite")
    if not math.isfinite(positive_endpoint_weight) or positive_endpoint_weight < 0:
        raise ValueError("Positive endpoint weight must be finite and nonnegative")
    if positive_endpoint_weight and source_goals is None:
        raise ValueError("The positive endpoint loss requires recorded physical source goals")
    if terminal.ndim != 3 or terminal.shape[1:] != (current_gen.num_poses, 4):
        raise ValueError("Expected encoded FM1 terminal states [N,T,4]")
    count = terminal.shape[0]
    if scene_features.ndim != 3 or scene_features.shape[0] != count or ego_status.ndim != 2 or ego_status.shape[0] != count:
        raise ValueError("Provide scene features [N,S,D] and ego status [N,E] for each candidate")
    if not count or weights.shape != (count,) or not ((weights >= 0) & (weights <= 1)).all():
        raise ValueError("Expected one NFT probability in [0,1] per candidate")
    if candidate_multipliers is not None and (
        candidate_multipliers.shape != (count,) or not torch.isfinite(candidate_multipliers).all()
        or (candidate_multipliers < 0).any()
    ):
        raise ValueError("Expected one finite nonnegative loss multiplier per candidate")

    target = terminal.detach().float()
    if component_weights is not None:
        component_weights = component_weights.detach().to(target)
        if component_weights.shape != target.shape or (component_weights < 0).any():
            raise ValueError("Expected nonnegative per-component loss weights matching the encoded targets")
        totals = component_weights.sum(dim=(-2, -1), keepdim=True)
        if not torch.isfinite(totals).all() or (totals <= 0).any():
            raise ValueError("Every trajectory needs a finite positive total component weight")
        component_weights = component_weights / totals
    context = scene_features.detach()
    ego = ego_status.detach()
    r = weights.detach().to(target)
    state, sigma = current_gen.training_input(target)
    if source_goals is not None:
        if source_goals.shape != (count, 4):
            raise ValueError("Provide the recorded physical source goal [N,4] for every trajectory")
        goals = source_goals.detach()
        with torch.no_grad():
            old_scene, old_ego, old_origin = old_gen.denoising_conditions(context, ego)
            anchor = old_gen.predict_data(state, sigma, old_scene, old_ego, goals, old_origin).float()
        cur_scene, cur_ego, cur_origin = current_gen.denoising_conditions(context, ego)
        prediction = current_gen.predict_data(state, sigma, cur_scene, cur_ego, goals, cur_origin).float()
    else:
        with torch.no_grad():
            old_cond = old_gen.conditioning_inputs(context, ego)
            goal_indices = old_gen.match_goal_indices(target, old_cond[2], old_cond[3]) if hasattr(old_gen, "match_goal_indices") else None
            if goal_indices is not None:
                anchor = old_gen.predict_data(state, sigma, *old_cond, goal_indices=goal_indices).float()
            else:
                anchor = old_gen.predict_data(state, sigma, *old_cond).float()
        cur_cond = current_gen.conditioning_inputs(context, ego)
        if goal_indices is not None:
            prediction = current_gen.predict_data(state, sigma, *cur_cond, goal_indices=goal_indices).float()
        else:
            prediction = current_gen.predict_data(state, sigma, *cur_cond).float()
    if anchor.ndim == 4:
        err = (anchor - target[:, None]).square()
        if component_weights is not None:
            slots = (err * component_weights[:, None]).sum(dim=(-2, -1)).argmin(dim=1)
        else:
            slots = err.mean(dim=(-2, -1)).argmin(dim=1)
        row_ids = torch.arange(count, device=target.device)
        anchor = anchor[row_ids, slots]
        prediction = prediction[row_ids, slots]
    delta = prediction - anchor
    positive = _normalized_mse(anchor + beta * delta, target, component_weights)
    negative = _normalized_mse(anchor - beta * delta, target, component_weights)
    candidate_loss = r * positive + (1 - r) * negative
    if candidate_multipliers is not None:
        multipliers = candidate_multipliers.detach().to(candidate_loss)
        candidate_loss = candidate_loss * multipliers
    loss = candidate_loss.mean() / beta
    logs = {
        "nft_loss": loss.detach(),
        "positive_loss": positive.detach().mean(),
        "negative_loss": negative.detach().mean(),
        "old_deviation_mse": delta.detach().square().mean(),
    }
    if positive_endpoint_weight:
        # The auxiliary target is the sampled goal in physical metres. Decode the current
        # clean prediction directly so this term is independent of the virtual NFT branches.
        final_xy = current_gen.integrate_positions(prediction, cur_origin)[:, -1]
        distance_m = torch.linalg.vector_norm(final_xy - goals[:, :2], dim=-1)
        row_penalty = ((distance_m - 0.20).clamp_min(0.) / 0.50).square()
        positive_rows = r == 1.
        endpoint_terms = torch.where(positive_rows, row_penalty, 0.)
        if candidate_multipliers is not None:
            endpoint_terms = endpoint_terms * multipliers
        endpoint_loss = endpoint_terms.mean()
        logs.update(endpoint_loss=endpoint_loss.detach(), endpoint_positive_count=positive_rows.sum(),
                    endpoint_active_rows=positive_rows & (distance_m.detach() > 0.20))
        loss = loss + positive_endpoint_weight * endpoint_loss
    return loss, logs
