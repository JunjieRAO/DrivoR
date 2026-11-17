"""DiffusionNFT objective for the FM1 native clean trajectory predictor."""

import math

import torch


def _normalized_mse(prediction, target):
    error = prediction - target
    normalizer = error.detach().abs().mean(dim=(-2, -1)).clamp_min(1e-5)
    return error.square().mean(dim=(-2, -1)) / normalizer


def nft_loss(current_gen, old_gen, scene_features, ego_status, terminal, weights, beta=1.0,
             candidate_multipliers=None):
    """Train on one encoded rollout [T,4] and one positive probability per row."""
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("NFT beta must be positive and finite")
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
    context = scene_features.detach()
    ego = ego_status.detach()
    r = weights.detach().to(target)
    state, sigma = current_gen.training_input(target)
    with torch.no_grad():
        anchor = old_gen.predict_data(state, sigma, *old_gen.conditioning_inputs(context, ego)).float()
    prediction = current_gen.predict_data(state, sigma, *current_gen.conditioning_inputs(context, ego)).float()
    delta = prediction - anchor
    positive = _normalized_mse(anchor + beta * delta, target)
    negative = _normalized_mse(anchor - beta * delta, target)
    candidate_loss = r * positive + (1 - r) * negative
    if candidate_multipliers is not None:
        candidate_loss = candidate_loss * candidate_multipliers.detach().to(candidate_loss)
    loss = candidate_loss.mean() / beta
    return loss, {
        "nft_loss": loss.detach(),
        "positive_loss": positive.detach().mean(),
        "negative_loss": negative.detach().mean(),
        "old_deviation_mse": delta.detach().square().mean(),
    }
