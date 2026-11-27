"""Frozen-goal Stage-2 NFT with the native physical goals and Euler trajectory sampler."""
import copy

import torch

from navsim.agents.drivoR.fm_nft_loss import nft_loss


def prepare_goal_generators(agent, *, sampling_steps=8):
    """Keep rollout and training deterministic apart from sampled FM time and noise."""
    agent.requires_grad_(False).eval()
    current = agent._drivor_model.fm_generator
    if current.num_candidates != 64 or current.inference_steps != 8 or current.num_poses != 8:
        raise ValueError("Experiment A expects the native 64-goal, eight-step, eight-pose generator")
    if sampling_steps not in (4, 8):
        raise ValueError("Goal NFT rollout supports 4 or 8 denoising steps")
    current.inference_steps = sampling_steps
    old = copy.deepcopy(current)
    current.dit.requires_grad_(True)
    return current, old


def _latest_ego(ego_status):
    return ego_status[:, -1] if ego_status.ndim == 3 else ego_status


@torch.no_grad()
def get_native_goals(generator, scene_features, ego_status):
    """The frozen Stage-1 bank [B,64,4] before normalization or goal embedding."""
    return generator.conditioning_inputs(scene_features, _latest_ego(ego_status))[2]


@torch.no_grad()
def sample_fixed_goals(generator, scene_features, ego_status, raw_goals, noise):
    """Draw one native rollout per supplied goal/noise row, including repeated goals."""
    ego = _latest_ego(ego_status)
    encoded = generator.sample_encoded(scene_features, ego, noise=noise, source_goals=raw_goals)
    return encoded, generator.decode_candidates(encoded, ego)


def goal_nft_loss(current, old, scene_features, ego_status, raw_goals, terminal, rewards,
                  beta=1.0, candidate_multipliers=None, component_weights=None, *, positive_endpoint_weight=0.):
    """Each encoded rollout keeps its true source goal in both branches of DiffusionNFT."""
    return nft_loss(current, old, scene_features, _latest_ego(ego_status), terminal, rewards,
                    beta=beta, candidate_multipliers=candidate_multipliers,
                    component_weights=component_weights, source_goals=raw_goals,
                    positive_endpoint_weight=positive_endpoint_weight)
