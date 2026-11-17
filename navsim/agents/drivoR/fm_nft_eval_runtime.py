"""Paired FM1 evaluation using the native eight-step generator and frozen DrivoR scorer."""
import copy
import hashlib
from pathlib import Path

import torch

from navsim.agents.drivoR.fm_nft_runtime import (
    _CONFIG, _read_config, index_metric_scenes, load_agent, scene_features_batch,
)


def load_test_index(data_root, metric_cache):
    spec = _read_config(_CONFIG / "common/train_test_split/scene_filter/navtest.yaml")
    allowed = set(spec["tokens"])
    index = index_metric_scenes(Path(data_root), metric_cache, "test", set(spec["log_names"]),
                                allowed, spec["num_history_frames"])
    missing = allowed.difference(index)
    if missing:
        raise ValueError(f"Missing navtest metric cache for {len(missing)} official tokens, e.g. {min(missing)}")
    return index


def select_test_tokens(index, seed, max_scenes=0):
    if max_scenes < 0:
        raise ValueError("max_scenes must be 0 (all scenes) or positive")
    def ordering(token):
        return hashlib.sha256(f"drivor-fm1:scene:{seed}:{token}".encode()).digest(), token
    tokens = sorted(index, key=ordering)
    return tokens[:max_scenes] if max_scenes else tokens


def paired_noise(tokens, seed, device, num_candidates, num_poses):
    """One native Gaussian per token, independent of batch, device index or worker rank."""
    device = torch.device(device)
    noise = []
    for token in tokens:
        digest = hashlib.sha256(f"drivor-fm1:noise:{seed}:{token}".encode()).digest()
        generator = torch.Generator(device=device).manual_seed(int.from_bytes(digest[:8], "little") % (2**63 - 1))
        noise.append(torch.randn((num_candidates, num_poses, 4), device=device, generator=generator,
                                 dtype=torch.float32))
    return torch.stack(noise)


def load_policies(agent_config, base_checkpoint, nft_checkpoints, device):
    """Share frozen encoder/scorer only after verifying the corresponding checkpoint tensors."""
    if "baseline" in nft_checkpoints:
        raise ValueError("The policy name 'baseline' is reserved")
    agent = load_agent(agent_config, base_checkpoint, device)
    initial = agent._drivor_model.fm_generator
    generators = {"baseline": initial}
    prefix = "agent._drivor_model.fm_generator."
    base = torch.load(base_checkpoint, map_location="cpu", weights_only=False, mmap=True)["state_dict"]
    frozen_keys = [k for k in base if not k.startswith(prefix)]
    for name, path in nft_checkpoints.items():
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
        if base.keys() != state.keys():
            raise ValueError(f"{path} uses a different FM1 model state")
        for key in frozen_keys:
            if not torch.equal(base[key], state[key]):
                raise ValueError(f"{path}: frozen tensor differs from baseline: {key}")
        updated = copy.deepcopy(initial)
        updated.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}, strict=True)
        generators[name] = updated.eval().requires_grad_(False)
    return agent, generators


@torch.inference_mode()
def predict_batch(agent, generators, index, tokens, device, seed):
    """Return each policy's native proposals [B,K,8,3] and selected indices [B] on CPU."""
    features = scene_features_batch(agent, index, tokens, device)
    model = agent._drivor_model
    scene = model.encode_visual_scene(features)
    ego_history = features["ego_status"]
    ego_token = model.encode_ego(ego_history)
    baseline = generators["baseline"]
    noise = paired_noise(tokens, seed, device, baseline.num_candidates, baseline.num_poses)
    draws = {}
    for name, generator in generators.items():
        proposals = generator.sample(scene, ego_history[:, -1], noise=noise)
        native_scores = model.score_proposals(proposals, ego_token, scene)["pdm_score"]
        if not torch.isfinite(proposals).all() or not torch.isfinite(native_scores).all():
            raise ValueError(f"Nonfinite {name} proposal or scorer output at scene {tokens[0]}")
        draws[name] = proposals.cpu(), native_scores.argmax(dim=1).cpu()
    return draws

