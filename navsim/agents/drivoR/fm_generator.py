import math

import torch
from torch import nn
from torch.nn import functional as F
from diffusers import FlowMatchEulerDiscreteScheduler
from navsim.agents.drivoR.layers.flow_drive_dit import DiT


class FlowMatchingGenerator(nn.Module):
    def __init__(self, config):
        super().__init__()
        fm = config.fm
        if fm.hidden_dim % fm.num_heads:
            raise ValueError("FM hidden_dim must be divisible by num_heads")
        if not 1 <= fm.inference_steps <= fm.train_timesteps:
            raise ValueError("FM inference_steps must be between 1 and train_timesteps")
        if config.proposal_num < 1 or fm.candidate_chunk_size < 0:
            raise ValueError("FM proposal_num must be positive and chunk size nonnegative")
        if fm.traj_loss_weight < 0:
            raise ValueError("FM traj_loss_weight must be nonnegative")
        self.time_interval = float(config.trajectory_sampling.interval_length)
        if not math.isfinite(self.time_interval) or self.time_interval <= 0:
            raise ValueError("FM trajectory interval must be finite and positive")
        self.num_poses = config.num_poses
        self.num_candidates = config.proposal_num
        self.train_timesteps = fm.train_timesteps
        self.inference_steps = fm.inference_steps
        self.chunk_size = fm.candidate_chunk_size
        self.traj_loss_weight = fm.traj_loss_weight
        mean = torch.tensor(list(fm.delta_mean), dtype=torch.float32)
        std = torch.tensor(list(fm.delta_std), dtype=torch.float32)
        if mean.shape != (2,) or not torch.isfinite(mean).all():
            raise ValueError("FM delta_mean must contain two finite values")
        if std.shape != (2,) or not torch.isfinite(std).all() or (std <= 0).any():
            raise ValueError("FM delta_std must contain two finite positive values")
        self.register_buffer("delta_mean", mean)
        self.register_buffer("delta_std", std)
        self.scene_projection = (
            nn.Identity() if config.tf_d_model == fm.hidden_dim
            else nn.Linear(config.tf_d_model, fm.hidden_dim)
        )
        self.navigation_encoder = nn.Sequential(
            nn.Linear(4, fm.hidden_dim), nn.SiLU(), nn.Linear(fm.hidden_dim, fm.hidden_dim)
        )
        self.dit = DiT(
            n_blocks=fm.n_blocks,
            action_dim=4,
            pred_horizon=config.num_poses + 1,
            hidden_dim=fm.hidden_dim,
            heads=fm.num_heads,
            dropout=fm.dropout,
            mlp_ratio=fm.mlp_ratio,
        )

    def conditions(self, scene_features):
        """Visual memory only; navigation is added to the DiT input separately."""
        encoding = self.scene_projection(scene_features)
        return {
            "encoding": encoding,
            "mask": torch.zeros(encoding.shape[:2], device=encoding.device, dtype=torch.bool),
        }

    def initial_state(self, ego_status):
        """Physical local pose used only for trajectory encoding and decoding."""
        pose = ego_status[:, :3].float()
        return torch.cat([pose[:, :2], pose[:, 2:3].cos(), pose[:, 2:3].sin()], dim=-1)

    def motion_prefix(self, ego_status):
        """Noiseless velocity hint; never used as a position integration origin."""
        delta = self.time_interval * ego_status[:, 3:5].float()
        normalized_delta = (delta - self.delta_mean) / self.delta_std
        orientation = torch.zeros_like(normalized_delta)
        orientation[:, 0] = 1.0
        return torch.cat([normalized_delta, orientation], dim=-1)

    def encode_trajectory(self, trajectory, initial_state):
        positions = torch.cat([initial_state[:, None, :2], trajectory[..., :2].float()], dim=1)
        delta = positions[:, 1:] - positions[:, :-1]
        heading = trajectory[..., 2:3].float()
        normalized_delta = (delta - self.delta_mean) / self.delta_std
        return torch.cat([normalized_delta, heading.cos(), heading.sin()], dim=-1)

    def integrate_positions(self, normalized_data, initial_state):
        delta = normalized_data.float()[..., :2] * self.delta_std + self.delta_mean
        return initial_state[:, None, :2] + delta.cumsum(dim=-2)

    def decode_trajectory(self, normalized_data, initial_state):
        positions = self.integrate_positions(normalized_data, initial_state)
        orientation = normalized_data.float()[..., 2:]
        fallback = initial_state[:, None, 2:].expand_as(orientation)
        orientation = torch.where(orientation.norm(dim=-1, keepdim=True) > 1e-6, orientation, fallback)
        heading = torch.atan2(orientation[..., 1], orientation[..., 0])
        return torch.cat([positions, heading[..., None]], dim=-1)

    def model_timesteps(self, sigma):
        return ((1.0 - sigma.float()) * self.train_timesteps).clamp(0, self.train_timesteps - 1)

    def predict_data(self, noisy_data, sigma, motion_prefix, condition, navigation):
        sequence = torch.cat([motion_prefix[:, None], noisy_data], dim=1)
        prediction = self.dit(
            sequence, self.model_timesteps(sigma), global_cond=condition, navigation=navigation
        )
        return prediction[:, 1:]

    def conditioning_inputs(self, scene_features, ego_status):
        condition = self.conditions(scene_features)
        motion_prefix = self.motion_prefix(ego_status)
        navigation = self.navigation_encoder(ego_status[:, -4:].to(condition["encoding"].dtype))
        return motion_prefix, condition, navigation

    def training_input(self, clean_data):
        """Draw a native FM training time and independent unit Gaussian per trajectory."""
        indices = torch.randint(self.train_timesteps, (clean_data.shape[0],), device=clean_data.device)
        sigma = (self.train_timesteps - indices.float()) / self.train_timesteps
        noise = torch.randn_like(clean_data)
        noisy_data = (1.0 - sigma[:, None, None]) * clean_data + sigma[:, None, None] * noise
        return noisy_data, sigma

    def compute_losses(self, scene_features, ego_status, trajectory):
        inputs = self.conditioning_inputs(scene_features, ego_status)
        initial_state = self.initial_state(ego_status)
        clean_data = self.encode_trajectory(trajectory, initial_state)
        noisy_data, sigma = self.training_input(clean_data)
        prediction = self.predict_data(noisy_data, sigma, *inputs)
        fm_loss = F.mse_loss(prediction.float(), clean_data)
        trajectory_loss = F.l1_loss(
            self.integrate_positions(prediction, initial_state), trajectory[..., :2].float()
        )
        return {"fm_loss": fm_loss, "trajectory_loss": trajectory_loss}

    @torch.no_grad()
    def sample(self, scene_features, ego_status, noise=None):
        encoded = self.sample_encoded(scene_features, ego_status, noise)
        return self.decode_candidates(encoded, ego_status)

    def decode_candidates(self, encoded, ego_status):
        """Convert normalized [B,K,T,4] candidates into physical [B,K,T,3] poses."""
        batch_size, count = encoded.shape[:2]
        origins = self.initial_state(ego_status).repeat_interleave(count, dim=0)
        poses = self.decode_trajectory(encoded.flatten(0, 1), origins)
        return poses.reshape(batch_size, count, self.num_poses, 3)

    @torch.no_grad()
    def sample_encoded(self, scene_features, ego_status, noise=None):
        """Native Euler endpoints in [normalized dx, normalized dy, cos(yaw), sin(yaw)]."""
        device_type = scene_features.device.type
        with torch.autocast(
            device_type,
            enabled=torch.is_autocast_enabled(device_type),
            dtype=torch.get_autocast_dtype(device_type),
            cache_enabled=False,
        ):
            return self._sample_encoded(scene_features, ego_status, noise)

    def _sample_encoded(self, scene_features, ego_status, noise):
        batch_size = scene_features.shape[0]
        motion_prefix, condition, navigation = self.conditioning_inputs(scene_features, ego_status)
        shape = (batch_size, self.num_candidates, self.num_poses, 4)
        if noise is None:
            noise = torch.randn(shape, device=scene_features.device, dtype=torch.float32)
        if tuple(noise.shape) != shape:
            raise ValueError(f"FM noise shape must be {shape}, received {tuple(noise.shape)}")
        noisy_data = noise.to(device=scene_features.device, dtype=torch.float32).reshape(-1, self.num_poses, 4)
        total = batch_size * self.num_candidates
        chunk_size = self.chunk_size or total
        was_training = self.dit.training
        self.dit.eval()
        endpoints = []
        try:
            for start in range(0, total, chunk_size):
                stop = min(start + chunk_size, total)
                scene_indices = torch.arange(start, stop, device=scene_features.device) // self.num_candidates
                chunk_condition = {key: value[scene_indices] for key, value in condition.items()}
                chunk_prefix = motion_prefix[scene_indices]
                chunk_navigation = navigation[scene_indices]
                sample = noisy_data[start:stop].clone()
                scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=self.train_timesteps)
                scheduler.set_timesteps(self.inference_steps, device=sample.device)
                for step_index, timestep in enumerate(scheduler.timesteps):
                    sigma = scheduler.sigmas[step_index].to(sample.device)
                    prediction = self.predict_data(
                        sample, sigma.expand(stop - start), chunk_prefix, chunk_condition, chunk_navigation
                    )
                    velocity = (sample - prediction.float()) / sigma
                    sample = scheduler.step(velocity, timestep, sample).prev_sample
                endpoints.append(sample)
        finally:
            self.dit.train(was_training)
        return torch.cat(endpoints, dim=0).reshape(shape)
