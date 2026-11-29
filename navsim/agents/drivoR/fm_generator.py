import math

import torch
from torch import nn
from torch.nn import functional as F
from diffusers import FlowMatchEulerDiscreteScheduler
from navsim.agents.drivoR.layers.flow_drive_dit import DiT


class GoalQueryBlock(nn.Module):
    """Deterministic scene-adaptive goal decoder block (inter-query SA + visual CA + FFN)."""

    def __init__(self, dim, heads, dropout=0.1, mlp_ratio=4.0):
        super().__init__()
        mlp_dim = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout, batch_first=True)
        self.norm2_q = nn.LayerNorm(dim)
        self.norm2_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, heads, dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
        )

    def forward(self, x, scene_encoding, scene_mask):
        q = self.norm1(x)
        x = x + self.self_attn(q, q, q, need_weights=False)[0]
        x = x + self.cross_attn(
            self.norm2_q(x),
            self.norm2_kv(scene_encoding),
            self.norm2_kv(scene_encoding),
            key_padding_mask=scene_mask,
            need_weights=False,
        )[0]
        x = x + self.mlp(self.norm3(x))
        return x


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
        goal_loss_weight = float(fm.get("goal_loss_weight", 1.0)) if hasattr(fm, "get") else float(getattr(fm, "goal_loss_weight", 1.0))
        goal_div_weight = float(fm.get("goal_div_weight", 0.0)) if hasattr(fm, "get") else float(getattr(fm, "goal_div_weight", 0.0))
        goal_layers = int(fm.get("goal_layers", 2)) if hasattr(fm, "get") else int(getattr(fm, "goal_layers", 2))
        if goal_loss_weight < 0 or goal_div_weight < 0 or goal_layers < 1:
            raise ValueError("FM goal weights must be nonnegative and goal_layers positive")
        self.time_interval = float(config.trajectory_sampling.interval_length)
        if not math.isfinite(self.time_interval) or self.time_interval <= 0:
            raise ValueError("FM trajectory interval must be finite and positive")
        self.num_poses = config.num_poses
        self.num_candidates = config.proposal_num
        self.traj_dim = self.num_poses * 4
        self.train_timesteps = fm.train_timesteps
        self.inference_steps = fm.inference_steps
        self.chunk_size = fm.candidate_chunk_size
        self.traj_loss_weight = fm.traj_loss_weight
        self.goal_loss_weight = goal_loss_weight
        self.goal_div_weight = goal_div_weight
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
        self.ego_encoder = nn.Sequential(
            nn.Linear(8, fm.hidden_dim), nn.SiLU(), nn.Linear(fm.hidden_dim, fm.hidden_dim)
        )
        # Stage 1: Deterministic scene-adaptive learned goal queries -> 64 4s goal poses [x, y, cos, sin]
        self.goal_queries = nn.Embedding(self.num_candidates, fm.hidden_dim)
        self.goal_decoder = nn.ModuleList(
            [GoalQueryBlock(fm.hidden_dim, fm.num_heads, fm.dropout, fm.mlp_ratio) for _ in range(goal_layers)]
        )
        self.goal_head = nn.Sequential(
            nn.LayerNorm(fm.hidden_dim),
            nn.Linear(fm.hidden_dim, fm.hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(fm.hidden_dim, 4),
        )
        self.goal_encoder = nn.Sequential(
            nn.Linear(4, fm.hidden_dim), nn.SiLU(), nn.Linear(fm.hidden_dim, fm.hidden_dim)
        )
        # Stage 2: Mode-isolated flattened conditional Flow Matching DiT
        self.dit = DiT(
            n_blocks=fm.n_blocks,
            input_dim=self.traj_dim,
            hidden_dim=fm.hidden_dim,
            heads=fm.num_heads,
            dropout=fm.dropout,
            mlp_ratio=fm.mlp_ratio,
        )

    def conditions(self, scene_features):
        """Visual memory only; ego kinematics and navigation are encoded separately."""
        if isinstance(self.scene_projection, nn.Identity):
            target_dtype = torch.get_autocast_dtype(scene_features.device.type) if torch.is_autocast_enabled(scene_features.device.type) else self.ego_encoder[0].weight.dtype
            encoding = scene_features.to(target_dtype) if scene_features.dtype != target_dtype else scene_features
        else:
            encoding = self.scene_projection(scene_features)
        return {
            "encoding": encoding,
            "mask": torch.zeros(encoding.shape[:2], device=encoding.device, dtype=torch.bool),
        }

    def initial_state(self, ego_status):
        """Physical local pose used only for trajectory encoding and decoding."""
        pose = ego_status[:, :3].float()
        return torch.cat([pose[:, :2], pose[:, 2:3].cos(), pose[:, 2:3].sin()], dim=-1)

    def ego_features(self, ego_status):
        """Pose-invariant kinematics (velocity + acceleration) and 4D navigation command."""
        vel_delta = self.time_interval * ego_status[:, 3:5].float()
        norm_vel = (vel_delta - self.delta_mean) / self.delta_std
        acc_delta = 0.5 * (self.time_interval ** 2) * ego_status[:, 5:7].float()
        norm_acc = acc_delta / self.delta_std
        command = ego_status[:, -4:].float()
        return torch.cat([norm_vel, norm_acc, command], dim=-1)

    def encode_trajectory(self, trajectory, initial_state):
        positions = torch.cat([initial_state[:, None, :2], trajectory[..., :2].float()], dim=1)
        delta = positions[:, 1:] - positions[:, :-1]
        heading = trajectory[..., 2:3].float()
        normalized_delta = (delta - self.delta_mean) / self.delta_std
        return torch.cat([normalized_delta, heading.cos(), heading.sin()], dim=-1)

    def integrate_positions(self, normalized_data, initial_state):
        delta = normalized_data.float()[..., :2] * self.delta_std + self.delta_mean
        origin = initial_state[..., :2]
        while origin.ndim < delta.ndim:
            origin = origin.unsqueeze(-2)
        return origin + delta.cumsum(dim=-2)

    def decode_trajectory(self, normalized_data, initial_state):
        positions = self.integrate_positions(normalized_data, initial_state)
        orientation = normalized_data.float()[..., 2:]
        fallback = initial_state[:, None, 2:].expand_as(orientation)
        orientation = torch.where(orientation.norm(dim=-1, keepdim=True) > 1e-6, orientation, fallback)
        heading = torch.atan2(orientation[..., 1], orientation[..., 0])
        return torch.cat([positions, heading[..., None]], dim=-1)

    def normalize_goal(self, raw_goal, initial_state):
        """Convert physical [..., 4] goal (x, y, cos, sin) into normalized relative goal."""
        origin_xy = initial_state[..., :2]
        while origin_xy.ndim < raw_goal.ndim:
            origin_xy = origin_xy.unsqueeze(-2)
        mean_4s = self.num_poses * self.delta_mean
        std_4s = math.sqrt(self.num_poses) * self.delta_std
        norm_xy = (raw_goal.float()[..., :2] - origin_xy - mean_4s) / std_4s
        orientation = raw_goal.float()[..., 2:]
        norm = orientation.norm(dim=-1, keepdim=True)
        fallback = initial_state[..., 2:]
        while fallback.ndim < orientation.ndim:
            fallback = fallback.unsqueeze(-2)
        unit_heading = torch.where(norm > 1e-6, orientation / norm.clamp_min(1e-6), fallback.expand_as(orientation))
        return torch.cat([norm_xy, unit_heading], dim=-1)

    def encode_goal_condition(self, raw_goal, initial_state, dtype):
        return self.goal_encoder(self.normalize_goal(raw_goal, initial_state).to(dtype))

    def predict_goals(self, condition, ego_cond):
        """Predict K deterministic 4s endpoint goals [B, K, 4] in physical local frame."""
        tokens = ego_cond[:, None, :] + self.goal_queries.weight[None]
        for block in self.goal_decoder:
            tokens = block(tokens, condition["encoding"], condition["mask"])
        return self.goal_head(tokens)

    @staticmethod
    def _goal_diversity_loss(pred_goals):
        if pred_goals.shape[1] < 2:
            return pred_goals.new_zeros(())
        xy = pred_goals.float()[..., :2]
        dist = torch.linalg.norm(xy[:, :, None] - xy[:, None, :], dim=-1, ord=1)
        eye = torch.eye(xy.shape[1], device=xy.device, dtype=torch.bool)[None]
        nearest = dist.masked_fill(eye, float("inf")).amin(dim=-1)
        return -nearest.mean()

    def _select_winner_and_goal_loss(self, pred_goals, initial_state, gt_goal_pose):
        """Select noise-free winner goal query k* by physical 4s XY + unit-heading distance."""
        pred_f = pred_goals.float()
        gt_xy = gt_goal_pose[:, :2].float()
        gt_yaw = gt_goal_pose[:, 2:3].float()
        gt_unit = torch.cat([gt_yaw.cos(), gt_yaw.sin()], dim=-1)

        xy_err = (pred_f[..., :2] - gt_xy[:, None]).abs()
        ori = pred_f[..., 2:]
        ori_norm = ori.norm(dim=-1, keepdim=True)
        fallback = initial_state[:, None, 2:].expand_as(ori)
        pred_unit = torch.where(ori_norm > 1e-6, ori / ori_norm.clamp_min(1e-6), fallback)
        heading_dist = torch.linalg.norm(pred_unit - gt_unit[:, None], dim=-1)

        with torch.no_grad():
            goal_dist = xy_err.detach().sum(dim=-1) + heading_dist.detach()
            winner = goal_dist.argmin(dim=1)

        batch_indices = torch.arange(pred_f.shape[0], device=pred_f.device)
        win_xy_loss = xy_err[batch_indices, winner].mean()
        win_ori_loss = F.mse_loss(ori[batch_indices, winner], gt_unit)
        goal_loss = win_xy_loss + win_ori_loss
        if self.goal_div_weight > 0:
            goal_loss = goal_loss + self.goal_div_weight * self._goal_diversity_loss(pred_f)
        return winner, goal_loss

    def model_timesteps(self, sigma):
        return ((1.0 - sigma.float()) * self.train_timesteps).clamp(0, self.train_timesteps - 1)

    def predict_data(self, noisy_data, sigma, condition, ego_cond, pred_goals, initial_state, goal_indices=None):
        squeeze_k = noisy_data.ndim == 3
        if squeeze_k:
            if noisy_data.shape[1:] != (self.num_poses, 4):
                raise ValueError(f"Expected 3D noisy_data [N,{self.num_poses},4], got {tuple(noisy_data.shape)}")
            noisy_data = noisy_data.unsqueeze(1)
        elif noisy_data.ndim != 4 or noisy_data.shape[2:] != (self.num_poses, 4):
            raise ValueError(f"Expected 4D noisy_data [B,K,{self.num_poses},4], got {tuple(noisy_data.shape)}")

        batch_size, count = noisy_data.shape[:2]
        dtype = condition["encoding"].dtype
        if goal_indices is not None:
            row_ids = torch.arange(batch_size, device=noisy_data.device)
            selected_goals = pred_goals[row_ids, goal_indices]
            if selected_goals.ndim == 2:
                selected_goals = selected_goals.unsqueeze(1)
        elif pred_goals.ndim == 2:
            selected_goals = pred_goals.unsqueeze(1)
        else:
            selected_goals = pred_goals

        goal_cond = self.encode_goal_condition(selected_goals, initial_state, dtype)
        flat_sample = noisy_data.reshape(batch_size, count, self.traj_dim)
        prediction = self.dit(
            flat_sample, self.model_timesteps(sigma), global_cond=condition, ego_cond=ego_cond, goal_cond=goal_cond
        )
        prediction = prediction.reshape(batch_size, count, self.num_poses, 4)
        return prediction.squeeze(1) if squeeze_k else prediction

    def match_goal_indices(self, encoded_targets, pred_goals, initial_state):
        """Deterministically match clean encoded trajectories [N, T, 4] to closest goal queries [N, K, 4]."""
        with torch.no_grad():
            target_pos = self.integrate_positions(encoded_targets, initial_state)[:, -1]
            target_ori = encoded_targets[:, -1, 2:].float()
            t_norm = target_ori.norm(dim=-1, keepdim=True)
            t_unit = torch.where(t_norm > 1e-6, target_ori / t_norm.clamp_min(1e-6), initial_state[:, 2:])
            p_ori = pred_goals.float()[..., 2:]
            p_norm = p_ori.norm(dim=-1, keepdim=True)
            p_unit = torch.where(p_norm > 1e-6, p_ori / p_norm.clamp_min(1e-6), initial_state[:, None, 2:].expand_as(p_ori))
            dist = (pred_goals.float()[..., :2] - target_pos[:, None]).abs().sum(-1) + torch.linalg.norm(p_unit - t_unit[:, None], dim=-1)
            return dist.argmin(dim=1)

    def denoising_conditions(self, scene_features, ego_status):
        """Compute Stage-2 scene and ego inputs without running the goal decoder."""
        condition = self.conditions(scene_features)
        ego_cond = self.ego_encoder(self.ego_features(ego_status).to(condition["encoding"].dtype))
        initial_state = self.initial_state(ego_status)
        return condition, ego_cond, initial_state

    def conditioning_inputs(self, scene_features, ego_status):
        condition, ego_cond, initial_state = self.denoising_conditions(scene_features, ego_status)
        pred_goals = self.predict_goals(condition, ego_cond)
        return condition, ego_cond, pred_goals, initial_state

    def training_input(self, clean_data):
        """Draw a native FM training time and independent unit Gaussian per trajectory."""
        indices = torch.randint(self.train_timesteps, (clean_data.shape[0],), device=clean_data.device)
        sigma = (self.train_timesteps - indices.float()) / self.train_timesteps
        noise = torch.randn_like(clean_data)
        scale = sigma.view(-1, *([1] * (clean_data.ndim - 1)))
        noisy_data = (1.0 - scale) * clean_data + scale * noise
        return noisy_data, sigma

    def compute_losses(self, scene_features, ego_status, trajectory, *, return_per_scene=False, p2_targets=None):
        condition, ego_cond, pred_goals, initial_state = self.conditioning_inputs(scene_features, ego_status)
        if p2_targets is None:
            winner, goal_loss = self._select_winner_and_goal_loss(pred_goals, initial_state, trajectory[:, -1].float())
        else:
            from navsim.agents.drivoR.fm_goal_multilabel import match_pretraining_goals

            goal_valid = p2_targets["p2_goal_valid"]
            trajectory_valid = p2_targets["p2_fm_valid"]
            if trajectory_valid.dtype != torch.bool or trajectory_valid.shape != trajectory.shape[:1]:
                raise ValueError("P2 expects one boolean p2_fm_valid per scene")
            slots, goal_per_scene = match_pretraining_goals(
                pred_goals, p2_targets["p2_goal_poses"], goal_valid, initial_state[:, 2:]
            )
            expert_valid = goal_valid[:, 0] & trajectory_valid
            # DDP averages gradients across ranks; normalize each objective by its own global sample count.
            counts = torch.stack((goal_valid.any(1).sum(), expert_valid.sum())).float()
            world_size = 1
            if self.training and torch.distributed.is_initialized():
                torch.distributed.all_reduce(counts)
                world_size = torch.distributed.get_world_size()
            mean_scale = world_size / counts.clamp_min(1)
            goal_loss = goal_per_scene.sum() * mean_scale[0]
            # Invalid rows keep the same forward graph with zero gradient, including on an all-empty rank.
            winner = slots[:, 0].clamp_min(0)
            trajectory = torch.where(expert_valid[:, None, None], trajectory, 0.0)

        clean_data = self.encode_trajectory(trajectory, initial_state)
        noisy_data, sigma = self.training_input(clean_data)
        batch_indices = torch.arange(clean_data.shape[0], device=clean_data.device)
        # Stage 2 learns human motion under the predicted goal assigned to the human endpoint.
        winner_goal = pred_goals[batch_indices, winner].detach()
        prediction = self.predict_data(noisy_data, sigma, condition, ego_cond, winner_goal, initial_state)

        positions = self.integrate_positions(prediction, initial_state)
        if p2_targets is not None or return_per_scene:
            fm_per_scene = (prediction.float() - clean_data).square().mean(dim=(1, 2))
            traj_per_scene = (positions - trajectory[..., :2].float()).abs().mean(dim=(1, 2))
        if p2_targets is None:
            fm_loss = F.mse_loss(prediction.float(), clean_data)
            trajectory_loss = F.l1_loss(positions, trajectory[..., :2].float())
        else:
            fm_per_scene = fm_per_scene * expert_valid
            traj_per_scene = traj_per_scene * expert_valid
            fm_loss = fm_per_scene.sum() * mean_scale[1]
            trajectory_loss = traj_per_scene.sum() * mean_scale[1]
        losses = {"fm_loss": fm_loss, "trajectory_loss": trajectory_loss, "goal_loss": goal_loss}
        if return_per_scene:
            losses["fm_loss_per_scene"] = fm_per_scene
            losses["trajectory_loss_per_scene"] = traj_per_scene
            if p2_targets is not None:
                losses["p2_source_slots"] = slots
                losses["p2_expert_trajectory_valid"] = expert_valid
            with torch.no_grad():
                target_xy, target_yaw = trajectory[:, -1, :2].float(), trajectory[:, -1, 2].float()
                if p2_targets is not None:
                    expert_pose = p2_targets["p2_goal_poses"][:, 0].float()
                    target_xy, target_yaw = expert_pose[:, :2], torch.atan2(expert_pose[:, 3], expert_pose[:, 2])
                losses["winner_distance_m"] = (winner_goal[:, :2].float() - target_xy).norm(dim=-1)
                heading = winner_goal[:, 2:].float()
                heading = torch.where(heading.norm(dim=-1, keepdim=True) > 1e-6, heading, initial_state[:, 2:])
                error = torch.atan2(heading[:, 1], heading[:, 0]) - target_yaw
                losses["winner_heading_error_deg"] = torch.rad2deg(torch.atan2(error.sin(), error.cos()).abs())
                if p2_targets is not None:
                    for key in ("winner_distance_m", "winner_heading_error_deg"):
                        losses[key] = losses[key].masked_fill(~goal_valid[:, 0], float("nan"))
        return losses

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
    def sample_encoded(self, scene_features, ego_status, noise=None, *, source_goals=None):
        """Native Euler endpoints in [normalized dx, normalized dy, cos(yaw), sin(yaw)]."""
        device_type = scene_features.device.type
        with torch.autocast(
            device_type,
            enabled=torch.is_autocast_enabled(device_type),
            dtype=torch.get_autocast_dtype(device_type),
            cache_enabled=False,
        ):
            if source_goals is not None:
                return self._sample_encoded(scene_features, ego_status, noise, source_goals=source_goals)
            return self._sample_encoded(scene_features, ego_status, noise)

    def _sample_encoded(self, scene_features, ego_status, noise, *, source_goals=None):
        batch_size = scene_features.shape[0]
        was_training = self.dit.training
        was_goal_training = self.goal_decoder.training
        self.dit.eval()
        self.goal_decoder.eval()
        try:
            if source_goals is None:
                condition, ego_cond, pred_goals, initial_state = self.conditioning_inputs(scene_features, ego_status)
            else:
                if (source_goals.ndim != 3 or source_goals.shape[0] != batch_size
                        or source_goals.shape[-1] != 4 or source_goals.shape[1] < 1):
                    raise ValueError("Provide physical source goals [B,Q,4] with at least one goal")
                condition, ego_cond, initial_state = self.denoising_conditions(scene_features, ego_status)
                pred_goals = source_goals.detach()
            count = pred_goals.shape[1]
            shape = (batch_size, count, self.num_poses, 4)
            if noise is None:
                noise = torch.randn(shape, device=scene_features.device, dtype=torch.float32)
            if tuple(noise.shape) != shape:
                raise ValueError(f"FM noise shape must be {shape}, received {tuple(noise.shape)}")
            noisy_data = noise.to(device=scene_features.device, dtype=torch.float32)
            scene_chunk = (
                batch_size if self.chunk_size == 0
                else max(1, math.ceil(self.chunk_size / count))
            )
            endpoints = []
            for start in range(0, batch_size, scene_chunk):
                stop = min(start + scene_chunk, batch_size)
                chunk_condition = {key: value[start:stop] for key, value in condition.items()}
                chunk_ego = ego_cond[start:stop]
                chunk_goals = pred_goals[start:stop]
                chunk_init = initial_state[start:stop]
                sample = noisy_data[start:stop].clone()
                scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=self.train_timesteps)
                scheduler.set_timesteps(self.inference_steps, device=sample.device)
                for step_index, timestep in enumerate(scheduler.timesteps):
                    sigma = scheduler.sigmas[step_index].to(sample.device)
                    prediction = self.predict_data(
                        sample, sigma.expand(stop - start), chunk_condition, chunk_ego, chunk_goals, chunk_init
                    )
                    velocity = (sample - prediction.float()) / sigma
                    sample = scheduler.step(velocity, timestep, sample).prev_sample
                endpoints.append(sample)
        finally:
            self.dit.train(was_training)
            self.goal_decoder.train(was_goal_training)
        return torch.cat(endpoints, dim=0)
