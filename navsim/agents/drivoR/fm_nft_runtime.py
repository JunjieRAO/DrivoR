"""Frozen FM1 scene encoding, train-only NAVSIM input and reference-paired v1 rewards."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial
from pathlib import Path
import os
import pickle
from typing import NamedTuple

import numpy as np
import torch
import yaml
from hydra.utils import instantiate
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from omegaconf import OmegaConf
from torch.utils.data import default_collate

from navsim.common.dataclasses import AgentInput, Scene, Trajectory
from navsim.common.dataloader import MetricCacheLoader
from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import EgoAreaIndex, MultiMetricIndex, WeightedMetricIndex
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_geometry_utils import convert_absolute_to_relative_se2_array


_CONFIG = Path(__file__).resolve().parents[2] / "planning/script/config"


def _read_config(path):
    with Path(path).open() as stream:
        return yaml.load(stream, Loader=yaml.CSafeLoader)


def load_agent(agent_config, base_checkpoint, device):
    """Instantiate the saved run's exact model and load Lightning weights strictly."""
    saved = _read_config(agent_config)
    agent_parameters = saved["agent"]
    agent_parameters["checkpoint_path"] = str(base_checkpoint)
    # The released Hydra agent also interpolates trainer and dataloader settings.
    cfg = OmegaConf.create({key: saved[key] for key in ("agent", "trainer", "dataloader")})
    agent = instantiate(cfg.agent)
    checkpoint = torch.load(base_checkpoint, map_location="cpu", mmap=True, weights_only=False)
    state_dict = {key.removeprefix("agent."): value for key, value in checkpoint["state_dict"].items()}
    agent.load_state_dict(state_dict, strict=True)
    agent.requires_grad_(False).eval().to(device)
    generator = agent._drivor_model.fm_generator
    if (generator.num_candidates, generator.num_poses, generator.inference_steps) != (64, 8, 8):
        raise ValueError("Expected FM1 with 64 candidates, eight trajectory poses and eight sampling steps")
    return agent


class SceneLocation(NamedTuple):
    log_path: Path
    sensor_blobs: Path
    history: int


def load_train_index(data_root, metric_cache):
    """The standard v1 cache indexes the NAVSIM scenes; use only official navtrain/train_logs."""
    data_root = Path(data_root)
    split = _read_config(_CONFIG / "training/default_train_val_test_log_split.yaml")
    navtrain = _read_config(_CONFIG / "common/train_test_split/scene_filter/navtrain.yaml")
    train_logs = set(split["train_logs"]) & set(navtrain["log_names"])
    if train_logs.intersection(split["val_logs"]) or train_logs.intersection(split["test_logs"]):
        raise ValueError("Training and evaluation log sets overlap")
    allowed = set(navtrain["tokens"])
    return index_metric_scenes(data_root, metric_cache, "trainval", train_logs, allowed, navtrain["num_history_frames"])


def index_metric_scenes(data_root, metric_cache, data_split, log_names, allowed, history):
    """Join an explicitly selected log/token set with the cache and raw sensor paths."""
    sensor_blobs = data_root / "sensor_blobs" / data_split
    if not sensor_blobs.is_dir():
        raise FileNotFoundError(sensor_blobs)
    locations = {
        name: SceneLocation(data_root / "navsim_logs" / data_split / (name + ".pkl"), sensor_blobs,
                            history)
        for name in log_names
    }
    index = {}
    for token, cache_file in MetricCacheLoader(Path(metric_cache)).metric_cache_paths.items():
        log_name = Path(cache_file).parents[2].name
        if log_name in locations and token in allowed:
            index[token] = locations[log_name]
    if not index:
        raise ValueError(f"No matching scenes with reference metrics at {metric_cache}")
    for location in set(index.values()):
        if not location.log_path.is_file():
            raise FileNotFoundError(location.log_path)
    return index


@lru_cache(maxsize=4)
def _read_log(path):
    # SceneLoader normally materializes every raw frame from every log. Shuffled
    # NFT rounds need only a few scenes at a time, so bound memory on each rank.
    with path.open("rb") as stream:
        frames = pickle.load(stream)
    return frames, {frame["token"]: i for i, frame in enumerate(frames)}


@torch.no_grad()
def scene_features_batch(agent, index, tokens, device):
    builders = agent.get_feature_builders()
    sensors = agent.get_sensor_config()
    batch = []
    for token in tokens:
        location = index[token]
        frames, offsets = _read_log(location.log_path)
        end = offsets[token] + 1
        if end < location.history:
            raise ValueError(f"Insufficient history for train token {token}")
        # Same AgentInput constructor as Dataset.__getitem__ / SceneLoader.get_agent_input_from_token.
        agent_input = AgentInput.from_scene_dict_list(
            frames[end - location.history:end], location.sensor_blobs, location.history, sensors
        )
        features = {}
        for builder in builders:
            features.update(builder.compute_features(agent_input))
        batch.append(features)
    return {key: tensor.to(device) for key, tensor in default_collate(batch).items()}


@torch.no_grad()
def scene_inputs(agent, index, tokens, device):
    features = scene_features_batch(agent, index, tokens, device)
    return agent._drivor_model.encode_visual_scene(features), features["ego_status"][:, -1]


def _logged_experts(index, tokens):
    """Read expert poses and the current frame map name together from each raw log."""
    map_names = []
    num_poses = 8
    poses = np.empty((len(tokens), num_poses, 3), dtype=np.float32)
    for row, token in enumerate(tokens):
        frames, offsets = _read_log(index[token].log_path)
        start = offsets[token]
        window = frames[start:start + num_poses + 1]
        if len(window) != num_poses + 1:
            raise ValueError(f"Expected {num_poses} logged future poses for {token}, found {len(window) - 1}")
        # Use the ego conversion and SE2 transform from Scene.get_future_trajectory;
        # building a full Scene here would also load maps and unrelated annotations.
        map_names.append(window[0].get("map_location"))
        global_poses = np.stack([Scene._build_ego_status(frame).ego_pose for frame in window])
        poses[row] = convert_absolute_to_relative_se2_array(StateSE2(*global_poses[0]), global_poses[1:])
    return torch.from_numpy(poses), map_names


def expert_poses_batch(index, tokens):
    """Logged rear-axle poses at 0.5, ..., 4.0 s in each current ego frame, on CPU."""
    poses, _ = _logged_experts(index, tokens)
    return poses


NEGATIVE_EVENT_WINDOW_SECONDS = (-2.0, 0.5)


class FailureWindows(NamedTuple):
    step_weights: torch.Tensor  # [K,8], normalized per unsafe candidate, zero for safe candidates
    dac_candidates: int
    dac_frames: int
    dac_frames_outside: int
    dac_longest_span_sum_s: float


def first_failure_windows(scorer, pose_sampling, nc, dac, ttc):
    """Time overlap of the union of first-failure windows on the native PDM grid."""
    # The native reference is first and the logged expert last. Neither is an x-.
    offroad = scorer._ego_areas[1:-1, :, EgoAreaIndex.NON_DRIVABLE_AREA]
    first_dac = np.where(offroad.any(axis=1), offroad.argmax(axis=1), np.inf)
    first = np.column_stack((scorer._collision_time_idcs[1:-1], first_dac, scorer._ttc_time_idcs[1:-1]))
    failed = np.column_stack((nc != 1, dac != 1, ttc != 1))
    frame_count = offroad.shape[1]
    if (not np.array_equal(np.isfinite(first), failed)
            or not ((first[failed] >= 0) & (first[failed] < frame_count)).all()):
        raise ValueError("First failure frames disagree with original candidate safety scores")

    dt = scorer.proposal_sampling.interval_length
    durations = np.array([pose_sampling.interval_length, *NEGATIVE_EVENT_WINDOW_SECONDS])
    ticks = np.rint(durations / dt).astype(int)
    step, start_offset, end_offset = ticks
    if (not np.allclose(ticks * dt, durations)
            or frame_count != pose_sampling.num_poses * step + 1):
        raise ValueError("Failure windows and FM1 poses must align with the PDM sampling grid")
    frames = np.arange(frame_count)
    left = first[:, :, None] + start_offset
    right = first[:, :, None] + end_offset
    # Each active tick represents [j*dt, (j+1)*dt). The union counts overlap once.
    intervals = ((left <= frames[:-1]) & (frames[:-1] < right)).any(axis=1)
    mass = intervals.reshape(len(nc), pose_sampling.num_poses, step).sum(axis=2)
    weights = mass / mass.sum(axis=1, keepdims=True).clip(min=1)

    covered_frames = ((left <= frames) & (frames <= right)).any(axis=1)
    last_clear = np.maximum.accumulate(np.where(offroad, -1, frames), axis=1)
    # Span between first and last sample of the longest uninterrupted off-road run.
    longest = ((frames - last_clear).max(axis=1) - 1).clip(min=0) * dt
    return FailureWindows(torch.from_numpy(weights.astype(np.float32)), int(offroad.any(axis=1).sum()),
                          int(offroad.sum()), int((offroad & ~covered_frames).sum()), float(longest.sum()))


class FM1PDMReward:
    """Simulate all proposals once per scene, then compute independent K=1 PDM scores."""

    def __init__(self, metric_cache, num_workers, *, fast_repair_search=False, event_repair_search=False):
        self.cache = MetricCacheLoader(Path(metric_cache))
        self.config = OmegaConf.load(_CONFIG / "pdm_scoring/default_scoring_parameters.yaml")
        self.pose_sampling = TrajectorySampling(num_poses=8, interval_length=0.5)
        self.num_workers = num_workers
        self.fast_repair_search = fast_repair_search
        self.event_repair_search = event_repair_search

    def _score_scene(self, token, poses, scheme_b_route=None, *, repair_all_scenes=False, failure_windows=False):
        cache = self.cache.get_from_token(token)
        if not hasattr(cache, "trajectory"):
            raise ValueError(f"Expected full NAVSIM-v1 reference metric cache for {token}")
        simulator = instantiate(self.config.simulator)
        scorer = instantiate(self.config.scorer)
        ego = cache.ego_state
        sampling = simulator.proposal_sampling

        reference = get_trajectory_as_array(cache.trajectory, sampling, ego.time_point)
        if self.event_repair_search:
            from navsim.agents.drivoR.fm_nft_repair import batch_proposal_references

            plans = batch_proposal_references(poses, ego, self.pose_sampling, sampling)
            states = np.concatenate((reference[None], plans))
        else:
            states = [reference]
            for pose in poses:
                trajectory = transform_trajectory(Trajectory(pose, self.pose_sampling), ego)
                states.append(get_trajectory_as_array(trajectory, sampling, ego.time_point))
            states = np.stack(states)
        simulated = simulator.simulate_proposals(states, ego)
        scorer.score_proposals(simulated, cache.observation, cache.centerline, cache.route_lane_ids,
                               cache.drivable_area_map)

        # Native _aggregate_scores uses max over its entire input. For independent
        # candidate rewards the denominator must match a call with [reference, candidate].
        gates = scorer._multi_metrics.prod(axis=0)
        progress = scorer._progress_raw * gates
        pair_max = np.maximum(progress[0], progress[1:])
        normalized = (gates[1:] != 0).astype(np.float64)
        np.divide(progress[1:], pair_max, out=normalized, where=pair_max > scorer._config.progress_distance_threshold)
        weighted = scorer._weighted_metrics[:, 1:].copy()
        weighted[WeightedMetricIndex.PROGRESS] = normalized
        weights = scorer._config.weighted_metrics_array
        total = gates[1:] * (weighted * weights[:, None]).sum(axis=0) / weights.sum()
        nc = scorer._multi_metrics[MultiMetricIndex.NO_COLLISION, 1:]
        dac = scorer._multi_metrics[MultiMetricIndex.DRIVABLE_AREA, 1:]
        ttc = weighted[WeightedMetricIndex.TTC]
        metrics = np.stack((total, nc, dac, normalized, ttc, weighted[WeightedMetricIndex.COMFORTABLE]))
        if scheme_b_route is None:
            return metrics

        # The logged expert is the last proposal; index zero in simulated is the native reference.
        map_name, maps_root = scheme_b_route[:2]
        eligible = (nc[:-1] == 1) & (dac[:-1] == 1) & (ttc[:-1] == 1)
        eligible &= total[:-1] >= total[-1] + 0.01 - 1e-6
        eligible &= normalized[:-1] >= normalized[-1] - 1e-6
        if not map_name:
            eligible.fill(False)
        elif eligible.any():
            from navsim.agents.drivoR.fm_nft_b_geometry import select_scheme_b_geometry

            eligible = select_scheme_b_geometry(
                cache, map_name, maps_root, simulated[1:-1], simulated[-1], eligible,
            )
        if len(scheme_b_route) == 3 and scheme_b_route[2]:
            from navsim.agents.drivoR.fm_nft_repair import find_road_repair

            # Repair scoring reuses this scorer and overwrites its per-proposal event frames.
            if failure_windows:
                events = first_failure_windows(scorer, self.pose_sampling, nc[:-1], dac[:-1], ttc[:-1])
            original_progress = scorer._progress_raw.copy()
            if self.event_repair_search and repair_all_scenes:
                from navsim.agents.drivoR.fm_nft_event_repair import find_event_repairs

                repair = find_event_repairs(cache, map_name, maps_root, poses, simulated, metrics,
                                            original_progress, simulator, scorer, self.pose_sampling)
            else:
                repair = find_road_repair(cache, map_name, maps_root, poses, simulated, metrics,
                                          original_progress, simulator, scorer, self.pose_sampling,
                                          repair_all_scenes=repair_all_scenes, fast_search=self.fast_repair_search)
            if failure_windows:
                return metrics, eligible, repair, events
            return metrics, eligible, repair
        return metrics, eligible

    @staticmethod
    def _poses_array(tokens, trajectories):
        poses = torch.as_tensor(trajectories).detach().to(device="cpu", dtype=torch.float64).numpy()
        if (poses.ndim != 4 or poses.shape[0] != len(tokens) or not len(tokens)
                or poses.shape[1] < 1 or poses.shape[2:] != (8, 3) or not np.isfinite(poses).all()):
            raise ValueError(f"Expected finite scene trajectories [B,K,8,3], got {poses.shape}")
        return poses

    def _score_scenes(self, tokens, poses, scheme_b_routes=None, *, repair_all_scenes=False, failure_windows=False):
        routes = [None] * len(tokens) if scheme_b_routes is None else scheme_b_routes
        score_scene = partial(self._score_scene, repair_all_scenes=True) if repair_all_scenes else self._score_scene
        if failure_windows:
            score_scene = partial(score_scene, failure_windows=True)
        if self.num_workers > 1 and len(tokens) > 1:
            with ThreadPoolExecutor(max_workers=min(self.num_workers, len(tokens))) as pool:
                return list(pool.map(score_scene, tokens, poses, routes))
        return [score_scene(token, scene, route) for token, scene, route in zip(tokens, poses, routes)]

    @staticmethod
    def _metric_tensors(tokens, metrics):
        result = torch.tensor(np.stack(metrics), dtype=torch.float32)
        if not torch.isfinite(result).all() or (result < 0).any() or (result > 1).any():
            raise ValueError(f"Invalid v1 PDM for scenes {tokens}")
        return dict(zip(("score", "nc", "dac", "ep", "ttc", "comfort"), result.unbind(dim=1)))

    def score_batch(self, tokens, trajectories):
        poses = self._poses_array(tokens, trajectories)
        return self._metric_tensors(tokens, self._score_scenes(tokens, poses))

    def score_scheme_b_batch(self, index, tokens, trajectories, *, maps_root=None, road_repair=False,
                             repair_all_scenes=False, failure_windows=False):
        """Score old candidates and logged experts and select all qualified old positives in one simulation."""
        if repair_all_scenes and not road_repair:
            raise ValueError("repair_all_scenes requires road_repair=True")
        if failure_windows and not repair_all_scenes:
            raise ValueError("failure_windows requires the all-scene road repair scheme")
        poses = self._poses_array(tokens, trajectories)
        expert_poses, map_names = _logged_experts(index, tokens)
        combined = np.concatenate((poses, expert_poses.numpy()[:, None]), axis=1)
        root = maps_root or os.environ.get("NUPLAN_MAPS_ROOT")
        routes = [(name, str(root or index[token].sensor_blobs.parents[1] / "maps"), road_repair)
                  for token, name in zip(tokens, map_names)]
        results = self._score_scenes(tokens, combined, routes, repair_all_scenes=repair_all_scenes,
                                    failure_windows=failure_windows)
        metrics, masks = zip(*(row[:2] for row in results))
        scores = self._metric_tensors(tokens, metrics)
        candidates = {key: value[:, :-1] for key, value in scores.items()}
        experts = {key: value[:, -1:] for key, value in scores.items()}
        ordinary = (candidates, expert_poses, experts, torch.from_numpy(np.stack(masks)))
        if failure_windows:
            return (*ordinary, [row[2] for row in results], [row[3] for row in results])
        if road_repair:
            return (*ordinary, [row[2] for row in results])
        return ordinary


def make_reward(metric_cache, reward_workers=0, *, fast_repair_search=False, event_repair_search=False):
    return FM1PDMReward(metric_cache, reward_workers, fast_repair_search=fast_repair_search,
                        event_repair_search=event_repair_search)

