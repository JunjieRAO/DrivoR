"""Native-source goal screening and independent NAVSIM v1 labels for Goal-FM NFT."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from threading import local

import numpy as np
import shapely
from hydra.utils import instantiate
from nuplan.common.actor_state.tracked_objects_types import AGENT_TYPES
from nuplan.common.maps.maps_datatypes import SemanticMapLayer as Layer

from navsim.agents.drivoR.fm_nft_repair import _independent_quality, batch_proposal_references
from navsim.agents.drivoR.fm_nft_runtime import FM1PDMReward
from navsim.evaluate.pdm_score import get_trajectory_as_array
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import (
    coords_array_to_polygon_array, state_array_to_coords_array,
)
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
    EgoAreaIndex, MultiMetricIndex, StateIndex, WeightedMetricIndex,
)


def _checked(values, shape, name):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"Expected finite {name} with shape {shape}, got {values.shape}")
    return values


def _angle_error(a, b):
    delta = a - b
    return np.abs(np.rad2deg(np.arctan2(np.sin(delta), np.cos(delta))))


def _global_goal_states(cache, goals):
    ego = cache.ego_state.rear_axle
    transform = ego.as_matrix()
    states = np.zeros((len(goals), 1, StateIndex.size()), dtype=np.float64)
    states[:, 0, StateIndex.POINT] = goals[:, :2] @ transform[:2, :2].T + transform[:2, 2]
    states[:, 0, StateIndex.HEADING] = ego.heading + np.arctan2(goals[:, 3], goals[:, 2])
    return states


def _project_route(cache, points):
    """Match native route projection and detect ties separated by >=10 m of arc length."""
    line = cache.centerline.linestring
    points = np.asarray(points, dtype=np.float64)
    s = np.full(len(points), np.nan)
    reliable = np.zeros(len(points), dtype=bool)
    xy = np.asarray(line.coords)
    valid_points = np.isfinite(points).all(axis=1)
    if len(xy) < 2 or not valid_points.any():
        return s, reliable
    xy = xy[:, :2]
    if not np.isfinite(xy).all():
        return s, reliable
    vectors = np.diff(xy, axis=0)
    lengths = np.linalg.norm(vectors, axis=-1)
    keep = lengths > 1e-9
    if not np.any(keep) or not np.isfinite(lengths.sum()):
        return s, reliable
    starts = np.r_[0., np.cumsum(lengths)[:-1]]
    s[valid_points] = cache.centerline.project(shapely.points(points[valid_points]))
    valid = valid_points & np.isfinite(s)
    s[~valid] = np.nan
    if not valid.any():
        return s, reliable
    delta = points[valid, None] - xy[:-1][keep]
    vectors, lengths = vectors[keep], lengths[keep]
    fraction = np.clip(np.einsum("pij,ij->pi", delta, vectors) / lengths**2, 0., 1.)
    distance = np.linalg.norm(delta - fraction[..., None] * vectors, axis=-1)
    locations = starts[keep] + fraction * lengths
    other = np.abs(locations - s[valid, None]) >= 10.
    best_other = np.min(np.where(other, distance, np.inf), axis=1)
    reliable[valid] = best_other - distance.min(axis=1) > .50
    return s, reliable


def _goal_progress(cache, states, vehicle):
    origin = cache.ego_state.rear_axle
    xy = np.vstack(([origin.x, origin.y], states[:, 0, StateIndex.POINT]))
    yaw = np.r_[origin.heading, states[:, 0, StateIndex.HEADING]]
    centers = xy + vehicle.rear_axle_to_center * np.column_stack((np.cos(yaw), np.sin(yaw)))
    s, reliable = _project_route(cache, centers)
    target = s[1:] - s[0]
    direct = np.linalg.norm(centers[1:] - centers[0], axis=1)
    return target, reliable[0] & reliable[1:] & (np.abs(target) <= 2. * direct + 10.)


def _navigation_veto(cache, goals, states, command):
    """Only veto a clearly divergent, mapped branch. Missing/ambiguous evidence retains the goal."""
    veto = np.zeros(len(goals), dtype=bool)
    command = _checked(command, (4,), "navigation command")
    indices = np.flatnonzero(command > .5)
    if len(indices) != 1 or indices[0] == 3 or not cache.route_lane_ids:
        return veto
    direction = (1, 0, -1)[indices[0]]  # left / straight / right in the local (forward,left) frame
    local_yaw = np.rad2deg(np.arctan2(goals[:, 3], goals[:, 2]))
    if direction:
        opposite = (direction * goals[:, 1] <= -2.) & (direction * local_yaw <= -15.)
    else:
        opposite = (np.abs(goals[:, 1]) >= 3.) & (np.abs(local_yaw) >= 45.) & (goals[:, 1] * local_yaw > 0)
    candidates = np.flatnonzero(opposite & (np.linalg.norm(goals[:, :2], axis=1) >= 5.)
                                & (np.abs(local_yaw) <= 135.))
    if not len(candidates):
        return veto
    line = cache.centerline.linestring
    ego = cache.ego_state.rear_axle
    origin = np.array([ego.x, ego.y])
    points = np.vstack((origin, states[candidates, 0, StateIndex.POINT]))
    s, reliable = _project_route(cache, points)
    if not reliable[0] or s[0] + 20. > line.length:
        return veto
    future = np.array(line.interpolate(s[0] + 20.).coords[0][:2]) - origin
    ahead_local = future @ ego.as_matrix()[:2, :2]
    mapped_direction = int(ahead_local[1] > 2.) - int(ahead_local[1] < -2.)
    if mapped_direction != direction or ahead_local[0] <= 0.:
        return veto
    area = cache.drivable_area_map
    route_ids = set(map(str, cache.route_lane_ids))
    lane_types = {Layer.LANE, Layer.LANE_CONNECTOR}
    for i, goal_index in enumerate(candidates, start=1):
        sg = s[i]
        if not reliable[i] or sg <= s[0] or sg < 1. or sg > line.length - 1.:
            continue
        point = shapely.Point(points[i])
        if line.distance(point) < 4.:
            continue
        left = np.array(line.interpolate(sg - 1.).coords[0][:2])
        right = np.array(line.interpolate(sg + 1.).coords[0][:2])
        tangent = right - left
        if (np.linalg.norm(tangent) < 1e-6
                or _angle_error(states[goal_index, 0, StateIndex.HEADING], np.arctan2(tangent[1], tangent[0])) < 45.):
            continue
        lanes = [str(area.tokens[j]) for j in area.query(point, predicate="covered_by")
                 if area.map_types[j] in lane_types]
        veto[goal_index] = bool(lanes) and route_ids.isdisjoint(lanes)
    return veto


def _screen(cache, goals, command, scorer):
    states = _global_goal_states(cache, goals)
    coords = state_array_to_coords_array(states, scorer._vehicle_parameters)
    area = cache.drivable_area_map
    road = area.get_indices_of_map_type([Layer.ROADBLOCK, Layer.INTERSECTION, Layer.DRIVABLE_AREA, Layer.CARPARK_AREA])
    dac = area.points_in_polygons(coords)[road, :, 0, :-1].any(axis=0).all(axis=-1)
    unoccupied = np.ones(len(goals), dtype=bool)
    occupancy = cache.observation[scorer.proposal_sampling.num_poses]
    shape_ids, obj_ids = occupancy.query(coords_array_to_polygon_array(coords)[:, 0], predicate="intersects")
    for i, j in zip(shape_ids, obj_ids):
        token = occupancy.tokens[j]
        if (cache.observation.red_light_token not in token
                and cache.observation.unique_objects[token].tracked_object_type in AGENT_TYPES):
            unoccupied[i] = False
    goal_pass = dac & unoccupied & (np.linalg.norm(goals[:, 2:], axis=1) > 1e-6)
    veto = _navigation_veto(cache, goals, states, command)
    return dict(eligible=goal_pass & ~veto, navigation_veto=veto, goal_pass=goal_pass,
                goal_dac=dac, goal_unoccupied=unoccupied)


def _sim_metrics(scorer):
    nc = scorer._multi_metrics[MultiMetricIndex.NO_COLLISION, 1:].copy()
    dac = scorer._multi_metrics[MultiMetricIndex.DRIVABLE_AREA, 1:].copy()
    ttc = scorer._weighted_metrics[WeightedMetricIndex.TTC, 1:].copy()
    offroad = scorer._ego_areas[1:, :, EgoAreaIndex.NON_DRIVABLE_AREA]
    dac_frame = np.where(offroad.any(axis=1), offroad.argmax(axis=1), np.inf)
    first = np.column_stack((scorer._collision_time_idcs[1:], dac_frame, scorer._ttc_time_idcs[1:]))
    failed = np.column_stack((nc != 1, dac != 1, ttc != 1))
    if not np.array_equal(failed, np.isfinite(first)):
        raise ValueError("Failure timestamps disagree with PDM safety scores")
    ref_progress = scorer._progress_raw[0] * scorer._multi_metrics[:, 0].prod()
    ep, pdm = _independent_quality(scorer, ref_progress)
    return dict(safe=~failed.any(axis=1), first_failure_s=first * scorer.proposal_sampling.interval_length,
                nc=nc, dac=dac, ttc=ttc, ep=ep[1:], pdm=pdm[1:], progress_m=scorer._progress_raw[1:].copy(),
                comfort=scorer._weighted_metrics[WeightedMetricIndex.COMFORTABLE, 1:].copy())


def _positive_labels(dg, reliable, goal_xy_distance, sim_xy, plan_xy, plan_yaw, safe, comfort):
    """Label against the source goal and retain overlapping rejection reasons for diagnostics."""
    # Tiny negative projected progress can describe a stop. Check the physical goal as well.
    near_stop = (dg >= -.50) & (dg < 0.) & (goal_xy_distance <= .50)
    short = dg < 2.
    finite_goal_progress = np.isfinite(dg)
    failures = {
        "route_projection": ~reliable | ~finite_goal_progress,
        "negative_goal_progress": finite_goal_progress & (dg < 0.) & ~near_stop,
        "short_endpoint": finite_goal_progress & short & ~(sim_xy <= .50),
    }
    complete = ~(failures["route_projection"] | failures["negative_goal_progress"] | failures["short_endpoint"])
    failures.update(plan_heading=~(plan_yaw <= 8.), plan_endpoint=~(plan_xy <= .50), comfort=comfort != 1)
    positive = safe & complete & ~(failures["plan_heading"] | failures["plan_endpoint"] | failures["comfort"])
    # A missing measurement cannot establish whether relaxing one threshold would recover the draw.
    relaxation_valid = (finite_goal_progress & np.isfinite(goal_xy_distance) & np.isfinite(plan_xy)
                        & np.isfinite(plan_yaw) & np.isfinite(comfort) & (~short | np.isfinite(sim_xy)))
    return positive, complete, {k: np.broadcast_to(v, positive.shape) for k, v in failures.items()}, relaxation_valid


def _score(cache, plans, goals, slots, simulator, scorer, pose_sampling, safety_only):
    ego = cache.ego_state
    sampling = simulator.proposal_sampling
    ref = get_trajectory_as_array(cache.trajectory, sampling, ego.time_point)
    plans = _checked(plans, (len(plans), 8, 3), "candidate trajectories")
    if not len(plans):
        raise ValueError("Expected at least one candidate trajectory for scoring")
    refs = batch_proposal_references(plans, ego, pose_sampling, sampling)
    sim = simulator.simulate_proposals(np.concatenate((ref[None], refs)), ego)
    scorer.score_proposals(sim, cache.observation, cache.centerline, cache.route_lane_ids, cache.drivable_area_map)
    metrics = _sim_metrics(scorer)
    if safety_only:
        return metrics
    slot_ids = np.asarray(slots)
    if (slot_ids.shape != (len(plans),) or not np.issubdtype(slot_ids.dtype, np.integer)
            or np.any((slot_ids < 0) | (slot_ids >= len(goals)))):
        raise ValueError("Invalid source slot IDs")
    unique, inverse = np.unique(slot_ids, return_inverse=True)
    states = _global_goal_states(cache, goals[unique])
    dg, reliable = _goal_progress(cache, states, scorer._vehicle_parameters)
    dg, reliable = dg[inverse], reliable[inverse]
    target = goals[slot_ids]
    xy = np.linalg.norm(plans[:, -1, :2] - target[:, :2], axis=1)
    yaw = _angle_error(plans[:, -1, 2], np.arctan2(target[:, 3], target[:, 2]))
    sim_xy = np.linalg.norm(sim[1:, -1, StateIndex.POINT] - states[inverse, 0, StateIndex.POINT], axis=1)
    positive, complete, failures, relaxation_valid = _positive_labels(
        dg, reliable, np.linalg.norm(target[:, :2], axis=1), sim_xy,
        xy, yaw, metrics["safe"], metrics["comfort"],
    )
    # Monitor long-goal LQR tracking independently of the positive label.
    with np.errstate(invalid="ignore"):
        long_progress = dict(moving=reliable & np.isfinite(dg) & (dg >= 2.),
                             error_m=metrics["progress_m"] - dg, tolerance_m=np.maximum(.50, .05 * dg))
    metrics.update(positive=positive, negative=~metrics["safe"], goal_progress_m=dg, route_ok=reliable,
                   plan_goal_error_m=xy, sim_goal_error_m=sim_xy, plan_goal_heading_error_deg=yaw,
                   progress_complete=complete, positive_failure_masks=failures,
                   positive_relaxation_valid=relaxation_valid, long_goal_progress=long_progress)
    return metrics


class FMGoalNFTScorer:
    """Batch ragged per-scene CPU jobs, sharing the cache index and isolating each worker's simulator."""

    def __init__(self, metric_cache, num_workers=0):
        native = FM1PDMReward(metric_cache, num_workers=0)
        self.config, self.pose_sampling = native.config, native.pose_sampling
        self.load_cache = lru_cache(maxsize=8)(native.cache.get_from_token)
        self.workers = local()
        self.pool = ThreadPoolExecutor(max_workers=num_workers) if num_workers > 1 else None

    def _run(self, data):
        operation, token, raw_goals, plans, slots, command = data
        goals = _checked(raw_goals, (64, 4), "source goal bank")
        if not hasattr(self.workers, "scorer"):
            self.workers.scorer = instantiate(self.config.scorer)
            self.workers.sim = instantiate(self.config.simulator)
            if not np.isclose(self.workers.scorer.proposal_sampling.time_horizon, 4.):
                raise ValueError("Goal-FM labels require the native four-second scoring horizon")
        cache = self.load_cache(token)
        labels = {}
        if operation in ("screen", "baseline"):
            labels = _screen(cache, goals, command, self.workers.scorer)
        if operation != "screen":
            labels.update(_score(cache, plans, goals, slots, self.workers.sim, self.workers.scorer,
                                 self.pose_sampling, operation in ("baseline", "safety")))
        return labels

    def _batch(self, operation, tokens, goals, plans=None, slots=None, commands=None):
        absent = [None] * len(tokens)
        columns = (tokens, goals, absent if plans is None else plans, absent if slots is None else slots,
                   absent if commands is None else commands)
        if any(len(column) != len(tokens) for column in columns):
            raise ValueError("Inconsistent number of scenes")
        jobs = ((operation, *row) for row in zip(*columns))
        if self.pool is None:
            return list(map(self._run, jobs))
        return list(self.pool.map(self._run, jobs))

    def screen(self, tokens, goals, commands):
        return self._batch("screen", tokens, goals, commands=commands)

    def score(self, tokens, trajectories, goals, slot_ids, safety_only=False):
        """Slot IDs must be the original 0..63 slots passing screen(); safety_only scores all slots."""
        return self._batch("safety" if safety_only else "train", tokens, goals, trajectories, slot_ids)

    def baseline(self, tokens, trajectories, goals, commands):
        """Screen 64 native goals and score one candidate per original slot without filtering any candidate."""
        if any(np.shape(poses) != (64, 8, 3) for poses in trajectories):
            raise ValueError("Baseline difficulty requires one native draw for every one of the 64 slots")
        return self._batch("baseline", tokens, goals, trajectories, commands=commands)

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()
        self.load_cache.cache_clear()
