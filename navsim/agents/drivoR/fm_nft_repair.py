"""Construct local, road-directed DAC repairs for Scheme B training candidates."""

import math
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import shapely as sh
from scipy.interpolate import interp1d
from nuplan.common.geometry.compute import AngularInterpolator

from navsim.agents.drivoR import fm_nft_b_geometry as geo
from navsim.agents.drivoR.fm_nft_continuation import RoadContinuation
from navsim.common.dataclasses import Trajectory
from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
    BBCoordsIndex, MultiMetricIndex, StateIndex, WeightedMetricIndex,
)


@dataclass
class RoadRepairResult:
    seed_index: Optional[int] = None
    poses: Optional[np.ndarray] = None
    tried: int = 0
    passed_four: int = 0
    mean_center_distance: Optional[float] = None
    endpoint_center_distance: Optional[float] = None
    seed_mean_center_distance: Optional[float] = None
    seed_endpoint_center_distance: Optional[float] = None
    raw_progress_delta: Optional[float] = None
    grid_size: int = 0
    full_fallback: bool = False
    pdms: Optional[float] = None
    expert_pdms: Optional[float] = None
    tracking_error_05s_m: Optional[float] = None
    tracking_error_1s_m: Optional[float] = None

    def record_quality(self, pose, states, ego, sim_interval, pdms, expert_pdms):
        """Measure absolute cross-track errors at the 0.5 s and 1.0 s plan knots."""
        frames = np.rint(np.array([0.5, 1.0]) / sim_interval).astype(int)
        transform = ego.rear_axle.as_matrix()
        rear_axle_world = states[frames, StateIndex.POINT]
        rear_axle_local = (rear_axle_world - transform[:2, 2]) @ transform[:2, :2]
        normals = np.column_stack((-np.sin(pose[:2, 2]), np.cos(pose[:2, 2])))
        errors = np.abs(np.sum((pose[:2, :2] - rear_axle_local) * normals, axis=1))
        self.tracking_error_05s_m, self.tracking_error_1s_m = map(float, errors)
        self.pdms, self.expert_pdms = float(pdms), float(expert_pdms)


def _independent_quality(scorer, reference_progress):
    # Same [native reference, individual candidate] EP denominator as FM1PDMReward.
    gates = scorer._multi_metrics.prod(axis=0)
    raw = scorer._progress_raw * gates
    denominator = np.maximum(reference_progress, raw)
    ep = (gates != 0).astype(np.float64)
    np.divide(raw, denominator, out=ep, where=denominator > scorer._config.progress_distance_threshold)
    metrics = scorer._weighted_metrics.copy()
    metrics[WeightedMetricIndex.PROGRESS] = ep
    weights = scorer._config.weighted_metrics_array
    return ep, gates * (weights @ metrics) / weights.sum()


def _smooth(u):
    u = np.clip(u, 0., 1.)
    return u**3 * (10. - 15. * u + 6. * u**2)


def _lateral_rise(times, first_event):
    """Ramp in the lateral offset over two seconds, starting no earlier than t=0."""
    duration = 2.0
    start = max(0.0, first_event - duration)
    return _smooth((times - start) / duration)


def _waypoint_chords(xy):
    xy = np.vstack((np.zeros(2), xy))
    return np.vstack((xy[2:] - xy[:-2], xy[-1] - xy[-2]))


def _road_variants(seed, first, last):
    """Enumerate only the road-slope family. Shift the XY and rotate the heading by the tangent change."""
    t = np.arange(1, 9) * .5
    b = min(4., last + .5)
    rise = _lateral_rise(t, first)
    blend = _smooth((t - first) / (b - first)) if b > first else np.zeros_like(t)
    # When first == last == 4, the sole terminal anchor is A. There is no A-to-B interval.
    u = np.clip((t - 2.) / 2., 0., 1.)
    end_speed = np.linalg.norm(seed[-1, :2] - seed[-2, :2]) / .5
    slope_shape = 2. * end_speed * u**3 * (-4. + 7. * u - 3. * u**2)
    normals = np.column_stack((-np.sin(seed[:, 2]), np.cos(seed[:, 2])))
    chords = _waypoint_chords(seed[:, :2])
    seen = set()
    for magnitude in (.10, .15, .20, .40, .50, .60, .80, 1., 1.20, 1.60):
        for a in (magnitude, -magnitude):
            for b_ratio in (0., .5, 1.):
                base = rise * a * (1. + (b_ratio - 1.) * blend)
                for angle in sorted(range(-8, 9, 2), key=abs):
                    offset = base + math.tan(math.radians(angle)) * slope_shape
                    size = float(np.abs(offset).max())
                    key = tuple(np.round(offset, 9))
                    if size <= 1e-8 or size > 1.60 + 1e-8 or key in seen:
                        continue
                    seen.add(key)
                    pose = seed.copy()
                    pose[:, :2] += offset[:, None] * normals
                    new_chords = _waypoint_chords(pose[:, :2])
                    moving = (np.linalg.norm(chords, axis=1) >= .1) & (np.linalg.norm(new_chords, axis=1) >= .1)
                    turn = np.arctan2(new_chords[:, 1], new_chords[:, 0]) - np.arctan2(chords[:, 1], chords[:, 0])
                    yaw = seed[:, 2] + np.where(moving, turn, 0.)
                    pose[:, 2] = np.arctan2(np.sin(yaw), np.cos(yaw))
                    yield pose, size, angle


def _margins(drivable, boundary, corners):
    footprints = sh.polygons(corners[..., :4, :])
    inside = sh.covers(drivable, footprints)
    return inside, np.where(inside, sh.distance(footprints, boundary), 0.)


def _center_metrics(route, states, endpoint, vehicle):
    """Track the same route branch backwards from the rear-axle lane; measure the actual body center.

    The center may already be on the next lane while the rear axle is still on its predecessor.
    Anchor the terminal center on this lane or its immediate route successor. Across the last
    second, allow only the same lane or a directed predecessor, including at intersections.
    """
    centers = geo.state_array_to_coords_array(states[None, -11:], vehicle)[
        0, :, BBCoordsIndex.CENTER
    ]
    points = sh.points(centers)
    frame_idx, lane_idx = route.tree.query(points, predicate="covered_by")
    covering = [set() for _ in centers]
    for frame, lane in zip(frame_idx, lane_idx):
        covering[frame].add(route.ids[lane])
    successors = geo._successors(route.api, route.layers[endpoint], endpoint)
    end_lanes = {endpoint} | (set(successors) & covering[-1])

    def baseline(lane):
        return geo._baseline(route.api, route.layers[lane], lane)

    # Dynamic programming on the directed route. Remaining with a lane across a polygon
    # seam is allowed; the true distance to its finite centerline is still charged.
    costs = {}
    for lane in end_lanes:
        line = baseline(lane)
        if line is not None and not line.is_empty:
            d = line.distance(points[-1])
            costs[lane] = (d, d, lane)
    for i in range(len(centers) - 2, -1, -1):
        prev = {}
        for lane in sorted(covering[i] | costs.keys()):
            line = baseline(lane)
            if line is None or line.is_empty:
                continue
            compatible = ({lane} | set(geo._successors(route.api, route.layers[lane], lane))) & costs.keys()
            if compatible:
                total, end_distance, end_lane = min(costs[k] for k in compatible)
                prev[lane] = (total + line.distance(points[i]), end_distance, end_lane)
        costs = prev
    if not costs:
        return None
    total_distance, end_distance, end_lane = min(costs.values())
    line = baseline(end_lane)
    station = line.project(points[-1])
    p = np.asarray(line.interpolate(max(0., station - .5)).coords[0])
    q = np.asarray(line.interpolate(min(line.length, station + .5)).coords[0])
    tangent = q - p
    length = np.linalg.norm(tangent)
    if length < 1e-6:
        return None
    tangent /= length
    normal = np.array([-tangent[1], tangent[0]])
    signed = (centers[-1] - np.asarray(line.interpolate(station).coords[0])) @ normal
    velocity = (centers[-1] - centers[-2]) / .1
    outward = max(0., np.sign(signed) * (velocity @ normal))
    drift = math.atan2(outward, max(1., velocity @ tangent))
    return total_distance / len(centers), end_distance, drift


def find_road_repair(cache, map_name, maps_root, poses, simulated, metrics, raw_progress, simulator,
                     scorer, pose_sampling, *, repair_all_scenes=False, fast_search=False, reference_progress=None):
    """Use the existing K+expert replay; the extra ref is present only in simulated/raw_progress."""
    nc, dac, ttc = np.asarray(metrics)[[1, 2, 4]]
    safe = (nc == 1) & (dac == 1) & (ttc == 1)
    seed_slots = np.flatnonzero((nc[:-1] == 1) & (dac[:-1] < 1) & (ttc[:-1] == 1))
    empty = [] if repair_all_scenes else RoadRepairResult()
    if not safe[-1] or not len(seed_slots) or not map_name:
        return empty
    if not repair_all_scenes and safe[:-1].any():
        return empty

    if reference_progress is None:
        reference_progress = float(raw_progress[0] * scorer._multi_metrics[:, 0].prod())
    area = cache.drivable_area_map
    surface = [area._geometries[i] for i in area.get_indices_of_map_type(geo._DRIVABLE_LAYERS)]
    drivable = sh.union_all([p if p.is_valid else sh.make_valid(p) for p in surface], grid_size=.001)
    boundary = drivable.boundary
    if drivable.is_empty or boundary is None or boundary.is_empty:
        return empty
    sh.prepare(drivable)
    vehicle = cache.ego_state.car_footprint.vehicle_parameters
    seed_coords = geo.state_array_to_coords_array(simulated[1 + seed_slots], vehicle)
    if not repair_all_scenes:
        depths = sh.distance(sh.points(seed_coords[:, :, :4, :]), drivable)
        outside_count = (depths > geo._CLEARANCE_EPS_M).sum(axis=(1, 2))
        pos = np.lexsort((seed_slots, outside_count, depths.max(axis=(1, 2))))[:1]
        seed_slots, seed_coords = seed_slots[pos], seed_coords[pos]

    expert = simulated[-1]
    gt_coords = geo.state_array_to_coords_array(expert[None], vehicle)[0]
    _, gt_margin = _margins(drivable, boundary, gt_coords)
    threshold = np.clip(gt_margin - .01, 0., .30)
    api = geo.get_maps_api(str(maps_root), os.getenv("NUPLAN_MAP_VERSION", "nuplan-maps-v1.0"), map_name)
    route = geo._SceneRoute(cache, api)
    gt_matches = route.matches(expert[-1], terminal=True)
    gt_lane = route.endpoint_lane(gt_matches)
    results = []
    for slot, coords in zip(seed_slots, seed_coords):
        result = RoadRepairResult(seed_index=int(slot))
        results.append(result)
        if gt_lane is None:
            continue
        inside, margin = _margins(drivable, boundary, coords)
        deficient = np.flatnonzero(~inside | (margin + geo._CLEARANCE_EPS_M < threshold))
        if len(deficient):
            _repair_seed(result, poses[slot], simulated[1 + slot], float(raw_progress[1 + slot]),
                         deficient, cache, drivable, boundary, vehicle, threshold, route,
                         gt_matches[gt_lane].angle, simulator, scorer, pose_sampling,
                         reference_progress=reference_progress, expert_pdms=metrics[0, -1],
                         continuation_expert=None if repair_all_scenes else expert,
                         fast_search=fast_search and repair_all_scenes)
    return results if repair_all_scenes else results[0]


def _batch_references(batch, ego, pose_sampling, sim_sampling):
    return batch_proposal_references([pose for pose, _, _ in batch], ego, pose_sampling, sim_sampling)


def batch_proposal_references(poses, ego, pose_sampling, sim_sampling):
    """Interpolate all local plans on one ego/time grid with the native PDM conventions."""
    relative = np.asarray(poses, dtype=np.float64)
    # Dynamics/steering depend only on the initial ego state; all future waypoints
    # carry the same zero dynamics in transform_trajectory. Keep the native template.
    template = transform_trajectory(Trajectory(relative[0], pose_sampling), ego)
    reference = get_trajectory_as_array(template, sim_sampling, ego.time_point)
    references = np.broadcast_to(reference, (len(relative), *reference.shape)).copy()

    knots = np.array([state.time_us for state in template.get_sampled_trajectory()])
    offsets = np.arange(0., sim_sampling.time_horizon + sim_sampling.interval_length,
                        sim_sampling.interval_length)
    times = ((offsets + ego.time_point.time_s) * 1e6).astype(np.int64).clip(knots[0], knots[-1])
    transform = ego.rear_axle.as_matrix()
    xy = np.empty((len(relative), len(knots), 2))
    xy[:, 0] = transform[:2, 2]
    xy[:, 1:] = relative[..., :2] @ transform[:2, :2].T + transform[:2, 2]
    directions = np.stack((np.cos(relative[..., 2]), np.sin(relative[..., 2])), axis=-1)
    directions = directions @ transform[:2, :2].T
    yaw = np.empty(xy.shape[:2])
    yaw[:, 0] = ego.rear_axle.heading
    yaw[:, 1:] = np.arctan2(directions[..., 1], directions[..., 0])
    references[..., :2] = interp1d(knots, xy, axis=1)(times)
    references[..., 2] = AngularInterpolator(knots, yaw.T).interpolate(times).T
    return references


def _staged_search(variants, front_length, evaluate):
    """Test a shape-diverse batch, then refine the winner or exhaust the remaining grid."""
    indices = np.arange(len(variants))
    batch_size = 64
    if len(indices) <= 2 * batch_size:
        evaluate(indices)
        return False

    # Compare both the rear axle and the front bumper across all eight poses.
    # Including the bumper distinguishes changes of heading even at low speed.
    poses = np.stack([pose for pose, _, _ in variants]).astype(np.float64)
    xy = poses[..., :2]
    heading = poses[..., 2]
    front = xy + front_length * np.stack((np.cos(heading), np.sin(heading)), axis=-1)
    points = np.concatenate((xy, front), axis=-1).reshape(len(poses), -1)

    def distances(index):
        delta = points - points[index]
        return np.einsum("ij,ij->i", delta, delta)

    coarse = np.empty(batch_size, dtype=int)
    available = np.ones(len(indices), dtype=bool)
    nearest = np.full(len(indices), np.inf)
    pick = 0
    for i in range(batch_size):
        coarse[i] = pick
        available[pick] = False
        np.minimum(nearest, distances(pick), out=nearest)
        nearest[pick] = -np.inf
        pick = int(nearest.argmax())

    best = evaluate(np.sort(coarse))
    remaining = indices[available]
    if best is not None:
        order = np.argsort(distances(best)[remaining], kind="stable")
        remaining = np.sort(remaining[order[:batch_size]])
    evaluate(remaining)
    return best is None


def _repair_seed(result, seed_pose, seed_states, seed_progress, deficient, cache, drivable, boundary,
                 vehicle, threshold, route, expert_angle, simulator, scorer, pose_sampling,
                 continuation_expert, reference_progress, expert_pdms, fast_search=False):
    seed_lane = route.endpoint_lane(route.matches(seed_states[-1], terminal=True))
    if seed_lane is not None:
        center = _center_metrics(route, seed_states, seed_lane, vehicle)
        if center is not None:
            result.seed_mean_center_distance, result.seed_endpoint_center_distance = center[:2]

    variants = list(_road_variants(seed_pose, deficient[0] * .1, deficient[-1] * .1))
    result.grid_size = len(variants)
    valid = []
    ego = cache.ego_state

    def evaluate(indices_to_test):
        result.tried += len(indices_to_test)
        # Bound both the simulator batch and the scorer's temporary proposal-by-object arrays.
        for start in range(0, len(indices_to_test), 64):
            batch_ids = indices_to_test[start:start + 64]
            batch = [variants[idx] for idx in batch_ids]
            if fast_search:
                references = _batch_references(batch, ego, pose_sampling, simulator.proposal_sampling)
            else:
                references = []
                for pose, _, _ in batch:
                    trajectory = transform_trajectory(Trajectory(pose, pose_sampling), ego)
                    references.append(get_trajectory_as_array(trajectory, simulator.proposal_sampling, ego.time_point))
                references = np.stack(references)
            states = simulator.simulate_proposals(references, ego)
            coords = geo.state_array_to_coords_array(states, vehicle)
            inside, margins = _margins(drivable, boundary, coords)
            indices = np.flatnonzero(np.all(inside & (margins + geo._CLEARANCE_EPS_M >= threshold), axis=1))
            if not len(indices):
                continue
            scorer.score_proposals(states[indices], cache.observation, cache.centerline,
                                   cache.route_lane_ids, cache.drivable_area_map)
            gates = ((scorer._multi_metrics[MultiMetricIndex.NO_COLLISION] == 1)
                     & (scorer._multi_metrics[MultiMetricIndex.DRIVABLE_AREA] == 1)
                     & (scorer._weighted_metrics[WeightedMetricIndex.TTC] == 1)
                     & (scorer._progress_raw >= seed_progress - .20 - 1e-8))
            _, pdms = _independent_quality(scorer, reference_progress)
            for j in np.flatnonzero(gates):
                i = indices[j]
                st = states[i]
                if not route.heading_passes(st, expert_angle):
                    continue
                matches = route.matches(st[-1], terminal=True)
                lane = route.endpoint_lane(matches)
                center = _center_metrics(route, st, lane, vehicle)
                if center is None:
                    continue
                mean_dist, end_dist, drift = center
                # Express terminal angle/drift in meters at the same 10 m look-ahead used for route eligibility.
                cost = .5 * (mean_dist + end_dist) + 10. * (math.radians(matches[lane].angle) + drift)
                pose, size, angle = batch[i]
                progress = float(scorer._progress_raw[j])
                key = (cost, size, abs(angle), -progress, int(batch_ids[i]))
                valid.append((key, pose, st.copy(), mean_dist, end_dist, progress, pdms[j]))
        return min(valid, key=lambda item: item[0])[0][-1] if valid else None

    if fast_search:
        result.full_fallback = _staged_search(variants, vehicle.front_length, evaluate)
    else:
        evaluate(range(len(variants)))
    result.passed_four = len(valid)
    if not valid:
        return
    validator = None
    if continuation_expert is not None:
        validator = RoadContinuation.create(cache, route, drivable, continuation_expert)
        if validator is None:
            return
    ranked = sorted(valid, key=lambda item: item[0]) if validator is not None else [min(valid, key=lambda item: item[0])]
    for _, pose, states, mean_dist, end_dist, progress, pdms in ranked:
        if validator is None or validator.passes(states):
            result.poses = pose
            result.record_quality(pose, states, ego, simulator.proposal_sampling.interval_length, pdms, expert_pdms)
            result.mean_center_distance = mean_dist
            result.endpoint_center_distance = end_dist
            result.raw_progress_delta = progress - seed_progress
            return
