"""Search native 4 s FM1 repairs using time-local lateral and longitudinal proposals."""

from dataclasses import dataclass, field
import math
import os
from typing import Optional

import numpy as np
import shapely as sh

from navsim.agents.drivoR import fm_nft_b_geometry as geo
from navsim.agents.drivoR import fm_nft_repair as road
from navsim.agents.drivoR.fm_nft_event_proposals import propose
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
    BBCoordsIndex, EgoAreaIndex, MultiMetricIndex, WeightedMetricIndex,
)


_EPS = 1e-8
_BATCH_SIZE = 64
_TAIL_METERS = .5


@dataclass
class EventRepairResult(road.RoadRepairResult):
    fail_mask: int = 0  # at-fault collision=1, offroad=2, TTC=4
    family: Optional[str] = None
    raw_progress_m: Optional[float] = None
    last_second_m: Optional[float] = None
    ep: Optional[float] = None
    comfort: Optional[float] = None
    has_expert_tail_rule: bool = False
    unconditional_tail_any: bool = False


def expert_tail_required(expert_tail_m):
    return expert_tail_m + _EPS >= _TAIL_METERS


def dynamic_progress_passes(raw, last_second, expert_raw, require_tail):
    enough_progress = np.asarray(raw) + _EPS >= max(1., .8 * expert_raw)
    if require_tail:
        enough_progress &= np.asarray(last_second) + _EPS >= _TAIL_METERS
    return enough_progress


def _tail_progress(centerline, coords):
    """Route-center progress of the simulated body center, from 3.0 to 4.0 s."""
    points = sh.points(coords[:, [-11, -1], BBCoordsIndex.CENTER])
    projected = centerline.project(points.reshape(-1)).reshape(-1, 2)
    return projected[:, 1] - projected[:, 0]


@dataclass
class _Seed:
    pose: np.ndarray
    result: EventRepairResult
    first: float
    last: float
    progress: float
    bank: list = field(default_factory=list)
    seen: set = field(default_factory=set)
    rank: Optional[tuple] = None
    early_success: bool = False


def _event_bounds(failure, collision_frame, ttc_frame, offroad_frames, deficient, dt):
    """Earliest first-event and latest available event/clearance deficit on the PDM grid."""
    frames = np.flatnonzero(deficient).tolist()
    if failure & 2 and not frames:
        frames.extend(np.flatnonzero(offroad_frames).tolist())
    for mask, index in ((1, collision_frame), (4, ttc_frame)):
        if failure & mask:
            if not np.isfinite(index):
                raise ValueError("A failed native NC/TTC metric has no event frame")
            frames.append(int(index))
    if not frames or min(frames) < 0 or max(frames) >= len(deficient):
        raise ValueError(f"Invalid repair event frames for failure {failure}: {frames}")
    return min(frames) * dt, max(frames) * dt


class _EventSearch:
    def __init__(self, cache, simulator, scorer, pose_sampling, route, expert_angle,
                 drivable, margin_threshold, expert_raw, expert_pdms, reference_progress, tail_required):
        self.cache = cache
        self.simulator = simulator
        self.scorer = scorer
        self.pose_sampling = pose_sampling
        self.route = route
        self.expert_angle = expert_angle
        self.drivable = drivable
        self.boundary = drivable.boundary
        self.threshold = margin_threshold
        self.expert_raw = expert_raw
        self.expert_pdms = expert_pdms
        self.reference_progress = reference_progress
        self.tail_required = tail_required

    def evaluate(self, batch):
        cache = self.cache
        refs = road._batch_references([(pose, 0., 0.) for _, pose, _ in batch],
                                      cache.ego_state, self.pose_sampling, self.simulator.proposal_sampling)
        states = self.simulator.simulate_proposals(refs, cache.ego_state)
        scorer = self.scorer
        scorer.score_proposals(states, cache.observation, cache.centerline, cache.route_lane_ids,
                               cache.drivable_area_map)
        safe = ((scorer._multi_metrics[MultiMetricIndex.NO_COLLISION] == 1)
                & (scorer._multi_metrics[MultiMetricIndex.DRIVABLE_AREA] == 1)
                & (scorer._weighted_metrics[WeightedMetricIndex.TTC] == 1))
        for seed, _, _ in batch:
            seed.result.tried += 1
        ids = np.flatnonzero(safe & (scorer._progress_raw + _EPS >= max(1., .8 * self.expert_raw)))
        if not len(ids):
            return
        tails = _tail_progress(cache.centerline, scorer._ego_coords[ids])
        valid = dynamic_progress_passes(scorer._progress_raw[ids], tails, self.expert_raw, self.tail_required)
        ids, tails = ids[valid], tails[valid]
        if not len(ids):
            return
        inside, margins = road._margins(self.drivable, self.boundary, scorer._ego_coords[ids])
        cleared = np.all(inside & (margins + geo._CLEARANCE_EPS_M >= self.threshold), axis=1)
        ep, pdms = road._independent_quality(scorer, self.reference_progress)
        for i, tail in zip(ids[cleared], tails[cleared]):
            st = states[i]
            if not self.route.heading_passes(st, self.expert_angle):
                continue
            end = self.route.endpoint_lane(self.route.matches(st[-1], terminal=True))
            center = road._center_metrics(self.route, st, end, cache.ego_state.car_footprint.vehicle_parameters)
            if center is None:
                continue
            seed, pose, params = batch[i]
            result = seed.result
            result.passed_four += 1
            result.unconditional_tail_any |= bool(tail + _EPS >= _TAIL_METERS)
            mean_distance, end_distance, drift = center
            match = self.route.matches(st[-1], terminal=True)[end]
            cost = .5 * (mean_distance + end_distance) + 10. * (math.radians(match.angle) + drift)
            comfortable = scorer._weighted_metrics[WeightedMetricIndex.COMFORTABLE, i]
            preferred = bool(comfortable == 1 and pdms[i] + _EPS >= self.expert_pdms - .02)
            seed.early_success |= preferred
            raw = float(scorer._progress_raw[i])
            # Select among actually tested repairs by quality tier then original road-centering cost.
            rank = (not preferred, float(cost), -float(pdms[i]), -raw, params)
            if seed.rank is not None and rank >= seed.rank:
                continue
            seed.rank = rank
            brake, lateral, _, angle, _ = params
            result.family = "road" if brake == 0 else ("brake" if lateral == angle == 0 else "joint")
            result.poses = pose
            result.raw_progress_m = raw
            result.raw_progress_delta = raw - seed.progress
            result.mean_center_distance = float(mean_distance)
            result.endpoint_center_distance = float(end_distance)
            result.last_second_m = float(tail)
            result.ep, result.comfort = float(ep[i]), float(comfortable)
            result.record_quality(pose, st, cache.ego_state, self.simulator.proposal_sampling.interval_length,
                                  pdms[i], self.expert_pdms)

    def run(self, seeds, exhaustive):
        for stage in (0, 1):
            active = [seed for seed in seeds if exhaustive or not seed.early_success]
            for seed in active:
                seed.bank = list(propose(seed.pose, seed.first, seed.last, seed.result.fail_mask,
                                         stage=stage, seen=seed.seen))
                seed.result.grid_size += len(seed.bank)
                seed.result.full_fallback |= bool(stage and seed.bank)
            # Pack proposals from many slots into each simulator call. Do not recompute
            # earlier candidates when escalation leaves only one or two hard seeds.
            start = 0
            for end in ((8, 24, None) if not exhaustive else (None,)):
                batch = []
                for seed in active:
                    if not exhaustive and seed.early_success:
                        continue
                    for pose, params in seed.bank[start:end]:
                        batch.append((seed, pose, params))
                        if len(batch) == _BATCH_SIZE:
                            self.evaluate(batch)
                            batch.clear()
                if batch:
                    self.evaluate(batch)
                start = end


def find_event_repairs(cache, map_name, maps_root, poses, simulated, metrics, raw_progress,
                       simulator, scorer, pose_sampling, *, exhaustive=False):
    """Search all unsafe seeds with a safe logged expert; input ordering matches find_road_repair.

    simulated and scorer buffers start with the native reference and end with the expert.
    poses and metrics exclude the reference. Input event times are consumed before rescoring.
    """
    fail = (metrics[[1, 2, 4]].T != 1) @ np.array([1, 2, 4])
    if fail[-1] or not map_name or not fail[:-1].any():
        return []
    reference_progress = float(raw_progress[0] * scorer._multi_metrics[:, 0].prod())
    raw_progress = np.array(raw_progress, copy=True)
    dynamic_slots = np.flatnonzero(fail[:-1] & 5)
    results = []
    tail_required = False
    if len(dynamic_slots):
        area = cache.drivable_area_map
        surfaces = [area._geometries[i] for i in area.get_indices_of_map_type(geo._DRIVABLE_LAYERS)]
        drivable = sh.union_all([poly if poly.is_valid else sh.make_valid(poly) for poly in surfaces], grid_size=.001)
        if not drivable.is_empty and drivable.boundary is not None and not drivable.boundary.is_empty:
            sh.prepare(drivable)
            api = geo.get_maps_api(str(maps_root), os.getenv("NUPLAN_MAP_VERSION", "nuplan-maps-v1.0"), map_name)
            route = geo._SceneRoute(cache, api)
            expert_matches = route.matches(simulated[-1, -1], terminal=True)
            expert_lane = route.endpoint_lane(expert_matches)
            expert_coords = scorer._ego_coords[-1:]
            tail_required = bool(expert_tail_required(_tail_progress(cache.centerline, expert_coords)[0]))
            _, gt_margin = road._margins(drivable, drivable.boundary, expert_coords[0])
            threshold = np.clip(gt_margin - .01, 0., .30)
            seed_coords = scorer._ego_coords[1 + dynamic_slots]
            inside, margin = road._margins(drivable, drivable.boundary, seed_coords)
            deficient = ~inside | (margin + geo._CLEARANCE_EPS_M < threshold)
            seeds = []
            for j, slot in enumerate(dynamic_slots):
                flag = int(fail[slot])
                result = EventRepairResult(seed_index=int(slot), fail_mask=flag, has_expert_tail_rule=tail_required)
                results.append(result)
                if expert_lane is None:
                    continue
                row = 1 + slot
                first, last = _event_bounds(flag, scorer._collision_time_idcs[row], scorer._ttc_time_idcs[row],
                                            scorer._ego_areas[row, :, EgoAreaIndex.NON_DRIVABLE_AREA],
                                            deficient[j], simulator.proposal_sampling.interval_length)
                seed_lane = route.endpoint_lane(route.matches(simulated[row, -1], terminal=True))
                if seed_lane is not None:
                    center = road._center_metrics(route, simulated[row], seed_lane,
                                                  cache.ego_state.car_footprint.vehicle_parameters)
                    if center is not None:
                        result.seed_mean_center_distance, result.seed_endpoint_center_distance = center[:2]
                seeds.append(_Seed(poses[slot], result, first, last, raw_progress[row]))
            if seeds:
                search = _EventSearch(cache, simulator, scorer, pose_sampling, route, expert_matches[expert_lane].angle,
                                      drivable, threshold, raw_progress[-1], metrics[0, -1],
                                      reference_progress, tail_required)
                search.run(seeds, exhaustive)
    if np.any(fail[:-1] == 2):
        # Preserve the deployed lateral-only search and progress gate for pure DAC failures.
        dac = road.find_road_repair(cache, map_name, maps_root, poses, simulated, metrics, raw_progress,
                                    simulator, scorer, pose_sampling, repair_all_scenes=True,
                                    fast_search=not exhaustive, reference_progress=reference_progress)
        for item in dac:
            result = EventRepairResult(**vars(item), fail_mask=2, family="road" if item.poses is not None else None)
            results.append(result)
    return sorted(results, key=lambda result: result.seed_index)

