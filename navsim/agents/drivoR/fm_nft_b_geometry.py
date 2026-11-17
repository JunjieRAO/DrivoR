"""Map and vehicle-footprint tests for FM1's safety/progress NFT positives."""

import math
import os
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import SemanticMapLayer as Layer
from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
from shapely import STRtree, covers, distance, make_valid, polygons, prepare, union_all
from shapely.geometry import Point

from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import state_array_to_coords_array


# These are the layers used by native NAVSIM-v1 drivable-area compliance.
_DRIVABLE_LAYERS = [Layer.ROADBLOCK, Layer.INTERSECTION, Layer.DRIVABLE_AREA, Layer.CARPARK_AREA]
_CLEARANCE_EPS_M = 1e-6


def _clearance_passes(drivable_map, states):
    """states[0] is the scored expert. Check candidate containment independently of distances."""
    indices = drivable_map.get_indices_of_map_type(_DRIVABLE_LAYERS)
    surfaces = [drivable_map._geometries[i] for i in indices]
    drivable = union_all([poly if poly.is_valid else make_valid(poly) for poly in surfaces], grid_size=0.001)
    boundary = drivable.boundary
    if drivable.is_empty or boundary is None or boundary.is_empty:
        return np.zeros(len(states) - 1, dtype=bool)
    prepare(drivable)

    corners = state_array_to_coords_array(states, get_pacifica_parameters())
    footprints = polygons(corners[:, :, :4, :])
    inside = covers(drivable, footprints)
    margins = distance(footprints, boundary)
    # Both expert-dependent thresholds clip negative expert clearances at zero or above.
    expert = np.where(inside[0], margins[0], 0.0)
    thresholds = np.minimum(0.30, expert)
    thresholds[-1] = max(0.30, expert[-1] - 0.10)
    return np.all(inside[1:] & (margins[1:] + _CLEARANCE_EPS_M >= thresholds), axis=1)


@lru_cache(maxsize=2048)
def _lane(api, layer, lane_id):
    return api.get_map_object(lane_id, layer)


@lru_cache(maxsize=2048)
def _baseline(api, layer, lane_id):
    lane = _lane(api, layer, lane_id)
    return lane.baseline_path.linestring if lane is not None else None


@lru_cache(maxsize=2048)
def _successors(api, layer, lane_id):
    lane = _lane(api, layer, lane_id)
    return tuple(str(next_lane.id) for next_lane in lane.outgoing_edges) if lane is not None else ()


class _Match(NamedTuple):
    angle: float
    offset: float


class _SceneRoute:
    def __init__(self, cache, api):
        self.api = api
        self.route_ids = set(map(str, cache.route_lane_ids))
        drivable = cache.drivable_area_map
        edges = {
            str(key): (layer, polygon)
            for key, layer, polygon in zip(drivable.tokens, drivable.map_types, drivable._geometries)
            if layer in (Layer.LANE, Layer.LANE_CONNECTOR) and str(key) in self.route_ids
        }
        self.ids = list(edges)
        self.layers = {key: item[0] for key, item in edges.items()}
        self.tree = STRtree([item[1] for item in edges.values()])

    def _can_continue(self, lane_id, layer, available, needed, visited):
        if available >= needed:
            return True
        next_layer = Layer.LANE_CONNECTOR if layer == Layer.LANE else Layer.LANE
        for next_id in _successors(self.api, layer, lane_id):
            if next_id not in self.route_ids or next_id in visited:
                continue
            line = _baseline(self.api, next_layer, next_id)
            if line is not None and self._can_continue(
                next_id, next_layer, line.length, needed - available, visited | {next_id}
            ):
                return True
        return False

    def matches(self, state, *, terminal=False):
        x, y, yaw = state[:3]
        point = Point(x, y)
        matches = {}
        for index in self.tree.query(point, predicate="covered_by"):
            lane_id = self.ids[index]
            layer = self.layers[lane_id]
            line = _baseline(self.api, layer, lane_id)
            if line is None or line.is_empty:
                continue
            station = line.project(point)
            p = line.interpolate(max(0.0, station - 0.5))
            q = line.interpolate(min(line.length, station + 0.5))
            if p.distance(q) < 1e-6:
                continue
            if terminal and not self._can_continue(lane_id, layer, line.length - station, 10.0, {lane_id}):
                continue
            angle = yaw - math.atan2(q.y - p.y, q.x - p.x)
            matches[lane_id] = _Match(abs(math.degrees(math.atan2(math.sin(angle), math.cos(angle)))), line.distance(point))
        return matches

    @staticmethod
    def endpoint_lane(matches):
        return min(matches, key=lambda key: (matches[key].angle, matches[key].offset, key), default=None)

    def increase(self, states, endpoint, end_match):
        """Angle at 4.0 s minus angle at 3.5 s, along the best connected route through all six samples."""
        frames = [self.matches(state) for state in states[-6:-1]] + [{endpoint: end_match}]
        # Path cost: summed distance to the directed centerlines, then fewer transitions, then IDs.
        paths = {key: (match.offset, 0, (key,)) for key, match in frames[0].items()}
        for frame in frames[1:]:
            next_paths = {}
            for key, match in frame.items():
                choices = [
                    (cost + match.offset, changes + (prev != key), ids + (key,))
                    for prev, (cost, changes, ids) in paths.items()
                    if prev == key or key in _successors(self.api, self.layers[prev], prev)
                ]
                if choices:
                    next_paths[key] = min(choices)
            if not next_paths:
                return None
            paths = next_paths
        first = paths[endpoint][2][0]
        return end_match.angle - frames[0][first].angle

    def heading_passes(self, states, expert_angle):
        matches = self.matches(states[-1], terminal=True)
        endpoint = self.endpoint_lane(matches)
        if endpoint is None:
            return False
        match = matches[endpoint]
        if match.angle >= min(15.0, expert_angle + 8.0):
            return False
        strict = match.angle < min(15.0, expert_angle + 5.0)
        if strict and match.angle <= 5.0:
            return True
        increase = self.increase(states, endpoint, match)
        if strict:
            # An incomplete tail cannot establish the additional divergence veto.
            return increase is None or increase < 2.0
        return increase is not None and increase <= -2.0


def select_scheme_b_geometry(cache, map_name, maps_root, candidate_states, expert_states, eligible):
    """Filter scored candidates using native world-frame 41-state rollouts, with the expert scored as a proposal.

    eligible is the safety/PDMS/EP preselection. Returned booleans are indexed by the original candidate slot.
    A geometric rejection only affects eligibility for the old-positive term.
    """
    states = np.asarray(candidate_states)
    expert = np.asarray(expert_states)
    eligible = np.asarray(eligible, dtype=bool)
    if states.ndim != 3 or states.shape[1] != 41 or expert.shape != states.shape[1:] or eligible.shape != (len(states),):
        raise ValueError("Expected K native 41-state candidates, one matching expert and K eligibility flags")
    passed = np.zeros(len(states), dtype=bool)
    if not eligible.any() or not map_name or not np.isfinite(expert[:, :3]).all():
        return passed
    indices = np.flatnonzero(eligible & np.isfinite(states[:, :, :3]).all(axis=(1, 2)))
    if not len(indices):
        return passed
    geometry_states = np.concatenate((expert[None], states[indices]))
    indices = indices[_clearance_passes(cache.drivable_area_map, geometry_states)]
    if not len(indices):
        return passed

    api = get_maps_api(str(maps_root), os.getenv("NUPLAN_MAP_VERSION", "nuplan-maps-v1.0"), map_name)
    route = _SceneRoute(cache, api)
    expert_matches = route.matches(expert[-1], terminal=True)
    expert_lane = route.endpoint_lane(expert_matches)
    if expert_lane is not None:
        for index in indices:
            passed[index] = route.heading_passes(states[index], expert_matches[expert_lane].angle)
    return passed

