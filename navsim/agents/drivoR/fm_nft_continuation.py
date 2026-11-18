"""Validate a four-second repair by tracking the navigation route for another second."""

import math

import numpy as np
import shapely
from nuplan.common.actor_state.state_representation import TimeDuration
from nuplan.common.maps.maps_datatypes import SemanticMapLayer as Layer
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from shapely.geometry import Point

from navsim.agents.drivoR import fm_nft_b_geometry as geo
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex


_STEPS = 10
_DT = 0.1


def _branch_cost(route_line, line, successor):
    """Prefer forward successors that follow the ordered navigation reference at a fork."""
    end = line.interpolate(line.length)
    station = route_line.project(end)
    offsets = np.linspace(0, min(20.0, successor.length), 7)[1:]
    distances = [
        successor.interpolate(ds).distance(route_line.interpolate(min(station + ds, route_line.length)))
        for ds in offsets
    ]
    return np.mean(distances), end.distance(successor.interpolate(0))


def _preview_segments(route, route_line, lane_id, layer, start, needed, visited):
    line = geo._baseline(route.api, layer, lane_id)
    available = line.length - start
    if available + 1e-8 >= needed:
        return [(line, start)]
    next_layer = Layer.LANE_CONNECTOR if layer == Layer.LANE else Layer.LANE
    choices = []
    for next_id in geo._successors(route.api, layer, lane_id):
        if next_id in visited or next_id not in route.route_ids:
            continue
        successor = geo._baseline(route.api, next_layer, next_id)
        if successor is not None and successor.length > 1e-6:
            choices.append((*_branch_cost(route_line, line, successor), next_id))
    for _, _, next_id in sorted(choices):
        rest = _preview_segments(route, route_line, next_id, next_layer, 0, needed - available, visited | {next_id})
        if rest is not None:
            return [(line, start), *rest]
    return None


def _route_pose(segments, along):
    for line, start in segments:
        available = line.length - start
        if along <= available + 1e-8:
            station = min(line.length, start + along)
            point = line.interpolate(station)
            before = line.interpolate(max(0.0, station - 0.5))
            after = line.interpolate(min(line.length, station + 0.5))
            return point.x, point.y, math.atan2(after.y - before.y, after.x - before.x)
        along -= available
    raise ValueError("Route preview does not cover the requested station")


class RoadContinuation:
    """One scene's expert-relative clearance, navigation and replay-obstacle test for 4.1–5.0 s."""

    def __init__(self, cache, route, drivable_union):
        self.cache = cache
        self.route = route
        self.drivable = drivable_union
        self.boundary = drivable_union.boundary
        self.vehicle = cache.ego_state.car_footprint.vehicle_parameters
        self.simulator = PDMSimulator(TrajectorySampling(num_poses=_STEPS, interval_length=_DT))
        self.simulator._motion_model._vehicle = self.vehicle
        self.simulator._tracker._discretization_time = _DT
        self.margin_required = None
        self.expert_heading_error = None
        self.occupancy = None

    @classmethod
    def create(cls, cache, route, drivable_union, expert_states):
        validator = cls(cache, route, drivable_union)
        expert = validator._extend(expert_states[-1])
        if expert is None:
            return None
        matches = route.matches(expert[-1], terminal=True)
        lane = route.endpoint_lane(matches)
        if lane is None:
            return None
        validator.expert_heading_error = matches[lane].angle
        _, _, clearance = validator._footprints(expert[1:])
        validator.margin_required = np.clip(clearance - 0.01, 0, 0.30)
        try:
            validator.occupancy = tuple(cache.observation[t] for t in range(41, 51))
        except (IndexError, AssertionError):
            # A truncated observation cache cannot certify the extra second.
            return None
        return validator

    def _extend(self, state):
        """Preserve the entire simulated 4-s state. Only the LQR reference starts on the centerline."""
        state = np.asarray(state, dtype=np.float64)
        if state.shape != (StateIndex.size(),):
            raise ValueError("Expected a full native PDM vehicle state")
        if not np.isfinite(state).all() or state[StateIndex.VELOCITY_X] < -1e-4:
            return None
        route = self.route
        matches = route.matches(state, terminal=True)
        lane = route.endpoint_lane(matches)
        if lane is None:
            return None
        layer = route.layers[lane]
        line = geo._baseline(route.api, layer, lane)
        station = line.project(Point(*state[:2]))
        tracker = self.simulator._tracker
        reference_steps = _STEPS + tracker._tracking_horizon
        speed = max(0.0, state[StateIndex.VELOCITY_X])
        distances = np.arange(reference_steps + 1) * _DT * speed
        segments = _preview_segments(route, self.cache.centerline.linestring, lane, layer, station, distances[-1], {lane})
        if segments is None:
            return None
        reference = np.zeros((1, len(distances), state.size), dtype=np.float64)
        reference[0, :, :3] = [_route_pose(segments, ds) for ds in distances]
        tracker.update(reference)
        states = np.empty((_STEPS + 1, state.size), dtype=np.float64)
        states[0] = state
        delta = TimeDuration.from_s(_DT)
        start_time = self.cache.ego_state.time_point + TimeDuration.from_s(4.0)
        current = SimulationIteration(start_time, 0)
        for i in range(_STEPS):
            following = SimulationIteration(current.time_point + delta, i + 1)
            commands = tracker.track_trajectory(current, following, states[None, i])
            states[i + 1] = self.simulator._motion_model.propagate_state(states[None, i], commands, delta)[0]
            current = following
        return states if np.isfinite(states).all() else None

    def _footprints(self, states):
        corners = geo.state_array_to_coords_array(states[None], self.vehicle)[0, :, :4]
        footprints = shapely.polygons(corners)
        inside = shapely.covers(self.drivable, footprints)
        clearance = np.where(inside, shapely.distance(footprints, self.boundary), 0)
        return footprints, inside, clearance

    def passes(self, candidate_states):
        extended = self._extend(candidate_states[-1])
        if extended is None:
            return False
        footprints, inside, clearance = self._footprints(extended[1:])
        if not (inside & (clearance + geo._CLEARANCE_EPS_M >= self.margin_required)).all():
            return False
        if not self.route.heading_passes(extended, self.expert_heading_error):
            return False
        objects = self.cache.observation.unique_objects
        return all(
            not any(token in objects for token in frame.intersects(polygon))
            for frame, polygon in zip(self.occupancy, footprints)
        )
