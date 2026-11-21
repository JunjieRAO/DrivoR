"""Bounded FM1 repair proposals in the starting ego frame, at 0.5 s intervals."""
from functools import lru_cache

import numpy as np

from navsim.agents.drivoR.fm_nft_repair import _lateral_rise, _smooth


_TIMES = np.arange(1, 9, dtype=np.float64) * 0.5
_KNOTS = np.r_[0., _TIMES]
_FINE_TIMES = np.linspace(0., 4., 81)
# Five parameters: peak fractional slowdown; peak lateral offset (m);
# final-to-peak lateral ratio; terminal slope (degrees); retained slowdown.
# Failure bits follow the native metric order NC=1, DAC=2, TTC=4.


def _coarse(mask):
    if mask & 5:
        for brake in (0.15, 0.3, 0.5, 0.7, 0.9):
            for hold in (0., 0.65):
                yield (brake, 0., 1., 0., hold)
        for brake in (0.08, 0.45):
            yield (brake, 0., 1., 0., 0.25)

    for offset in (-0.4, 0.4, -0.8, 0.8, -1.2, 1.2, -1.6, 1.6):
        for ratio in (0.5, 1.):
            yield (0., offset, ratio, 0., 0.)
        if abs(offset) in (0.8, 1.2):
            for angle in (-4., 4.):
                yield (0., offset, 0.5, angle, 0.)

    if mask & 5:
        for offset in (-0.6, 0.6, -1.2, 1.2):
            for brake in (0.35, 0.65, 0.85):
                yield (brake, offset, 1., 0., 0.5)
            yield (0.15, offset, 0.5, 0., 0.)
            for angle in (-4., 4.):
                yield (0.5, offset, 0.5, angle, 0.4)


@lru_cache(maxsize=7)
def _ordered_coarse(mask):
    """Cover directions and repair families early without pruning the coarse bank."""
    mild = (0.15, 0., 1., 0., 0.)
    moderate = (0.3, 0., 1., 0., 0.65)
    strong = (0.7, 0., 1., 0., 0.65)
    shift = [(0., x, 1., 0., 0.) for x in (-0.8, 0.8)]
    joint = [(0.35, x, 1., 0., 0.5) for x in (-0.6, 0.6)]
    wide_joint = [(0.65, x, 1., 0., 0.5) for x in (-1.2, 1.2)]
    if not mask & 5:
        first = shift
    elif mask & 2:  # Road boundary and moving conflict.
        first = [*joint, *wide_joint, *shift, moderate, strong, mild]
    elif mask & 1:  # A collision has already occurred in the original rollout.
        first = [moderate, *joint, *shift, strong, *wide_joint, mild]
    else:  # TTC warning before actual collision.
        first = [mild, moderate, *joint, *shift, strong, *wide_joint]
    return tuple(dict.fromkeys([*first, *_coarse(mask)]))


def _additional(mask):
    for offset in (-0.2, 0.2, -0.6, 0.6, -1., 1., -1.4, 1.4):
        yield (0., offset, 0., 0., 0.)
        for angle in (-8., 8.):
            yield (0., offset, 1., angle, 0.)
    if mask & 5:
        for brake in (0.22, 0.4, 0.6, 0.8, 0.95):
            for hold in (1., 0.25):
                yield (brake, 0., 1., 0., hold)
        for offset in (-1.6, -0.9, -0.3, 0.3, 0.9, 1.6):
            for brake, hold in ((0.25, 0.), (0.55, 0.65), (0.8, 1.)):
                yield (brake, offset, 0.5, 0., hold)
            yield (0.42, offset, 1., 0., 0.)


def _near(params, mask):
    brake, offset, ratio, angle, hold = params
    for dx in (-0.3, -0.15, 0., 0.15, 0.3):
        for db in ((-0.15, 0., 0.15) if mask & 5 else (0.,)):
            if dx or db:
                yield (np.clip(brake + db, 0., 0.95), np.clip(offset + dx, -1.6, 1.6), ratio, angle, hold)
    for end_ratio in (0., 0.5, 1.):
        for da in (-4., -2., 0., 2., 4.):
            yield (brake, offset, end_ratio, np.clip(angle + da, -8., 8.), hold)
    if mask & 5:
        for retained in (0., 0.5, 1.):
            yield (brake, offset, ratio, angle, retained)


def _chords(paths):
    """Centered waypoint tangents, with a one-sided tangent at the endpoint."""
    with_origin = np.concatenate((np.zeros((len(paths), 1, 2)), paths), axis=1)
    return np.concatenate((with_origin[:, 2:] - with_origin[:, :-2],
                           with_origin[:, -1:] - with_origin[:, -2:-1]), axis=1)


def _retime(seed, brakes, holds, first, last):
    # Smoothly integrate speed loss. Once the slowdown ends the accumulated
    # time lag remains, so recovery cannot require faster-than-seed motion.
    start, end = max(0., first - 2.), min(4., last + 0.5)
    rise = _smooth((_FINE_TIMES - start) / max(0.5, first - start))
    blend = _smooth((_FINE_TIMES - first) / (end - first)) if end > first else np.zeros_like(rise)
    envelope = rise * (1. - (1. - holds[:, None]) * blend)
    lags = np.cumsum((envelope[:, :-1] + envelope[:, 1:]) * 0.025, axis=1)[:, 9::10]
    query = _TIMES - brakes[:, None] * lags
    path = np.vstack((np.zeros(3), seed))
    path[:, 2] = np.unwrap(path[:, 2])
    return np.stack([np.interp(query, _KNOTS, component) for component in path.T], axis=-1)


def _pose_key(pose):
    rounded = np.round(pose, 7)
    rounded[rounded == 0.] = 0.  # Make negative zero byte-identical.
    return rounded.tobytes()


def propose(seed, first, last, fail_mask, *, stage=0, best_params=None, seen=None):
    """Yield distinct (SE2 waypoints [8,3], parameter tuple) for one seed.

    Pass the same set as seen across stages. Stage 0 is the ordered coarse
    bank. Stage 1 tests additional profiles, or neighbors of best_params.
    Window boundaries first and last are times in seconds on the PDM grid.
    """
    seed = np.asarray(seed, dtype=np.float64)
    if (seed.shape != (8, 3) or not np.isfinite(seed).all() or
            not 0. <= first <= last <= 4.000001 or fail_mask not in range(1, 8)):
        raise ValueError("Expected a finite [8,3] seed, event times within [0,4], and an NC/DAC/TTC failure mask")
    first, last = min(first, 4.), min(last, 4.)
    if stage == 0:
        params = _ordered_coarse(fail_mask)
    elif stage == 1:
        spec = _additional(fail_mask) if best_params is None else _near(best_params, fail_mask)
        params = tuple(dict.fromkeys(spec))
    else:
        raise ValueError("Expected proposal stage 0 or 1")

    brake, offset, ratio, angle, hold = np.asarray(params, dtype=np.float64).T
    # Many lateral variants share the same speed profile. Interpolate each
    # distinct path once and use it for every compatible lateral correction.
    profiles, inverse = np.unique(np.column_stack((brake, hold)), axis=0, return_inverse=True)
    paths = _retime(seed, profiles[:, 0], profiles[:, 1], first, last)[inverse]
    end = min(4., last + 0.5)
    rise = _lateral_rise(_TIMES, first)
    blend = _smooth((_TIMES - first) / (end - first)) if end > first else np.zeros_like(rise)
    u = np.clip((_TIMES - 2.) / 2., 0., 1.)
    end_speed = np.linalg.norm(paths[:, -1, :2] - paths[:, -2, :2], axis=1) / 0.5
    slope_shape = 2. * end_speed[:, None] * u**3 * (-4. + 7.*u - 3.*u**2)
    lateral = offset[:, None] * rise * (1. + (ratio[:, None] - 1.) * blend)
    lateral += np.tan(np.deg2rad(angle))[:, None] * slope_shape

    xy = paths[:, :, :2]
    normals = np.stack((-np.sin(paths[:, :, 2]), np.cos(paths[:, :, 2])), axis=-1)
    shifted = xy + lateral[:, :, None] * normals
    old_chord, new_chord = _chords(xy), _chords(shifted)
    turning = (np.linalg.norm(old_chord, axis=-1) >= 0.1) & (np.linalg.norm(new_chord, axis=-1) >= 0.1)
    turn = np.arctan2(new_chord[:, :, 1], new_chord[:, :, 0]) - np.arctan2(old_chord[:, :, 1], old_chord[:, :, 0])
    yaw = paths[:, :, 2] + np.where(turning, turn, 0.)
    poses = np.dstack((shifted, np.arctan2(np.sin(yaw), np.cos(yaw))))
    seen = set() if seen is None else seen
    seen.add(_pose_key(seed))
    for i in np.flatnonzero(np.abs(lateral).max(axis=1) <= 1.60 + 1e-8):
        key = _pose_key(poses[i])
        if key not in seen:
            seen.add(key)
            yield poses[i], params[i]

