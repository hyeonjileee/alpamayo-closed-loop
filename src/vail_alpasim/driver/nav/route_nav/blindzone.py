# SPDX-License-Identifier: Apache-2.0

"""Reconstruct the route gap between the ego and the first route waypoint.

The challenge route generator drops the first 40 m of the route, so the first
waypoint the driver receives lies about 42 m ahead *along the route*.  A
junction turn inside that gap never appears in the route polyline: the route
only shows the road after the turn, and the only evidence of the turn is that
the route heading differs from the ego heading.  The stock detector looks at
route geometry alone, so such a turn was announced as ``Continue straight``
(10-18 audit: 27 of 59 junction turns on the 441 evaluation scenes).

The gap is modelled as straight -> circular arc -> straight, which is what an
intersection turn looks like.  The arc radius is chosen so that the path length
equals the known along-route distance to the first waypoint; the ego heading,
the first waypoint and the route heading there pin down the rest.  The result
is used to detect a turn starting in the gap; stations stay those of the real
route (engine._with_blind_zone_turns).  Only junction-like heading differences
(60-150 deg) are rebuilt, and geometry the corner model cannot explain is
left alone.
"""

from __future__ import annotations

import math

import numpy as np

from .config import RouteNavConfig
from .geometry import finite_prefix_xy, wrap_angle


def reconstruct_blind_zone(
    waypoints_rig: np.ndarray,
    first_waypoint_station_m: float,
    config: RouteNavConfig,
) -> np.ndarray | None:
    """Return rig-frame points from the ego (inclusive) up to the first route
    waypoint (exclusive), or ``None`` when there is nothing to reconstruct."""

    if not math.isfinite(first_waypoint_station_m) or first_waypoint_station_m <= 0.0:
        return None
    points = finite_prefix_xy(waypoints_rig)
    if len(points) < 2:
        return None
    first = points[0]
    direction = _route_heading_at_start(points)
    if direction is None:
        return None
    theta = float(wrap_angle(direction))
    if first[0] <= 0.5 or float(np.hypot(*first)) < 2.0:
        # The first waypoint is beside or behind the ego: no gap ahead to model.
        return None
    turn = abs(theta)
    if not math.radians(config.blind_zone_min_turn_deg) <= turn <= math.radians(
        config.blind_zone_max_turn_deg
    ):
        # Only a junction-like heading difference is rebuilt.  On the
        # GT-follow packs (10-20) gap turns the human really made had a median
        # |theta| of 87 deg (25 % below 75); the wrong ones -- gentle bends,
        # route kinks on a straight path, the tail of a turn in progress --
        # sat at 45-52 deg, and smaller differences found no real turn at all.
        return None
    # When the corner model does not fit, the route is left as it is.
    return _corner_path(first, theta, first_waypoint_station_m, config)


def _route_heading_at_start(points: np.ndarray) -> float | None:
    for index in range(1, min(len(points), 4)):
        delta = points[index] - points[0]
        if float(np.linalg.norm(delta)) >= 1.0e-3:
            return math.atan2(float(delta[1]), float(delta[0]))
    return None


def _corner_path(
    first: np.ndarray,
    theta: float,
    station_m: float,
    config: RouteNavConfig,
) -> np.ndarray | None:
    """Straight along the ego heading, a circular arc of ``theta``, then
    straight along the route heading into ``first``.  ``None`` when the two
    lines do not meet ahead of the ego and before the first waypoint."""

    sin_t, cos_t = math.sin(theta), math.cos(theta)
    if abs(sin_t) < 1.0e-6:
        return None
    exit_parameter = -float(first[1]) / sin_t  # from ``first`` back to the corner
    corner_distance = float(first[0]) + exit_parameter * cos_t  # ego -> corner
    exit_distance = -exit_parameter  # corner -> first waypoint
    if corner_distance <= 0.5 or exit_distance <= 0.5:
        return None

    half = 0.5 * abs(theta)
    tan_half = math.tan(half)
    shortening = 2.0 * tan_half - abs(theta)  # corner path minus arc path, per metre of radius
    excess = corner_distance + exit_distance - station_m
    if shortening > 1.0e-6 and excess > 0.0:
        radius = excess / shortening
    else:
        radius = config.blind_zone_default_radius_m
    radius = max(radius, config.blind_zone_min_radius_m)
    tangent = radius * tan_half
    if tangent > min(corner_distance, exit_distance):
        # The ego (turn under way) or the first waypoint (turn just made)
        # sits close to the corner: the arc must start or end there.
        tangent = min(corner_distance, exit_distance)
        radius = tangent / tan_half
        if radius < config.blind_zone_min_radius_m:
            # No arc of a sane radius fits.  A first waypoint right beside
            # the corner with a large heading difference is a route glitch
            # (one waypoint projected onto a crossing lane); a kink there
            # would only mislead the detector.
            return None

    sign = 1.0 if theta > 0.0 else -1.0
    arc_start = np.array([corner_distance - tangent, 0.0], dtype=np.float64)
    center = np.array([corner_distance - tangent, sign * radius], dtype=np.float64)
    n_arc = max(2, int(math.ceil(radius * abs(theta))))
    sweep = np.linspace(0.0, abs(theta), n_arc + 1)
    arc = center + radius * np.column_stack((np.sin(sweep), -sign * np.cos(sweep)))
    arc_end = arc[-1]

    approach = _straight(np.zeros(2), arc_start, include_end=False)
    exit_leg = _straight(arc_end, first, include_end=False)[1:]  # arc_end is in ``arc``
    return np.vstack((approach, arc, exit_leg))


def _straight(start: np.ndarray, end: np.ndarray, *, include_end: bool) -> np.ndarray:
    length = float(np.linalg.norm(end - start))
    n = max(1, int(math.ceil(length)))
    t = np.linspace(0.0, 1.0, n + 1)
    if not include_end:
        t = t[:-1]
    return start + np.outer(t, end - start)


__all__ = ["reconstruct_blind_zone"]
