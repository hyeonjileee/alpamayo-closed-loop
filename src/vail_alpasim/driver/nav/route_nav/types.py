# SPDX-License-Identifier: Apache-2.0

"""Small dependency-light types for route navigation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class ManeuverDirection(str, Enum):
    LEFT = "left"
    RIGHT = "right"


class ManeuverPhase(str, Enum):
    FAR = "far"
    APPROACH = "approach"
    IMMINENT = "imminent"
    EXECUTING = "executing"
    PASSED = "passed"


class DistanceSource(str, Enum):
    STORED_ROUTE_ARC = "stored_route_arc"
    ODOMETRY = "odometry"
    EUCLIDEAN = "euclidean"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class Pose2D:
    timestamp_us: int
    x: float
    y: float
    yaw_rad: float

    @property
    def xy(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=np.float64)


@dataclass(frozen=True)
class RouteObservation:
    """Route points in the rig frame at ``timestamp_us``."""

    timestamp_us: int
    waypoints_in_rig: np.ndarray = field(repr=False)
    first_waypoint_station_m: float | None = None


@dataclass(frozen=True)
class ResampledPolyline:
    points_xy: np.ndarray = field(repr=False)
    stations_m: np.ndarray = field(repr=False)
    native_spacing_m: float


@dataclass(frozen=True)
class ManeuverObservation:
    direction: ManeuverDirection
    onset_route_s_m: float
    midpoint_route_s_m: float
    peak_route_s_m: float
    exit_route_s_m: float
    onset_xy_tracking: np.ndarray = field(repr=False)
    midpoint_xy_tracking: np.ndarray = field(repr=False)
    peak_xy_tracking: np.ndarray = field(repr=False)
    exit_xy_tracking: np.ndarray = field(repr=False)
    net_heading_change_rad: float
    confidence: float
    anchor_uncertainty_m: float
    support_points_xy_tracking: np.ndarray = field(repr=False)
    support_stations_m: np.ndarray = field(repr=False)
    # Route heading before and after the maneuver (tracking frame); the ego's
    # own heading between the two tells how much of the turn is done.
    exit_heading_rad: float = 0.0
    entry_heading_rad: float = 0.0


@dataclass(frozen=True)
class NavigationDecision:
    nav_text: str
    timestamp_us: int
    maneuver: ManeuverDirection | None
    phase: ManeuverPhase | None
    remaining_distance_m: float | None
    display_distance_m: int | None
    distance_source: DistanceSource
    confidence: float
    active_event_id: int | None
    semantic_revision: int
    prompt_revision: int
    diagnostic_reason: str
    anchor_uncertainty_m: float | None = None

    @property
    def semantic_key(self) -> tuple[str, str | None, int | None]:
        if self.nav_text.startswith("Turn "):
            direction = None if self.maneuver is None else self.maneuver.value
            return ("turn", direction, self.active_event_id)
        return ("straight", None, None)


@dataclass(frozen=True)
class RouteHistoryEntry:
    """One route snapshot assigned to a persistent one-dimensional station."""

    timestamp_us: int
    component_id: int
    points_xy_tracking: np.ndarray = field(repr=False)
    local_stations_m: np.ndarray = field(repr=False)
    first_global_station_m: float
    ego_global_station_m: float
    distance_source: DistanceSource

    @property
    def global_stations_m(self) -> np.ndarray:
        return self.first_global_station_m + self.local_stations_m


@dataclass
class TrackedManeuver:
    event_id: int
    direction: ManeuverDirection
    component_id: int
    onset_station_m: float
    midpoint_station_m: float
    exit_station_m: float
    onset_xy_tracking: np.ndarray = field(repr=False)
    midpoint_xy_tracking: np.ndarray = field(repr=False)
    exit_xy_tracking: np.ndarray = field(repr=False)
    reference_timestamp_us: int
    reference_onset_remaining_m: float
    reference_exit_remaining_m: float
    last_seen_timestamp_us: int
    observation_count: int
    phase: ManeuverPhase
    confidence: float
    anchor_uncertainty_m: float
    distance_source: DistanceSource
    exit_heading_rad: float = 0.0
    entry_heading_rad: float = 0.0


@dataclass(frozen=True)
class ManeuverSnapshot:
    event_id: int
    direction: ManeuverDirection
    phase: ManeuverPhase
    remaining_distance_m: float | None
    remaining_to_exit_m: float | None
    distance_source: DistanceSource
    confidence: float
    anchor_uncertainty_m: float
    # Share of the maneuver's heading change the ego has already made (0 at
    # the entry heading, 1 at the exit heading); ``None`` when the ego yaw is
    # unknown.
    turn_done_fraction: float | None = None

    @property
    def remaining_to_onset_m(self) -> float | None:
        """Backward-compatible, explicit name for the onset distance."""

        return self.remaining_distance_m
