# SPDX-License-Identifier: Apache-2.0

"""Session-scoped, timestamp-joined route-navigation engine."""

from __future__ import annotations

import bisect
import math
from dataclasses import replace
from itertools import pairwise

import numpy as np

from .config import RouteNavConfig
from .detector import TurnDetector
from .formatter import format_navigation
from .geometry import transform_rig_to_tracking, wrap_angle
from .tracker import ManeuverTracker
from .types import (
    DistanceSource,
    NavigationDecision,
    Pose2D,
    RouteObservation,
)


class SessionNavigator:
    """Own all navigation state for exactly one rollout session.

    Route and pose RPCs may arrive in either order.  A route is processed only
    after the pose with the exact same timestamp is present, which makes the
    core independent of RPC scheduling.
    """

    def __init__(self, config: RouteNavConfig | None = None) -> None:
        self.config = RouteNavConfig() if config is None else config
        self._detector = TurnDetector(self.config)
        self._tracker = ManeuverTracker(self.config)
        self.reset()

    def reset(self) -> None:
        self._tracker.reset()
        self._poses: dict[int, Pose2D] = {}
        self._pose_timestamps: list[int] = []
        self._pending_routes: dict[int, RouteObservation] = {}
        self._last_processed_route_us: int | None = None
        self._last_decision: NavigationDecision | None = None
        self._decision_cache: dict[int, NavigationDecision] = {}
        self._semantic_revision = 0
        self._prompt_revision = 0

    @property
    def tracker(self) -> ManeuverTracker:
        """Expose read-only-style diagnostics for tests and service metrics."""

        return self._tracker

    def submit_pose(self, pose: Pose2D) -> None:
        self._validate_timestamp(pose.timestamp_us)
        values = (pose.x, pose.y, pose.yaw_rad)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("pose values must be finite")
        timestamp_us = int(pose.timestamp_us)
        if timestamp_us in self._poses:
            return
        normalized = Pose2D(
            timestamp_us=timestamp_us,
            x=float(pose.x),
            y=float(pose.y),
            yaw_rad=float(wrap_angle(pose.yaw_rad)),
        )
        self._poses[timestamp_us] = normalized
        bisect.insort(self._pose_timestamps, timestamp_us)
        self._prune_pose_history()
        self._invalidate_decision_cache()
        self._reconcile_routes()

    def submit_route(self, route: RouteObservation) -> None:
        self._validate_timestamp(route.timestamp_us)
        timestamp_us = int(route.timestamp_us)
        if (
            self._last_processed_route_us is not None
            and timestamp_us <= self._last_processed_route_us
        ):
            return
        if timestamp_us in self._pending_routes:
            return
        points = np.asarray(route.waypoints_in_rig, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] < 2:
            raise ValueError(f"route must have shape (N, >=2), got {points.shape}")
        first_station = route.first_waypoint_station_m
        if first_station is not None and (
            not math.isfinite(first_station) or first_station < 0.0
        ):
            raise ValueError("first_waypoint_station_m must be finite and non-negative")
        self._pending_routes[timestamp_us] = RouteObservation(
            timestamp_us=timestamp_us,
            waypoints_in_rig=points.copy(),
            first_waypoint_station_m=(
                None if first_station is None else float(first_station)
            ),
        )
        self._bound_pending_routes()
        self._invalidate_decision_cache()
        self._reconcile_routes()

    def snapshot(self, timestamp_us: int) -> NavigationDecision:
        self._validate_timestamp(timestamp_us)
        timestamp_us = int(timestamp_us)
        self._reconcile_routes()
        cached = self._decision_cache.get(timestamp_us)
        if cached is not None:
            return cached

        if (
            self._last_decision is not None
            and timestamp_us < self._last_decision.timestamp_us
        ):
            return NavigationDecision(
                nav_text="Continue straight",
                timestamp_us=timestamp_us,
                maneuver=None,
                phase=None,
                remaining_distance_m=None,
                display_distance_m=None,
                distance_source=DistanceSource.UNAVAILABLE,
                confidence=0.0,
                anchor_uncertainty_m=None,
                active_event_id=None,
                semantic_revision=self._semantic_revision,
                prompt_revision=self._prompt_revision,
                diagnostic_reason="out_of_order_snapshot_unavailable",
            )

        pose = self._latest_pose_at(timestamp_us)
        maneuver = (
            None
            if pose is None
            else self._tracker.active_snapshot(
                pose.timestamp_us,
                self._signed_progress,
            )
        )
        formatted = format_navigation(maneuver, self.config)
        decision = NavigationDecision(
            timestamp_us=timestamp_us,
            nav_text=formatted.nav_text,
            maneuver=None if maneuver is None else maneuver.direction,
            phase=None if maneuver is None else maneuver.phase,
            remaining_distance_m=(
                None if maneuver is None else maneuver.remaining_distance_m
            ),
            display_distance_m=formatted.display_distance_m,
            distance_source=(
                DistanceSource.UNAVAILABLE
                if maneuver is None
                else maneuver.distance_source
            ),
            confidence=0.0 if maneuver is None else maneuver.confidence,
            anchor_uncertainty_m=(
                None if maneuver is None else maneuver.anchor_uncertainty_m
            ),
            active_event_id=None if maneuver is None else maneuver.event_id,
            semantic_revision=0,
            prompt_revision=0,
            diagnostic_reason=formatted.reason,
        )
        semantic_key = decision.semantic_key
        if self._last_decision is None or (
            semantic_key != self._last_decision.semantic_key
        ):
            self._semantic_revision += 1
        if self._last_decision is None or (
            decision.nav_text != self._last_decision.nav_text
        ):
            self._prompt_revision += 1
        decision = replace(
            decision,
            semantic_revision=self._semantic_revision,
            prompt_revision=self._prompt_revision,
        )
        self._last_decision = decision
        self._decision_cache[timestamp_us] = decision
        self._bound_decision_cache()
        return decision

    def _reconcile_routes(self) -> None:
        joined = sorted(set(self._pending_routes).intersection(self._poses))
        for timestamp_us in joined:
            if (
                self._last_processed_route_us is not None
                and timestamp_us <= self._last_processed_route_us
            ):
                self._pending_routes.pop(timestamp_us, None)
                continue
            route = self._pending_routes.pop(timestamp_us)
            pose = self._poses[timestamp_us]
            points_tracking = transform_rig_to_tracking(
                route.waypoints_in_rig,
                pose,
            )
            polyline = self._detector.preprocess(points_tracking)
            if polyline is not None:
                observations = self._detector.detect_resampled(polyline)
                first_station = (
                    self.config.first_waypoint_station_m
                    if route.first_waypoint_station_m is None
                    else route.first_waypoint_station_m
                )
                self._tracker.observe_route(
                    timestamp_us=timestamp_us,
                    polyline=polyline,
                    observations=observations,
                    first_waypoint_station_m=first_station,
                    signed_progress=self._signed_progress,
                )
            self._last_processed_route_us = timestamp_us

        if self._last_processed_route_us is not None:
            stale = [
                timestamp
                for timestamp in self._pending_routes
                if timestamp <= self._last_processed_route_us
            ]
            for timestamp in stale:
                self._pending_routes.pop(timestamp, None)

    def _signed_progress(self, start_us: int, end_us: int) -> float | None:
        if end_us < start_us or start_us not in self._poses:
            return None
        end_index = bisect.bisect_right(self._pose_timestamps, end_us)
        start_index = bisect.bisect_left(self._pose_timestamps, start_us)
        timestamps = self._pose_timestamps[start_index:end_index]
        if not timestamps or timestamps[0] != start_us:
            return None
        if len(timestamps) == 1:
            return 0.0

        progress = 0.0
        for first_us, second_us in pairwise(timestamps):
            first = self._poses[first_us]
            second = self._poses[second_us]
            delta = second.xy - first.xy
            distance = float(np.linalg.norm(delta))
            if distance > self.config.maximum_odometry_step_m:
                return None
            yaw_delta = float(wrap_angle(second.yaw_rad - first.yaw_rad))
            midpoint_yaw = first.yaw_rad + 0.5 * yaw_delta
            forward = np.array(
                [math.cos(midpoint_yaw), math.sin(midpoint_yaw)],
                dtype=np.float64,
            )
            progress += float(np.dot(delta, forward))
        return progress

    def _latest_pose_at(self, timestamp_us: int) -> Pose2D | None:
        index = bisect.bisect_right(self._pose_timestamps, timestamp_us) - 1
        if index < 0:
            return None
        return self._poses[self._pose_timestamps[index]]

    def _prune_pose_history(self) -> None:
        excess = len(self._pose_timestamps) - self.config.maximum_pose_history
        for _ in range(max(0, excess)):
            timestamp = self._pose_timestamps.pop(0)
            self._poses.pop(timestamp, None)

    def _bound_pending_routes(self) -> None:
        while len(self._pending_routes) > self.config.maximum_route_history:
            oldest = min(self._pending_routes)
            self._pending_routes.pop(oldest, None)

    def _invalidate_decision_cache(self) -> None:
        self._decision_cache.clear()

    def _bound_decision_cache(self) -> None:
        while len(self._decision_cache) > self.config.maximum_route_history:
            oldest = min(self._decision_cache)
            self._decision_cache.pop(oldest, None)

    @staticmethod
    def _validate_timestamp(timestamp_us: int) -> None:
        if isinstance(timestamp_us, bool) or int(timestamp_us) != timestamp_us:
            raise ValueError("timestamp_us must be an integer")
        if timestamp_us < 0:
            raise ValueError("timestamp_us must be non-negative")
