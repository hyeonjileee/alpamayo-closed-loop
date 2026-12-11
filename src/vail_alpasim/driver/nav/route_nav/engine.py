# SPDX-License-Identifier: Apache-2.0

"""Session-scoped, timestamp-joined route-navigation engine."""

from __future__ import annotations

import bisect
import math
from dataclasses import replace
from itertools import pairwise

import numpy as np

from .blindzone import reconstruct_blind_zone
from .config import RouteNavConfig
from .detector import TurnDetector
from .formatter import format_navigation
from .geometry import (
    finite_prefix_xy,
    interpolate_polyline,
    polyline_stations,
    transform_rig_to_tracking,
    wrap_angle,
)
from .tracker import ManeuverTracker
from .types import (
    DistanceSource,
    ManeuverDirection,
    ManeuverObservation,
    NavigationDecision,
    Pose2D,
    ResampledPolyline,
    RouteObservation,
)


class V6bSessionNavigator:   # the v6b engine, kept for reference (qsel 10-22: hybrid below replaces it)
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
                ego_yaw_rad=pose.yaw_rad,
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
            first_station = (
                self.config.first_waypoint_station_m
                if route.first_waypoint_station_m is None
                else route.first_waypoint_station_m
            )
            polyline = self._detector.preprocess(
                transform_rig_to_tracking(route.waypoints_in_rig, pose)
            )
            if polyline is not None:
                observations = self._detector.detect_resampled(polyline)
                if self.config.turn_chord_check:
                    observations = [
                        o for o in observations if self._chords_confirm(polyline, o, pose.yaw_rad)
                    ]
                if self.config.blind_zone_reconstruction and first_station > 0.0:
                    observations = self._with_blind_zone_turns(
                        route.waypoints_in_rig, pose, first_station, observations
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

    def _chords_confirm(
        self,
        polyline: ResampledPolyline,
        observation: ManeuverObservation,
        ego_yaw_rad: float,
    ) -> bool:
        """True when long chords before and after the detected turn differ in
        heading by at least ``turn_chord_min_deg`` in the turn direction."""

        stations, points = polyline.stations_m, polyline.points_xy
        length = self.config.turn_chord_length_m
        minimum_chord = 4.0

        def chord_heading(a: float, b: float) -> float:
            pa, pb = interpolate_polyline(points, stations, np.array([a, b]))
            return math.atan2(float(pb[1] - pa[1]), float(pb[0] - pa[0]))

        out_start = observation.exit_route_s_m
        out_end = min(float(stations[-1]), out_start + length)
        if out_end - out_start < minimum_chord:
            # Too little route after the turn to judge: wait for a later frame.
            # The route spans 42-80 m ahead, so a real turn shows enough route
            # after it long before it is announced (40 m); a kink at the route
            # end must not create an event the tracker then carries along.
            return False
        heading_out = chord_heading(out_start, out_end)
        in_end = observation.onset_route_s_m
        in_start = max(0.0, in_end - length)
        heading_in = (
            chord_heading(in_start, in_end)
            if in_end - in_start >= minimum_chord
            else ego_yaw_rad
        )
        difference = float(wrap_angle(heading_out - heading_in))
        if abs(difference) >= math.radians(150.0):
            return True  # a U-turn: the sign of a reversed heading is meaningless
        sign = 1.0 if observation.direction is ManeuverDirection.LEFT else -1.0
        return sign * difference >= math.radians(self.config.turn_chord_min_deg)

    def _with_blind_zone_turns(
        self,
        waypoints_rig: np.ndarray,
        pose: Pose2D,
        first_station: float,
        observations: list[ManeuverObservation],
    ) -> list[ManeuverObservation]:
        """Add turns that start in the gap before the first route waypoint.

        The reconstructed gap is used for detection only.  Its observations are
        expressed in the route's own stations (negative before the first
        waypoint), so the tracker keeps aligning and measuring on the real
        route points exactly as before, and turns visible in the route keep
        their stock detection."""

        prefix = reconstruct_blind_zone(waypoints_rig, first_station, self.config)
        if prefix is None:
            return observations
        route_xy = finite_prefix_xy(waypoints_rig)
        gap_m = float(polyline_stations(np.vstack((prefix, route_xy[:1])))[-1])
        combined = self._detector.preprocess(
            transform_rig_to_tracking(np.vstack((prefix, route_xy)), pose)
        )
        if combined is None:
            return observations
        # The stock detector needs half a heading window of route before a
        # turn, so it cannot see one that starts in the gap or just after it.
        visible_from_m = self.config.heading_window_m * 0.5
        result = list(observations)
        for observation in self._detector.detect_resampled(combined):
            shifted = replace(
                observation,
                onset_route_s_m=observation.onset_route_s_m - gap_m,
                midpoint_route_s_m=observation.midpoint_route_s_m - gap_m,
                peak_route_s_m=observation.peak_route_s_m - gap_m,
                exit_route_s_m=observation.exit_route_s_m - gap_m,
            )
            if shifted.onset_route_s_m >= visible_from_m:
                continue
            # A turn that runs from the gap into the route is also seen by the
            # route alone, as its tail.  One frame must not report it twice:
            # the gap view covers the whole turn, so it replaces the tail.
            result = [
                existing
                for existing in result
                if existing.direction is not shifted.direction
                or max(
                    existing.onset_route_s_m - shifted.exit_route_s_m,
                    shifted.onset_route_s_m - existing.exit_route_s_m,
                )
                > self.config.maneuver_match_radius_m
            ]
            result.append(shifted)
        return result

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


# ------------------------------------------------------------------------------------------------------------------
# qsel 10-22 (D240): the hybrid nav (fsm9 + v6b start U-turn,
# jm_driver/experiments/1021_nav_hybrid/nav_hybrid.py, copied unchanged as hybrid_fsm9.py) behind the SessionNavigator
# interface the driver service uses (adapters.service: submit_pose / submit_route / snapshot / reset).
# Feed exactly as the experiment evaluated it (code/nav_v6b_vs_fsm9.py, nav_extract.py): at each snapshot time, the
# newest submitted ego pose (local frame) and the route message with that pose's timestamp (rig frame, NaN rows
# dropped), one tracker update per distinct snapshot time, "Continue straight" before the first pose.
# Decision fields for the adaptive service: maneuver/phase from the hybrid state, active_event_id = a counter that
# moves when a new turn announcement starts (straight -> turn, or the direction flips), so semantic_key changes exactly
# when the announced manoeuvre changes; revisions as the v6b engine.
from .types import ManeuverPhase  # noqa: E402  (qsel hybrid adapter)


class SessionNavigator:
    def __init__(self, config: RouteNavConfig | None = None) -> None:
        self.config = RouteNavConfig() if config is None else config
        self.reset()

    def reset(self) -> None:
        from .hybrid_fsm9 import Fsm9Nav
        self._nav = Fsm9Nav()
        self._last_pose: Pose2D | None = None
        self._routes: dict[int, np.ndarray] = {}
        self._decision_cache: dict[int, NavigationDecision] = {}
        self._last_decision: NavigationDecision | None = None
        self._event_id = 0
        self._last_sem: tuple | None = None
        self._semantic_revision = 0
        self._prompt_revision = 0

    @property
    def tracker(self):
        return self._nav.tracker

    def submit_pose(self, pose: Pose2D) -> None:
        values = (pose.x, pose.y, pose.yaw_rad)
        if not all(math.isfinite(v) for v in values):
            raise ValueError("pose values must be finite")
        p = Pose2D(timestamp_us=int(pose.timestamp_us), x=float(pose.x), y=float(pose.y), yaw_rad=float(pose.yaw_rad))
        if self._last_pose is None or p.timestamp_us >= self._last_pose.timestamp_us:
            self._last_pose = p

    def submit_route(self, route: RouteObservation) -> None:
        w = np.asarray(route.waypoints_in_rig, dtype=np.float64)
        if w.ndim != 2 or w.shape[1] < 2:
            raise ValueError(f"route must have shape (N, >=2), got {w.shape}")
        w = w[:, :2]
        self._routes[int(route.timestamp_us)] = w[np.isfinite(w).all(axis=1)]
        if len(self._routes) > 400:
            for k in sorted(self._routes)[:-200]:
                self._routes.pop(k, None)

    def snapshot(self, timestamp_us: int) -> NavigationDecision:
        t = int(timestamp_us)
        cached = self._decision_cache.get(t)
        if cached is not None:
            return cached
        if self._last_decision is not None and t < self._last_decision.timestamp_us:
            return replace(self._last_decision, timestamp_us=t, diagnostic_reason="out_of_order_snapshot_hybrid")
        if self._last_pose is None:
            state, text = None, "Continue straight"
        else:
            p = self._last_pose
            state, text = self._nav.update(p.x, p.y, p.yaw_rad, self._routes.get(int(p.timestamp_us)))
        turn = text.startswith("Turn ")
        direction = None
        if turn:
            direction = ManeuverDirection.LEFT if text.startswith("Turn left") else ManeuverDirection.RIGHT
        sem = ("turn", None if direction is None else direction.value) if turn else ("straight",)
        if turn and sem != self._last_sem:
            self._event_id += 1
        self._last_sem = sem
        phase = None
        if turn and state is not None:
            phase = ManeuverPhase.EXECUTING if getattr(state, "state", "") == "in_turn" else ManeuverPhase.APPROACH
        dist = None if state is None else getattr(state, "distance_m", None)
        try:
            shown = int(text.split(" in ")[1].rstrip("m")) if turn else None
        except Exception:  # noqa: BLE001
            shown = None
        decision = NavigationDecision(
            nav_text=text, timestamp_us=t, maneuver=direction, phase=phase,
            remaining_distance_m=None if dist is None else float(dist), display_distance_m=shown,
            distance_source=DistanceSource.STORED_ROUTE_ARC if turn else DistanceSource.UNAVAILABLE,
            confidence=1.0 if turn else 0.0, active_event_id=self._event_id if turn else None,
            semantic_revision=0, prompt_revision=0,
            diagnostic_reason="hybrid_fsm9:" + ("" if state is None else str(getattr(state, "note", ""))),
            anchor_uncertainty_m=None)
        if self._last_decision is None or decision.semantic_key != self._last_decision.semantic_key:
            self._semantic_revision += 1
        if self._last_decision is None or decision.nav_text != self._last_decision.nav_text:
            self._prompt_revision += 1
        decision = replace(decision, semantic_revision=self._semantic_revision, prompt_revision=self._prompt_revision)
        self._last_decision = decision
        self._decision_cache[t] = decision
        if len(self._decision_cache) > 400:
            for k in sorted(self._decision_cache)[:-200]:
                self._decision_cache.pop(k, None)
        return decision
