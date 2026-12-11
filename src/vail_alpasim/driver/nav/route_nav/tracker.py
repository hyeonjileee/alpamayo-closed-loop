# SPDX-License-Identifier: Apache-2.0

"""Persistent route stations and maneuver-event lifecycle tracking."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable

import numpy as np

from .config import RouteNavConfig
from .geometry import project_point_to_polyline, tangent_headings, wrap_angle
from .types import (
    DistanceSource,
    ManeuverDirection,
    ManeuverObservation,
    ManeuverPhase,
    ManeuverSnapshot,
    ResampledPolyline,
    RouteHistoryEntry,
    TrackedManeuver,
)

SignedProgress = Callable[[int, int], float | None]


_PHASE_RANK = {
    ManeuverPhase.FAR: 0,
    ManeuverPhase.APPROACH: 1,
    ManeuverPhase.IMMINENT: 2,
    ManeuverPhase.EXECUTING: 3,
    ManeuverPhase.PASSED: 4,
}


class ManeuverTracker:
    """Assign route snapshots to a common station and persist turn events."""

    def __init__(self, config: RouteNavConfig) -> None:
        self._config = config
        self.reset()

    def reset(self) -> None:
        self._route_history: deque[RouteHistoryEntry] = deque(
            maxlen=self._config.maximum_route_history
        )
        self._events: list[TrackedManeuver] = []
        self._next_event_id = 1
        self._next_component_id = 1

    @property
    def events(self) -> tuple[TrackedManeuver, ...]:
        return tuple(self._events)

    @property
    def route_history(self) -> tuple[RouteHistoryEntry, ...]:
        return tuple(self._route_history)

    def observe_route(
        self,
        *,
        timestamp_us: int,
        polyline: ResampledPolyline,
        observations: list[ManeuverObservation],
        first_waypoint_station_m: float,
        signed_progress: SignedProgress,
    ) -> RouteHistoryEntry:
        """Record one timestamp-joined route and associate its detections."""

        frame = self._station_route(
            timestamp_us=timestamp_us,
            polyline=polyline,
            first_waypoint_station_m=first_waypoint_station_m,
            signed_progress=signed_progress,
        )
        self._route_history.append(frame)
        self._associate_observations(
            frame=frame,
            observations=observations,
            first_waypoint_station_m=first_waypoint_station_m,
            signed_progress=signed_progress,
        )
        return frame

    def active_snapshot(
        self,
        timestamp_us: int,
        signed_progress: SignedProgress,
        ego_yaw_rad: float | None = None,
    ) -> ManeuverSnapshot | None:
        """Advance lifecycle state and return the nearest blocking event.

        ``ego_yaw_rad`` (tracking frame) adds how much of the turn is still
        ahead of the ego heading, which decides the prompt after the onset."""

        estimates: list[
            tuple[TrackedManeuver, float | None, float | None, DistanceSource]
        ] = []
        retained: list[TrackedManeuver] = []
        for event in self._events:
            onset, exit_distance, source = self._estimate_remaining(
                event, timestamp_us, signed_progress
            )
            self._advance_phase(event, onset, exit_distance)
            if event.phase is ManeuverPhase.PASSED:
                continue
            retained.append(event)
            estimates.append((event, onset, exit_distance, source))
        self._events = retained

        if not estimates:
            return None

        def active_key(
            item: tuple[
                TrackedManeuver,
                float | None,
                float | None,
                DistanceSource,
            ],
        ) -> tuple[int, float, int]:
            event, remaining, _, _ = item
            unavailable = remaining is None or not math.isfinite(remaining)
            value = math.inf if unavailable else float(remaining)
            return (1 if unavailable else 0, value, event.event_id)

        event, remaining, exit_distance, source = min(estimates, key=active_key)
        done_fraction = None
        if ego_yaw_rad is not None and math.isfinite(ego_yaw_rad):
            sign = 1.0 if event.direction is ManeuverDirection.LEFT else -1.0
            total = sign * float(wrap_angle(event.exit_heading_rad - event.entry_heading_rad))
            if total > 1.0e-3:
                done = sign * float(wrap_angle(ego_yaw_rad - event.entry_heading_rad))
                done_fraction = float(min(1.0, max(0.0, done / total)))
        return ManeuverSnapshot(
            event_id=event.event_id,
            direction=event.direction,
            phase=event.phase,
            remaining_distance_m=remaining,
            remaining_to_exit_m=exit_distance,
            distance_source=source,
            confidence=event.confidence,
            anchor_uncertainty_m=event.anchor_uncertainty_m,
            turn_done_fraction=done_fraction,
        )

    def _station_route(
        self,
        *,
        timestamp_us: int,
        polyline: ResampledPolyline,
        first_waypoint_station_m: float,
        signed_progress: SignedProgress,
    ) -> RouteHistoryEntry:
        if not self._route_history:
            component_id = self._next_component_id
            self._next_component_id += 1
            first_global_station = 0.0
            source = DistanceSource.STORED_ROUTE_ARC
        else:
            latest = self._route_history[-1]
            progress = signed_progress(latest.timestamp_us, timestamp_us)
            predicted = (
                None
                if progress is None
                else (latest.ego_global_station_m + progress + first_waypoint_station_m)
            )
            alignment = self._find_alignment(polyline, predicted)
            if alignment is not None:
                component_id, first_global_station = alignment
                source = DistanceSource.STORED_ROUTE_ARC
            elif predicted is not None:
                component_id = latest.component_id
                first_global_station = predicted
                source = DistanceSource.ODOMETRY
            else:
                component_id = self._next_component_id
                self._next_component_id += 1
                first_global_station = 0.0
                # The component has an arbitrary origin, but distances within
                # this snapshot are still exact route arc distances.
                source = DistanceSource.STORED_ROUTE_ARC

        return RouteHistoryEntry(
            timestamp_us=timestamp_us,
            component_id=component_id,
            points_xy_tracking=polyline.points_xy.copy(),
            local_stations_m=polyline.stations_m.copy(),
            first_global_station_m=float(first_global_station),
            ego_global_station_m=float(first_global_station - first_waypoint_station_m),
            distance_source=source,
        )

    def _find_alignment(
        self,
        polyline: ResampledPolyline,
        predicted_offset_m: float | None,
    ) -> tuple[int, float] | None:
        best: tuple[float, int, float] | None = None
        latest_component = self._route_history[-1].component_id
        for reference in reversed(self._route_history):
            if reference.component_id != latest_component:
                continue
            result = self._align_to_reference(
                polyline,
                reference,
                predicted_offset_m,
            )
            if result is None:
                continue
            offset, median_residual = result
            candidate = (median_residual, reference.component_id, offset)
            if best is None or candidate[0] < best[0]:
                best = candidate
        if best is None:
            return None
        return best[1], best[2]

    def _align_to_reference(
        self,
        polyline: ResampledPolyline,
        reference: RouteHistoryEntry,
        predicted_offset_m: float | None,
    ) -> tuple[float, float] | None:
        new_headings = tangent_headings(polyline, self._config.tangent_half_window_m)
        candidates: list[tuple[float, float, float, float]] = []
        for index, point in enumerate(polyline.points_xy):
            projection = project_point_to_polyline(
                point,
                reference.points_xy_tracking,
                reference.global_stations_m,
            )
            if projection is None:
                continue
            if (
                projection.lateral_distance_m
                > self._config.route_alignment_max_lateral_m
            ):
                continue
            segment = (
                reference.points_xy_tracking[projection.segment_index + 1]
                - reference.points_xy_tracking[projection.segment_index]
            )
            reference_heading = math.atan2(segment[1], segment[0])
            heading_error = abs(
                float(wrap_angle(new_headings[index] - reference_heading))
            )
            if heading_error > math.radians(
                self._config.route_alignment_max_heading_deg
            ):
                continue
            offset = projection.station_m - float(polyline.stations_m[index])
            if (
                predicted_offset_m is not None
                and abs(offset - predicted_offset_m)
                > self._config.maximum_measurement_jump_m
            ):
                continue
            candidates.append(
                (
                    float(polyline.stations_m[index]),
                    projection.station_m,
                    offset,
                    projection.lateral_distance_m,
                )
            )

        if len(candidates) < self._config.route_alignment_min_inliers:
            return None
        median_offset = float(np.median([item[2] for item in candidates]))
        inliers = [
            item
            for item in candidates
            if abs(item[2] - median_offset)
            <= self._config.route_alignment_offset_tolerance_m
        ]
        if len(inliers) < self._config.route_alignment_min_inliers:
            return None
        new_stations = np.asarray([item[0] for item in inliers])
        projected_stations = np.asarray([item[1] for item in inliers])
        if float(new_stations[-1] - new_stations[0]) < (
            self._config.route_alignment_min_span_m
        ):
            return None
        if np.any(np.diff(projected_stations) < -0.25):
            return None
        final_offset = float(np.median([item[2] for item in inliers]))
        median_residual = float(np.median([item[3] for item in inliers]))
        return final_offset, median_residual

    def _associate_observations(
        self,
        *,
        frame: RouteHistoryEntry,
        observations: list[ManeuverObservation],
        first_waypoint_station_m: float,
        signed_progress: SignedProgress,
    ) -> None:
        used_event_ids: set[int] = set()
        for observation in sorted(observations, key=lambda item: item.onset_route_s_m):
            measured_onset_remaining = (
                first_waypoint_station_m + observation.onset_route_s_m
            )
            measured_exit_remaining = (
                first_waypoint_station_m + observation.exit_route_s_m
            )
            onset_station = frame.first_global_station_m + observation.onset_route_s_m
            midpoint_station = (
                frame.first_global_station_m + observation.midpoint_route_s_m
            )
            exit_station = frame.first_global_station_m + observation.exit_route_s_m
            match = self._match_event(
                observation=observation,
                frame=frame,
                onset_station_m=onset_station,
                exit_station_m=exit_station,
                measured_remaining_m=measured_onset_remaining,
                signed_progress=signed_progress,
                excluded_ids=used_event_ids,
            )
            if match is None:
                event = TrackedManeuver(
                    event_id=self._next_event_id,
                    direction=observation.direction,
                    component_id=frame.component_id,
                    onset_station_m=onset_station,
                    midpoint_station_m=midpoint_station,
                    exit_station_m=exit_station,
                    onset_xy_tracking=observation.onset_xy_tracking.copy(),
                    midpoint_xy_tracking=observation.midpoint_xy_tracking.copy(),
                    exit_xy_tracking=observation.exit_xy_tracking.copy(),
                    reference_timestamp_us=frame.timestamp_us,
                    reference_onset_remaining_m=measured_onset_remaining,
                    reference_exit_remaining_m=measured_exit_remaining,
                    last_seen_timestamp_us=frame.timestamp_us,
                    observation_count=1,
                    phase=self._phase_for_distance(measured_onset_remaining),
                    confidence=observation.confidence,
                    anchor_uncertainty_m=observation.anchor_uncertainty_m,
                    distance_source=DistanceSource.STORED_ROUTE_ARC,
                    exit_heading_rad=observation.exit_heading_rad,
                    entry_heading_rad=observation.entry_heading_rad,
                )
                self._next_event_id += 1
                self._events.append(event)
                used_event_ids.add(event.event_id)
                continue

            used_event_ids.add(match.event_id)
            same_component = match.component_id == frame.component_id
            update_anchor = (
                match.observation_count < self._config.maximum_anchor_updates
            )
            alpha = self._config.anchor_update_alpha if update_anchor else 0.0
            if not same_component:
                alpha = 1.0
            match.component_id = frame.component_id
            # The exit (entry) heading is only trustworthy from a view that
            # reaches at least as far as the known end (start) of the turn; a
            # partial view of a long bend cuts it short.
            if not same_component or exit_station >= match.exit_station_m - 1.0:
                match.exit_heading_rad = observation.exit_heading_rad
            if not same_component or onset_station <= match.onset_station_m + 1.0:
                match.entry_heading_rad = observation.entry_heading_rad
            if same_component:
                # A long bend can enter the rolling lookahead a little at a
                # time.  Its first partial observation has a necessarily short
                # onset..exit interval; later observations must expand that
                # envelope instead of manufacturing duplicate turn events.
                # Preserve the earliest supported onset and latest supported
                # exit even after the ordinary anchor-update budget is spent.
                if onset_station < match.onset_station_m:
                    match.onset_station_m = onset_station
                    match.onset_xy_tracking = observation.onset_xy_tracking.copy()
                if exit_station > match.exit_station_m:
                    match.exit_station_m = exit_station
                    match.exit_xy_tracking = observation.exit_xy_tracking.copy()
            else:
                match.onset_station_m = onset_station
                match.onset_xy_tracking = observation.onset_xy_tracking.copy()
                match.exit_station_m = exit_station
                match.exit_xy_tracking = observation.exit_xy_tracking.copy()
            match.midpoint_station_m = self._blend(
                match.midpoint_station_m, midpoint_station, alpha
            )
            match.midpoint_xy_tracking = self._blend_array(
                match.midpoint_xy_tracking,
                observation.midpoint_xy_tracking,
                alpha,
            )
            match.reference_timestamp_us = frame.timestamp_us
            match.reference_onset_remaining_m = (
                match.onset_station_m - frame.ego_global_station_m
            )
            match.reference_exit_remaining_m = (
                match.exit_station_m - frame.ego_global_station_m
            )
            match.last_seen_timestamp_us = frame.timestamp_us
            match.observation_count += 1
            match.confidence = self._blend(
                match.confidence, observation.confidence, alpha
            )
            match.anchor_uncertainty_m = max(
                match.anchor_uncertainty_m,
                observation.anchor_uncertainty_m,
            )
            match.distance_source = frame.distance_source

        self._bound_events(frame.timestamp_us, signed_progress)

    def _match_event(
        self,
        *,
        observation: ManeuverObservation,
        frame: RouteHistoryEntry,
        onset_station_m: float,
        exit_station_m: float,
        measured_remaining_m: float,
        signed_progress: SignedProgress,
        excluded_ids: set[int],
    ) -> TrackedManeuver | None:
        best: tuple[float, TrackedManeuver] | None = None
        for event in self._events:
            if (
                event.event_id in excluded_ids
                or event.direction is not observation.direction
            ):
                continue
            if event.phase is ManeuverPhase.PASSED:
                continue
            if event.component_id == frame.component_id:
                interval_gap = max(
                    event.onset_station_m - exit_station_m,
                    onset_station_m - event.exit_station_m,
                    0.0,
                )
                if interval_gap > self._config.maneuver_match_radius_m:
                    continue
                score = interval_gap + 0.05 * abs(
                    event.onset_station_m - onset_station_m
                )
                if best is None or score < best[0]:
                    best = (score, event)
                continue

            # If overlap alignment failed and a new route component was
            # created, fall back to physical anchors and odometry prediction.
            anchor_distance = float(
                np.linalg.norm(
                    event.midpoint_xy_tracking - observation.midpoint_xy_tracking
                )
            )
            if anchor_distance > self._config.maneuver_match_radius_m:
                continue
            predicted, _, _ = self._estimate_remaining(
                event, frame.timestamp_us, signed_progress
            )
            if (
                predicted is not None
                and abs(predicted - measured_remaining_m)
                > self._config.maximum_measurement_jump_m
            ):
                continue
            residual = (
                0.0 if predicted is None else abs(predicted - measured_remaining_m)
            )
            score = anchor_distance + 0.25 * residual
            if best is None or score < best[0]:
                best = (score, event)
        return None if best is None else best[1]

    def _bound_events(
        self,
        timestamp_us: int,
        signed_progress: SignedProgress,
    ) -> None:
        if len(self._events) <= self._config.maximum_events:
            return

        def event_key(event: TrackedManeuver) -> tuple[int, float, int]:
            remaining, _, _ = self._estimate_remaining(
                event, timestamp_us, signed_progress
            )
            unavailable = remaining is None
            return (
                1 if unavailable else 0,
                math.inf if remaining is None else remaining,
                event.event_id,
            )

        self._events = sorted(self._events, key=event_key)[
            : self._config.maximum_events
        ]

    def _estimate_remaining(
        self,
        event: TrackedManeuver,
        timestamp_us: int,
        signed_progress: SignedProgress,
    ) -> tuple[float | None, float | None, DistanceSource]:
        frame = self._latest_frame_at(timestamp_us)
        if frame is not None and frame.component_id == event.component_id:
            progress = signed_progress(frame.timestamp_us, timestamp_us)
            if progress is not None:
                ego_station = frame.ego_global_station_m + progress
                source = frame.distance_source
                if timestamp_us != frame.timestamp_us:
                    source = DistanceSource.ODOMETRY
                return (
                    event.onset_station_m - ego_station,
                    event.exit_station_m - ego_station,
                    source,
                )

        progress = signed_progress(event.reference_timestamp_us, timestamp_us)
        if progress is None:
            return None, None, DistanceSource.UNAVAILABLE
        source = event.distance_source
        if timestamp_us != event.reference_timestamp_us:
            source = DistanceSource.ODOMETRY
        return (
            event.reference_onset_remaining_m - progress,
            event.reference_exit_remaining_m - progress,
            source,
        )

    def _latest_frame_at(self, timestamp_us: int) -> RouteHistoryEntry | None:
        for entry in reversed(self._route_history):
            if entry.timestamp_us <= timestamp_us:
                return entry
        return None

    def _advance_phase(
        self,
        event: TrackedManeuver,
        onset_remaining_m: float | None,
        exit_remaining_m: float | None,
    ) -> None:
        if (
            exit_remaining_m is not None
            and exit_remaining_m <= -self._config.pass_margin_m
        ):
            event.phase = ManeuverPhase.PASSED
            return
        if event.phase is ManeuverPhase.EXECUTING:
            return
        if onset_remaining_m is None or not math.isfinite(onset_remaining_m):
            return
        candidate = self._phase_for_distance(onset_remaining_m)
        if _PHASE_RANK[candidate] > _PHASE_RANK[event.phase]:
            event.phase = candidate

    def _phase_for_distance(self, remaining_m: float) -> ManeuverPhase:
        if remaining_m <= 0.0:
            return ManeuverPhase.EXECUTING
        if remaining_m < self._config.announce_min_m:
            return ManeuverPhase.IMMINENT
        if remaining_m <= self._config.announce_max_m:
            return ManeuverPhase.APPROACH
        return ManeuverPhase.FAR

    @staticmethod
    def _blend(old: float, new: float, alpha: float) -> float:
        return (1.0 - alpha) * old + alpha * new

    @staticmethod
    def _blend_array(old: np.ndarray, new: np.ndarray, alpha: float) -> np.ndarray:
        return (1.0 - alpha) * old + alpha * new
