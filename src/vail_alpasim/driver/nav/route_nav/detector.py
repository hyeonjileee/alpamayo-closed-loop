# SPDX-License-Identifier: Apache-2.0

"""Windowed-heading maneuver detector with operational turn anchors."""

from __future__ import annotations

import math

import numpy as np

from .config import RouteNavConfig
from .geometry import (
    finite_prefix_xy,
    interpolate_polyline,
    resample_polyline,
    tangent_headings,
    wrap_angle,
)
from .types import ManeuverDirection, ManeuverObservation, ResampledPolyline


class TurnDetector:
    def __init__(self, config: RouteNavConfig) -> None:
        self._config = config

    def preprocess(self, waypoints_xy: np.ndarray) -> ResampledPolyline | None:
        prefix = finite_prefix_xy(waypoints_xy)
        return resample_polyline(
            prefix,
            interval_m=self._config.resample_interval_m,
            duplicate_epsilon_m=self._config.duplicate_epsilon_m,
            maximum_segment_length_m=self._config.maximum_segment_length_m,
        )

    def detect(self, waypoints_xy_tracking: np.ndarray) -> list[ManeuverObservation]:
        polyline = self.preprocess(waypoints_xy_tracking)
        if polyline is None:
            return []
        return self.detect_resampled(polyline)

    def detect_resampled(
        self, polyline: ResampledPolyline
    ) -> list[ManeuverObservation]:
        half_window = self._config.heading_window_m * 0.5
        if polyline.stations_m[-1] < self._config.heading_window_m * 1.5:
            return []

        headings = tangent_headings(polyline, self._config.tangent_half_window_m)
        valid = (polyline.stations_m >= half_window) & (
            polyline.stations_m <= polyline.stations_m[-1] - half_window
        )
        before = np.interp(
            polyline.stations_m - half_window,
            polyline.stations_m,
            headings,
        )
        after = np.interp(
            polyline.stations_m + half_window,
            polyline.stations_m,
            headings,
        )
        deltas = np.asarray(wrap_angle(after - before))
        threshold = math.radians(self._config.turn_threshold_deg)
        candidates = valid & (np.abs(deltas) >= threshold)
        clusters = self._candidate_clusters(polyline.stations_m, deltas, candidates)
        observations = [
            observation
            for start, end, sign in clusters
            if (
                observation := self._build_observation(
                    polyline,
                    headings,
                    deltas,
                    start,
                    end,
                    sign,
                )
            )
            is not None
        ]
        return self._deduplicate_observations(observations)

    def _candidate_clusters(
        self,
        stations: np.ndarray,
        deltas: np.ndarray,
        candidates: np.ndarray,
    ) -> list[tuple[int, int, int]]:
        indices = np.flatnonzero(candidates)
        if len(indices) == 0:
            return []
        clusters: list[tuple[int, int, int]] = []
        start = int(indices[0])
        end = start
        sign = 1 if deltas[start] > 0.0 else -1
        for raw_index in indices[1:]:
            index = int(raw_index)
            current_sign = 1 if deltas[index] > 0.0 else -1
            gap = float(stations[index] - stations[end])
            maximum_gap = (
                self._config.candidate_merge_gap_m + self._config.resample_interval_m
            )
            if current_sign == sign and gap <= maximum_gap:
                end = index
                continue
            clusters.append((start, end, sign))
            start = end = index
            sign = current_sign
        clusters.append((start, end, sign))
        return clusters

    def _build_observation(
        self,
        polyline: ResampledPolyline,
        headings: np.ndarray,
        deltas: np.ndarray,
        start_index: int,
        end_index: int,
        sign: int,
    ) -> ManeuverObservation | None:
        stations = polyline.stations_m
        support_pad = self._config.heading_window_m * 0.5
        support_start_s = max(0.0, float(stations[start_index]) - support_pad)
        support_end_s = min(
            float(stations[-1]), float(stations[end_index]) + support_pad
        )
        support_mask = (stations >= support_start_s) & (stations <= support_end_s)
        support_indices = np.flatnonzero(support_mask)
        if len(support_indices) < 3:
            return None

        pre_end_s = float(stations[start_index]) - support_pad * 0.25
        post_start_s = float(stations[end_index]) + support_pad * 0.25
        pre_mask = support_mask & (stations <= pre_end_s)
        post_mask = support_mask & (stations >= post_start_s)
        if not pre_mask.any() or not post_mask.any():
            return None
        initial_heading = float(np.median(headings[pre_mask]))
        final_heading = float(np.median(headings[post_mask]))
        net = float(wrap_angle(final_heading - initial_heading))
        threshold = math.radians(self._config.turn_threshold_deg)
        if abs(net) < threshold or (1 if net > 0.0 else -1) != sign:
            # Window deltas near the edge can be stronger than the complete,
            # well-supported transition.  Do not manufacture an anchor there.
            return None

        local_headings = headings[support_indices]
        increments = np.asarray(wrap_angle(np.diff(local_headings)))
        total_variation = float(np.abs(increments).sum())
        coherence = abs(float(increments.sum())) / max(total_variation, 1.0e-9)
        if coherence < self._config.minimum_heading_coherence:
            return None

        total_turn = abs(net)
        signed_progress = sign * np.asarray(wrap_angle(headings - initial_heading))
        signed_progress = np.clip(signed_progress, 0.0, total_turn)
        onset_angle = math.radians(
            min(
                self._config.onset_max_heading_deg,
                max(
                    self._config.onset_min_heading_deg,
                    math.degrees(total_turn) * self._config.onset_progress_fraction,
                ),
            )
        )
        onset_index = self._persistent_crossing(
            stations,
            signed_progress,
            onset_angle,
            support_indices[0],
            support_indices[-1],
        )
        midpoint_index = self._persistent_crossing(
            stations,
            signed_progress,
            total_turn * self._config.midpoint_progress_fraction,
            support_indices[0],
            support_indices[-1],
        )
        exit_index = self._persistent_crossing(
            stations,
            signed_progress,
            total_turn * self._config.exit_progress_fraction,
            support_indices[0],
            support_indices[-1],
        )
        if onset_index is None or midpoint_index is None or exit_index is None:
            return None

        curvature = np.zeros_like(headings)
        delta_s = np.diff(stations)
        curvature[1:] = np.abs(np.asarray(wrap_angle(np.diff(headings)))) / np.maximum(
            delta_s, 1.0e-9
        )
        peak_region = np.arange(onset_index, exit_index + 1)
        peak_index = int(peak_region[np.argmax(curvature[peak_region])])
        peak_delta = float(np.max(np.abs(deltas[start_index : end_index + 1])))
        confidence = min(
            1.0,
            0.5 * coherence + 0.5 * min(1.0, peak_delta / max(threshold, 1.0e-9)),
        )
        uncertainty = max(
            self._config.resample_interval_m,
            polyline.native_spacing_m * 0.5,
        )

        def point_at(index: int) -> np.ndarray:
            return interpolate_polyline(
                polyline.points_xy,
                stations,
                float(stations[index]),
            ).copy()

        return ManeuverObservation(
            direction=(ManeuverDirection.LEFT if sign > 0 else ManeuverDirection.RIGHT),
            onset_route_s_m=float(stations[onset_index]),
            midpoint_route_s_m=float(stations[midpoint_index]),
            peak_route_s_m=float(stations[peak_index]),
            exit_route_s_m=float(stations[exit_index]),
            onset_xy_tracking=point_at(onset_index),
            midpoint_xy_tracking=point_at(midpoint_index),
            peak_xy_tracking=point_at(peak_index),
            exit_xy_tracking=point_at(exit_index),
            net_heading_change_rad=net,
            confidence=confidence,
            anchor_uncertainty_m=uncertainty,
            support_points_xy_tracking=polyline.points_xy.copy(),
            support_stations_m=stations.copy(),
            exit_heading_rad=float(wrap_angle(final_heading)),
            entry_heading_rad=float(wrap_angle(initial_heading)),
        )

    def _persistent_crossing(
        self,
        stations: np.ndarray,
        values: np.ndarray,
        threshold: float,
        first_index: int,
        last_index: int,
    ) -> int | None:
        for index in range(first_index, last_index + 1):
            if values[index] < threshold:
                continue
            target_s = stations[index] + self._config.anchor_persistence_m
            if target_s > stations[last_index]:
                return None
            target_index = int(np.searchsorted(stations, target_s, side="left"))
            if np.all(values[index : target_index + 1] >= threshold):
                return index
        return None

    def _deduplicate_observations(
        self, observations: list[ManeuverObservation]
    ) -> list[ManeuverObservation]:
        if len(observations) < 2:
            return observations
        ordered = sorted(observations, key=lambda item: item.midpoint_route_s_m)
        result: list[ManeuverObservation] = []
        for observation in ordered:
            if (
                result
                and result[-1].direction == observation.direction
                and observation.midpoint_route_s_m - result[-1].midpoint_route_s_m
                <= self._config.maneuver_match_radius_m
            ):
                if observation.confidence > result[-1].confidence:
                    result[-1] = observation
                continue
            result.append(observation)
        return result
