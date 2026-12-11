# SPDX-License-Identifier: Apache-2.0

"""Polyline and planar-pose operations used by route navigation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .types import Pose2D, ResampledPolyline


def wrap_angle(angle_rad: float | np.ndarray) -> float | np.ndarray:
    return (angle_rad + np.pi) % (2.0 * np.pi) - np.pi


def finite_prefix_xy(waypoints: np.ndarray) -> np.ndarray:
    """Return the contiguous finite XY prefix without bridging invalid gaps."""

    points = np.asarray(waypoints, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 2:
        raise ValueError(f"route must have shape (N, >=2), got {points.shape}")
    xy = points[:, :2]
    finite = np.isfinite(xy).all(axis=1)
    if len(finite) == 0 or not finite[0]:
        return np.empty((0, 2), dtype=np.float64)
    invalid = np.flatnonzero(~finite)
    end = int(invalid[0]) if len(invalid) else len(xy)
    return xy[:end].copy()


def remove_consecutive_duplicates(
    points_xy: np.ndarray, epsilon_m: float
) -> np.ndarray:
    points = np.asarray(points_xy, dtype=np.float64)
    if len(points) < 2:
        return points.copy()
    kept = [points[0]]
    for point in points[1:]:
        if np.linalg.norm(point - kept[-1]) >= epsilon_m:
            kept.append(point)
    return np.asarray(kept, dtype=np.float64)


def transform_rig_to_tracking(points_xy_rig: np.ndarray, pose: Pose2D) -> np.ndarray:
    points = np.asarray(points_xy_rig, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 2:
        raise ValueError(f"route must have shape (N, >=2), got {points.shape}")
    points = points[:, :2]
    c = math.cos(pose.yaw_rad)
    s = math.sin(pose.yaw_rad)
    rotation = np.array([[c, -s], [s, c]], dtype=np.float64)
    return points @ rotation.T + pose.xy


def polyline_stations(points_xy: np.ndarray) -> np.ndarray:
    points = np.asarray(points_xy, dtype=np.float64)
    if len(points) == 0:
        return np.empty(0, dtype=np.float64)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return np.concatenate([np.zeros(1, dtype=np.float64), np.cumsum(lengths)])


def interpolate_polyline(
    points_xy: np.ndarray, stations_m: np.ndarray, query_m: float | np.ndarray
) -> np.ndarray:
    query = np.asarray(query_m, dtype=np.float64)
    x = np.interp(query, stations_m, points_xy[:, 0])
    y = np.interp(query, stations_m, points_xy[:, 1])
    return np.stack([x, y], axis=-1)


def resample_polyline(
    points_xy: np.ndarray,
    *,
    interval_m: float,
    duplicate_epsilon_m: float,
    maximum_segment_length_m: float | None = None,
) -> ResampledPolyline | None:
    points = remove_consecutive_duplicates(points_xy, duplicate_epsilon_m)
    if len(points) < 2:
        return None
    native_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if maximum_segment_length_m is not None:
        gaps = np.flatnonzero(native_lengths > maximum_segment_length_m)
        if len(gaps):
            points = points[: int(gaps[0]) + 1]
            if len(points) < 2:
                return None
            native_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    stations = np.concatenate([np.zeros(1), np.cumsum(native_lengths)])
    total = float(stations[-1])
    if total < interval_m:
        return None
    query = np.arange(0.0, total, interval_m, dtype=np.float64)
    if len(query) == 0 or total - query[-1] > interval_m * 0.25:
        query = np.append(query, total)
    else:
        query[-1] = total
    resampled = interpolate_polyline(points, stations, query)
    return ResampledPolyline(
        points_xy=resampled,
        stations_m=query,
        native_spacing_m=float(np.median(native_lengths)),
    )


def tangent_headings(polyline: ResampledPolyline, half_window_m: float) -> np.ndarray:
    stations = polyline.stations_m
    total = float(stations[-1])
    before = np.maximum(0.0, stations - half_window_m)
    after = np.minimum(total, stations + half_window_m)
    p0 = interpolate_polyline(polyline.points_xy, stations, before)
    p1 = interpolate_polyline(polyline.points_xy, stations, after)
    delta = p1 - p0
    headings = np.arctan2(delta[:, 1], delta[:, 0])
    return np.unwrap(headings)


@dataclass(frozen=True)
class PolylineProjection:
    point_xy: np.ndarray
    segment_index: int
    station_m: float
    lateral_distance_m: float
    segment_fraction: float


def project_point_to_polyline(
    point_xy: np.ndarray,
    points_xy: np.ndarray,
    stations_m: np.ndarray | None = None,
) -> PolylineProjection | None:
    points = np.asarray(points_xy, dtype=np.float64)
    if len(points) < 2:
        return None
    point = np.asarray(point_xy, dtype=np.float64)
    starts = points[:-1]
    segments = points[1:] - starts
    lengths_sq = np.einsum("ij,ij->i", segments, segments)
    valid = lengths_sq > 1.0e-12
    if not valid.any():
        return None
    fractions = np.zeros(len(segments), dtype=np.float64)
    fractions[valid] = (
        np.einsum("ij,ij->i", point - starts, segments)[valid] / lengths_sq[valid]
    )
    fractions = np.clip(fractions, 0.0, 1.0)
    projected = starts + fractions[:, None] * segments
    residuals = np.linalg.norm(projected - point, axis=1)
    residuals[~valid] = np.inf
    index = int(np.argmin(residuals))
    if stations_m is None:
        stations = polyline_stations(points)
    else:
        stations = np.asarray(stations_m, dtype=np.float64)
    station = float(
        stations[index] + fractions[index] * (stations[index + 1] - stations[index])
    )
    return PolylineProjection(
        point_xy=projected[index].copy(),
        segment_index=index,
        station_m=station,
        lateral_distance_m=float(residuals[index]),
        segment_fraction=float(fractions[index]),
    )
