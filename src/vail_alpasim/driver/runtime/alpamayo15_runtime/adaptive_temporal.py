# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Session-safe local-plan replay and measured temporal cadence control.

The model response has already been transformed into the rollout-local
coordinate frame by the stock driver service, so the bundle stores serialized
protobuf poses and only returns an unexpired suffix. It never re-anchors a
cached plan.
"""

from __future__ import annotations

import bisect
import itertools
import math
import threading
from dataclasses import dataclass

from alpasim_grpc.v0.common_pb2 import PoseAtTime, Trajectory


@dataclass(frozen=True)
class FrozenLocalPlan:
    """An immutable trajectory that is already expressed in the local frame."""

    created_time_us: int
    timestamps_us: tuple[int, ...]
    serialized_poses: tuple[bytes, ...]

    @classmethod
    def from_trajectory(
        cls,
        *,
        trajectory: Trajectory,
        created_time_us: int,
    ) -> FrozenLocalPlan:
        timestamps = tuple(int(pose.timestamp_us) for pose in trajectory.poses)
        if len(timestamps) < 2:
            raise ValueError("a cached plan requires at least two poses")
        if any(right <= left for left, right in itertools.pairwise(timestamps)):
            raise ValueError("cached plan timestamps must be strictly increasing")

        return cls(
            created_time_us=int(created_time_us),
            timestamps_us=timestamps,
            serialized_poses=tuple(
                pose.SerializeToString(deterministic=True) for pose in trajectory.poses
            ),
        )

    @property
    def end_time_us(self) -> int:
        return self.timestamps_us[-1]

    @property
    def horizon_us(self) -> int:
        return self.end_time_us - self.created_time_us

    def _first_unexpired_index(self, time_now_us: int) -> int:
        return bisect.bisect_left(self.timestamps_us, int(time_now_us))

    def covers(self, *, time_now_us: int, time_query_us: int) -> bool:
        """Whether an exact suffix can serve this Drive request."""
        now_us = int(time_now_us)
        query_us = max(now_us, int(time_query_us))
        if now_us < self.created_time_us:
            return False
        first = self._first_unexpired_index(now_us)
        if len(self.timestamps_us) - first < 2:
            return False
        return self.timestamps_us[first] <= query_us <= self.end_time_us

    def slice(self, *, time_now_us: int, time_query_us: int) -> Trajectory:
        """Restore the exact unexpired protobuf suffix without reprojection."""
        if not self.covers(
            time_now_us=time_now_us,
            time_query_us=time_query_us,
        ):
            raise ValueError("cached local plan does not cover the Drive query")

        first = self._first_unexpired_index(int(time_now_us))
        trajectory = Trajectory()
        for payload in self.serialized_poses[first:]:
            pose = PoseAtTime()
            pose.ParseFromString(payload)
            trajectory.poses.append(pose)
        return trajectory


@dataclass(frozen=True)
class CadenceDecision:
    """Decision for the next inference-to-inference simulation interval."""

    required_interval_ticks: int
    interval_ticks: int
    horizon_clamped: bool
    debt_s: float
    cache_hit_estimate_s: float


class DynamicCadenceController:
    """Keep aggregate Drive latency below a target using observed wall time.

    The first interval is derived from the first real inference.  Later
    inference calls add latency debt and cache hits repay it.  No negative
    credit is carried forward, so a long future inference cannot be hidden by
    an arbitrarily long sequence of old fast calls.
    """

    def __init__(
        self,
        *,
        target_response_s: float = 0.08,
        initial_cache_hit_s: float = 0.0,
        cache_hit_ewma_alpha: float = 0.2,
        minimum_interval_ticks: int = 1,
    ) -> None:
        if target_response_s <= 0:
            raise ValueError("target_response_s must be positive")
        if initial_cache_hit_s < 0:
            raise ValueError("initial_cache_hit_s cannot be negative")
        if not 0 < cache_hit_ewma_alpha <= 1:
            raise ValueError("cache_hit_ewma_alpha must be in (0, 1]")
        if minimum_interval_ticks < 1:
            raise ValueError("minimum_interval_ticks must be positive")

        self.target_response_s = float(target_response_s)
        self._cache_hit_estimate_s = float(initial_cache_hit_s)
        self._cache_hit_ewma_alpha = float(cache_hit_ewma_alpha)
        self._minimum_interval_ticks = int(minimum_interval_ticks)
        self._debt_s = 0.0
        self._lock = threading.Lock()

    @property
    def debt_s(self) -> float:
        with self._lock:
            return self._debt_s

    @property
    def cache_hit_estimate_s(self) -> float:
        with self._lock:
            return self._cache_hit_estimate_s

    def record_inference(
        self,
        *,
        response_wall_s: float,
        max_safe_interval_ticks: int,
    ) -> CadenceDecision:
        if response_wall_s < 0 or not math.isfinite(response_wall_s):
            raise ValueError("response_wall_s must be finite and non-negative")
        if max_safe_interval_ticks < 1:
            raise ValueError("max_safe_interval_ticks must be positive")

        with self._lock:
            self._debt_s = max(
                0.0,
                self._debt_s + float(response_wall_s) - self.target_response_s,
            )
            repayment_per_hit = self.target_response_s - self._cache_hit_estimate_s
            if self._debt_s == 0:
                required_hits = 0
            elif repayment_per_hit <= 0:
                # A cache hit at or above the target cannot repay latency debt.
                required_hits = max_safe_interval_ticks
            else:
                required_hits = math.ceil(self._debt_s / repayment_per_hit)

            required_interval = max(
                self._minimum_interval_ticks,
                required_hits + 1,
            )
            interval = min(required_interval, int(max_safe_interval_ticks))
            return CadenceDecision(
                required_interval_ticks=required_interval,
                interval_ticks=interval,
                horizon_clamped=interval < required_interval,
                debt_s=self._debt_s,
                cache_hit_estimate_s=self._cache_hit_estimate_s,
            )

    def record_cache_hit(self, *, response_wall_s: float) -> None:
        if response_wall_s < 0 or not math.isfinite(response_wall_s):
            raise ValueError("response_wall_s must be finite and non-negative")
        duration = float(response_wall_s)
        with self._lock:
            self._debt_s = max(
                0.0,
                self._debt_s + duration - self.target_response_s,
            )
            alpha = self._cache_hit_ewma_alpha
            self._cache_hit_estimate_s = (
                alpha * duration + (1.0 - alpha) * self._cache_hit_estimate_s
            )


class FixedCadenceController:
    """Replan every configured simulation interval, independent of wall time.

    A short trajectory can only shorten the interval, never extend it. Route
    changes and clock resets are handled by the service's cache invalidation.
    """

    def __init__(self, interval_ticks: int = 32) -> None:
        if interval_ticks < 1:
            raise ValueError("interval_ticks must be positive")
        self.interval_ticks = int(interval_ticks)
        self.debt_s = 0.0

    def record_inference(
        self, *, response_wall_s: float, max_safe_interval_ticks: int
    ) -> CadenceDecision:
        if not math.isfinite(response_wall_s) or response_wall_s < 0:
            raise ValueError("response_wall_s must be finite and non-negative")
        if max_safe_interval_ticks < 1:
            raise ValueError("max_safe_interval_ticks must be positive")
        interval = min(self.interval_ticks, max_safe_interval_ticks)
        return CadenceDecision(
            required_interval_ticks=self.interval_ticks,
            interval_ticks=interval,
            horizon_clamped=interval < self.interval_ticks,
            debt_s=0.0,
            cache_hit_estimate_s=0.0,
        )

    def record_cache_hit(self, *, response_wall_s: float) -> None:
        if not math.isfinite(response_wall_s) or response_wall_s < 0:
            raise ValueError("response_wall_s must be finite and non-negative")
