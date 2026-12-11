# SPDX-License-Identifier: Apache-2.0

"""AlpaSim RPC adapter for the dependency-light route navigator.

The module intentionally imports neither ``alpasim_driver`` nor generated gRPC
types.  That keeps the registry and conversions CPU-testable, while the dynamic
class factory can wrap the stock, fixed-cadence, or adaptive service selected by
the launcher.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar, cast

import numpy as np

from ..prompt_context import bind_navigation_texts
from ..route_guard import RouteGuard
from ..types import NavigationDecision, Pose2D, RouteObservation

SemanticKey = tuple[str, str | None, int | None]


class SessionNavigatorLike(Protocol):
    """Narrow core contract consumed by the service boundary."""

    def submit_pose(self, pose: Pose2D) -> None: ...

    def submit_route(self, route: RouteObservation) -> None: ...

    def snapshot(self, timestamp_us: int) -> NavigationDecision: ...

    def reset(self) -> None: ...


NavigatorFactory = Callable[[], SessionNavigatorLike]


def pose2d_from_proto(pose_at_time: Any) -> Pose2D:
    """Convert AlpaSim's local-frame rig-est pose into the core 2-D type."""

    timestamp_us = int(pose_at_time.timestamp_us)
    pose = pose_at_time.pose
    x = float(pose.vec.x)
    y = float(pose.vec.y)
    quat = pose.quat
    w = float(quat.w)
    qx = float(quat.x)
    qy = float(quat.y)
    qz = float(quat.z)
    values = (x, y, w, qx, qy, qz)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("ego pose contains a non-finite position or quaternion")
    norm_sq = w * w + qx * qx + qy * qy + qz * qz
    if norm_sq <= 1e-12:
        raise ValueError("ego pose quaternion has zero norm")
    inverse_norm = 1.0 / math.sqrt(norm_sq)
    w *= inverse_norm
    qx *= inverse_norm
    qy *= inverse_norm
    qz *= inverse_norm
    yaw_rad = math.atan2(
        2.0 * (w * qz + qx * qy),
        1.0 - 2.0 * (qy * qy + qz * qz),
    )
    return Pose2D(timestamp_us=timestamp_us, x=x, y=y, yaw_rad=yaw_rad)


def route_observation_from_proto(route: Any) -> RouteObservation:
    """Convert an AlpaSim rig-frame Route into a timestamped observation."""

    points = np.asarray(
        [(float(waypoint.x), float(waypoint.y)) for waypoint in route.waypoints],
        dtype=np.float64,
    )
    if points.size == 0:
        points = np.empty((0, 2), dtype=np.float64)
    else:
        points = points.reshape(-1, 2)
    return RouteObservation(
        timestamp_us=int(route.timestamp_us),
        waypoints_in_rig=points,
    )


@dataclass
class _SessionRecord:
    navigator: SessionNavigatorLike
    maximum_pose_timestamps: int
    maximum_pending_routes: int
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    pose_timestamps: OrderedDict[int, None] = field(
        default_factory=OrderedDict,
        repr=False,
    )
    pending_routes: OrderedDict[int, RouteObservation] = field(
        default_factory=OrderedDict,
        repr=False,
    )
    submitted_route_timestamps: OrderedDict[int, None] = field(
        default_factory=OrderedDict,
        repr=False,
    )
    closed: bool = False

    @staticmethod
    def _trim(values: OrderedDict[Any, Any], maximum: int) -> None:
        while len(values) > maximum:
            values.popitem(last=False)

    def submit_pose(self, pose: Pose2D) -> None:
        with self.lock:
            self._ensure_open()
            timestamp_us = int(pose.timestamp_us)
            if timestamp_us not in self.pose_timestamps:
                self.navigator.submit_pose(pose)
                self.pose_timestamps[timestamp_us] = None
                self._trim(self.pose_timestamps, self.maximum_pose_timestamps)

            route = self.pending_routes.pop(timestamp_us, None)
            if route is not None:
                self._submit_joined_route(route)

    def submit_route(self, route: RouteObservation) -> None:
        with self.lock:
            self._ensure_open()
            timestamp_us = int(route.timestamp_us)
            if timestamp_us in self.submitted_route_timestamps:
                return
            if timestamp_us in self.pose_timestamps:
                self._submit_joined_route(route)
                return
            # Route and egomotion RPCs are separate and can arrive in either
            # order.  Do not transform a rig-frame route against a newer pose.
            self.pending_routes[timestamp_us] = route
            self.pending_routes.move_to_end(timestamp_us)
            self._trim(self.pending_routes, self.maximum_pending_routes)

    def _submit_joined_route(self, route: RouteObservation) -> None:
        timestamp_us = int(route.timestamp_us)
        if timestamp_us in self.submitted_route_timestamps:
            return
        self.navigator.submit_route(route)
        self.submitted_route_timestamps[timestamp_us] = None
        self._trim(self.submitted_route_timestamps, self.maximum_pending_routes)

    def snapshot(self, timestamp_us: int) -> NavigationDecision:
        with self.lock:
            self._ensure_open()
            return self.navigator.snapshot(int(timestamp_us))

    def close(self) -> None:
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.pose_timestamps.clear()
            self.pending_routes.clear()
            self.submitted_route_timestamps.clear()
            self.navigator.reset()

    def _ensure_open(self) -> None:
        if self.closed:
            raise RuntimeError("navigation session is closed")


class NavigationSessionRegistry:
    """Own one navigator and one timestamp joiner per AlpaSim session."""

    def __init__(
        self,
        navigator_factory: NavigatorFactory,
        *,
        maximum_pose_timestamps: int = 4096,
        maximum_pending_routes: int = 128,
    ) -> None:
        if maximum_pose_timestamps < 1:
            raise ValueError("maximum_pose_timestamps must be positive")
        if maximum_pending_routes < 1:
            raise ValueError("maximum_pending_routes must be positive")
        self._navigator_factory = navigator_factory
        self._maximum_pose_timestamps = int(maximum_pose_timestamps)
        self._maximum_pending_routes = int(maximum_pending_routes)
        self._records: dict[str, _SessionRecord] = {}
        self._lock = threading.RLock()

    def start(self, session_uuid: str) -> None:
        session_uuid = str(session_uuid)
        navigator = self._navigator_factory()
        with self._lock:
            if session_uuid in self._records:
                navigator.reset()
                raise KeyError(f"navigation session {session_uuid} already exists")
            self._records[session_uuid] = _SessionRecord(
                navigator=navigator,
                maximum_pose_timestamps=self._maximum_pose_timestamps,
                maximum_pending_routes=self._maximum_pending_routes,
            )

    def close(self, session_uuid: str, *, missing_ok: bool = False) -> None:
        session_uuid = str(session_uuid)
        with self._lock:
            record = self._records.pop(session_uuid, None)
        if record is None:
            if missing_ok:
                return
            raise KeyError(f"navigation session {session_uuid} does not exist")
        record.close()

    def submit_pose(self, session_uuid: str, pose: Pose2D) -> None:
        self._record(session_uuid).submit_pose(pose)

    def submit_route(self, session_uuid: str, route: RouteObservation) -> None:
        self._record(session_uuid).submit_route(route)

    def snapshot(self, session_uuid: str, timestamp_us: int) -> NavigationDecision:
        return self._record(session_uuid).snapshot(timestamp_us)

    def _record(self, session_uuid: str) -> _SessionRecord:
        session_uuid = str(session_uuid)
        with self._lock:
            record = self._records.get(session_uuid)
        if record is None:
            raise KeyError(f"navigation session {session_uuid} does not exist")
        return record


@dataclass(frozen=True)
class _InferencePrompt:
    timestamp_us: int
    semantic_key: SemanticKey


@dataclass(frozen=True)
class _PlanPromptBinding:
    plan: object
    semantic_key: SemanticKey


def _default_navigator_factory() -> SessionNavigatorLike:
    # Kept lazy so importing adapter utilities does not import the tracker until
    # the launcher actually starts a session.
    from ..engine import SessionNavigator

    return cast(SessionNavigatorLike, SessionNavigator())


class RouteNavigationServiceMixin:
    """Cooperative mixin for stock and adaptive AlpaSim driver services."""

    _route_nav_navigator_factory: NavigatorFactory = staticmethod(
        _default_navigator_factory
    )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.route_navigation = NavigationSessionRegistry(
            self._route_nav_navigator_factory
        )
        self._route_nav_prompt_lock = threading.RLock()
        self._route_nav_last_inference: dict[str, _InferencePrompt] = {}
        self._route_nav_plan_bindings: dict[str, _PlanPromptBinding] = {}
        # qsel 10-22 route guard (route_guard.py); JM_ROUTE_GUARD=off keeps the hybrid driver unchanged
        self.route_guard = RouteGuard()

    async def start_session(self, request: Any, context: Any) -> Any:
        session_uuid = str(request.session_uuid)
        self.route_navigation.start(session_uuid)
        if self.route_guard.active:
            self.route_guard.start(session_uuid)
        try:
            return await super().start_session(request, context)
        except BaseException:
            self.route_navigation.close(session_uuid, missing_ok=True)
            raise

    async def close_session(self, request: Any, context: Any) -> Any:
        session_uuid = str(request.session_uuid)
        try:
            return await super().close_session(request, context)
        finally:
            self.route_navigation.close(session_uuid, missing_ok=True)
            self.route_guard.close(session_uuid)
            with self._route_nav_prompt_lock:
                self._route_nav_last_inference.pop(session_uuid, None)
                self._route_nav_plan_bindings.pop(session_uuid, None)

    async def submit_egomotion_observation(
        self,
        request: Any,
        context: Any,
    ) -> Any:
        response = await super().submit_egomotion_observation(request, context)
        for pose_at_time in request.trajectory.poses:
            pose = pose2d_from_proto(pose_at_time)
            self.route_navigation.submit_pose(request.session_uuid, pose)
            if self.route_guard.active:
                self.route_guard.submit_pose(request.session_uuid, pose)
        return response

    async def submit_route(self, request: Any, context: Any) -> Any:
        response = await super().submit_route(request, context)
        route = route_observation_from_proto(request.route)
        self.route_navigation.submit_route(request.session_uuid, route)
        if self.route_guard.active:
            self.route_guard.submit_route(request.session_uuid, route)
        return response

    async def drive(self, request: Any, context: Any) -> Any:
        response = await super().drive(request, context)
        if not self.route_guard.active:
            return response
        try:
            return self.route_guard.apply(str(request.session_uuid), response, int(request.time_now_us))
        except Exception as exc:  # noqa: BLE001  never let the guard break a drive: send the plan unchanged
            self.route_guard._log({"event": "guard_error", "session_uuid": str(request.session_uuid),
                                   "t": int(request.time_now_us), "error": f"{type(exc).__name__}: {exc}"[:300]})
            return response

    def _run_batch(self, batch: Sequence[Any]) -> Any:
        decisions = tuple(
            self.route_navigation.snapshot(job.session_id, int(job.timestamp_us))
            for job in batch
        )
        texts = tuple(decision.nav_text for decision in decisions)
        with bind_navigation_texts(texts):
            result = super()._run_batch(batch)

        with self._route_nav_prompt_lock:
            for job, decision in zip(batch, decisions, strict=True):
                self._route_nav_last_inference[str(job.session_id)] = _InferencePrompt(
                    timestamp_us=int(job.timestamp_us),
                    semantic_key=decision.semantic_key,
                )
        return result

    def _plan_reusable(self, *, state: Any, request: Any) -> bool:
        """Invalidate adaptive plans only when prompt semantics change.

        Display-distance updates intentionally keep the cached trajectory.  A
        plan is bound to the semantic key actually used by the worker, rather
        than to a key sampled before the queued inference ran.
        """

        session_uuid = str(request.session_uuid)
        decision = self.route_navigation.snapshot(
            session_uuid,
            int(request.time_now_us),
        )
        plan = state.plan
        with self._route_nav_prompt_lock:
            binding = self._route_nav_plan_bindings.get(session_uuid)
            if plan is None:
                self._route_nav_plan_bindings.pop(session_uuid, None)
            elif binding is None or binding.plan is not plan:
                inference = self._route_nav_last_inference.get(session_uuid)
                semantic_key = (
                    decision.semantic_key
                    if inference is None
                    else inference.semantic_key
                )
                binding = _PlanPromptBinding(
                    plan=plan,
                    semantic_key=semantic_key,
                )
                self._route_nav_plan_bindings[session_uuid] = binding

            semantic_changed = (
                plan is not None
                and binding is not None
                and binding.semantic_key != decision.semantic_key
            )
            if semantic_changed:
                self._route_nav_plan_bindings.pop(session_uuid, None)

        if semantic_changed:
            self._invalidate_locked(
                state,
                reason=(
                    "navigation_semantic_change:"
                    f"{binding.semantic_key!r}->{decision.semantic_key!r}"
                ),
            )
        return super()._plan_reusable(state=state, request=request)


ServiceT = TypeVar("ServiceT", bound=type[Any])


def navigating_service_class(
    base_cls: ServiceT,
    *,
    navigator_factory: NavigatorFactory | None = None,
) -> ServiceT:
    """Return a launcher-friendly navigation-enabled service subclass."""

    if not isinstance(base_cls, type):
        raise TypeError("base_cls must be a class")
    factory = navigator_factory or _default_navigator_factory
    name = f"Navigating{base_cls.__name__}"
    namespace = {
        "__module__": __name__,
        "__doc__": f"Route-navigation wrapper for {base_cls.__qualname__}.",
        "_route_nav_navigator_factory": staticmethod(factory),
    }
    return cast(
        ServiceT,
        type(name, (RouteNavigationServiceMixin, base_cls), namespace),
    )


__all__ = [
    "NavigationSessionRegistry",
    "NavigatorFactory",
    "RouteNavigationServiceMixin",
    "SessionNavigatorLike",
    "navigating_service_class",
    "pose2d_from_proto",
    "route_observation_from_proto",
]
