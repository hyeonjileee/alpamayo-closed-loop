# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Bundle-local driver service with adaptive plan replay and image prewarming."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import pickle
import queue
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from alpasim_driver.main import EgoDriverService
from alpasim_grpc.v0.common_pb2 import Empty
from alpasim_grpc.v0.egodriver_pb2 import (
    DriveRequest,
    DriveResponse,
    DriveSessionCloseRequest,
    DriveSessionRequest,
    RolloutCameraImage,
    RouteRequest,
)

from .adaptive_model import AdaptivePrequantizedW8AlpamayoModel
from .adaptive_temporal import FixedCadenceController, FrozenLocalPlan

LOGGER = logging.getLogger(__name__)
_METRICS_SENTINEL = object()


def _env_float(name: str, default: float) -> float:
    value = float(os.environ.get(name, str(default)))
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


class _AsyncMetricsWriter:
    """Keep diagnostic fsync latency off the Drive response path."""

    def __init__(self, path: Path) -> None:
        self.path = path.expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file_lock = threading.Lock()
        self._queue: queue.Queue[dict[str, Any] | object] = queue.Queue(maxsize=4096)
        self._thread = threading.Thread(
            target=self._worker_main,
            name="jm-adaptive-metrics",
            daemon=True,
        )
        self._thread.start()

    def write(self, record: dict[str, Any]) -> None:
        self._queue.put_nowait(record)

    def _write_record(self, record: dict[str, Any]) -> None:
        payload = {"timestamp_utc": datetime.now(UTC).isoformat(), **record}
        line = json.dumps(payload, sort_keys=True, default=str)
        with self._file_lock, self.path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def _worker_main(self) -> None:
        while True:
            record = self._queue.get()
            try:
                if record is _METRICS_SENTINEL:
                    return
                self._write_record(record)
            except Exception:  # pragma: no cover - best-effort diagnostics
                LOGGER.exception("Could not persist JM adaptive-cache metrics")
            finally:
                self._queue.task_done()

    def flush(self, *, timeout_s: float = 30.0) -> None:
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while self._queue.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.005)
        if self._queue.unfinished_tasks:
            raise RuntimeError("adaptive metrics writer did not flush")

    def close(self) -> None:
        self.flush()
        self._queue.put(_METRICS_SENTINEL)
        self._thread.join(timeout=30.0)
        if self._thread.is_alive():
            raise RuntimeError("adaptive metrics writer did not stop")


@dataclass
class _AdaptiveSession:
    session_uuid: str
    prewarm_epoch: int
    lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    plan: FrozenLocalPlan | None = None
    plan_generation: int = 0
    next_due_us: int | None = None
    hard_due_us: int | None = None
    cadence_k: int = 1
    cadence_required_k: int = 1
    cadence_horizon_clamped: bool = False
    last_drive_time_us: int | None = None
    command_value: int = 1
    pending_images: dict[int, dict[str, np.ndarray]] = field(default_factory=dict)
    submitted_image_groups: set[tuple[int, int]] = field(default_factory=set)
    drive_calls: int = 0
    inference_calls: int = 0
    temporal_hits: int = 0
    inference_wall_s: float = 0.0
    temporal_wall_s: float = 0.0


class AdaptiveCachingEgoDriverService(EgoDriverService):
    """Stock service on a miss, exact local-plan suffix on a cache hit."""

    def __init__(self, cfg: Any, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__(cfg=cfg, loop=loop)
        if not isinstance(self._model, AdaptivePrequantizedW8AlpamayoModel):
            raise TypeError(
                "AdaptiveCachingEgoDriverService requires "
                "AdaptivePrequantizedW8AlpamayoModel"
            )
        # PredictionInput has no session UUID. Keep batches at one and install
        # the matching epoch around the stock worker's input preparation.
        self._max_batch_size = 1
        self._adaptive_model = self._model
        self._prewarmer = self._adaptive_model.adaptive_prewarmer
        self._adaptive_states: dict[str, _AdaptiveSession] = {}
        self._adaptive_states_guard = threading.RLock()
        self._global_inference_lock = asyncio.Lock()
        self._target_drive_s = _env_float("JM_ADAPTIVE_TARGET_DRIVE_S", 0.08)
        self._configured_max_k = int(os.environ.get("JM_FIXED_CACHE_TICKS", "32"))
        self._plan_tail_ticks = int(os.environ.get("JM_ADAPTIVE_PLAN_TAIL_TICKS", "7"))
        if self._target_drive_s <= 0:
            raise ValueError("JM_ADAPTIVE_TARGET_DRIVE_S must be positive")
        if self._configured_max_k < 1:
            raise ValueError("JM_FIXED_CACHE_TICKS must be positive")
        if self._plan_tail_ticks < 0:
            raise ValueError("JM_ADAPTIVE_PLAN_TAIL_TICKS cannot be negative")
        self._tick_us = round(1_000_000 / self._model.output_frequency_hz)
        subsample_factor = int(self._cfg.inference.subsample_factor)
        if subsample_factor != 1:
            raise ValueError(
                "JM adaptive image prewarm currently requires subsample_factor=1"
            )
        self._frame_step_us = self._tick_us
        self._cadence = FixedCadenceController(self._configured_max_k)

        metrics_value = os.environ.get("JM_ADAPTIVE_METRICS_PATH")
        self._adaptive_metrics = (
            _AsyncMetricsWriter(Path(metrics_value)) if metrics_value else None
        )

    def _emit(self, record: dict[str, Any]) -> None:
        if self._adaptive_metrics is None:
            return
        try:
            self._adaptive_metrics.write(record)
        except Exception:  # pragma: no cover - diagnostics must not break driving
            LOGGER.exception("Could not write JM adaptive-cache metrics")

    def _state_from_worker(self, session_uuid: str) -> _AdaptiveSession:
        with self._adaptive_states_guard:
            state = self._adaptive_states.get(session_uuid)
        if state is None:
            raise RuntimeError(f"adaptive session disappeared: {session_uuid}")
        return state

    def _run_batch(self, batch: list[Any]) -> list[Any]:
        if len(batch) != 1:
            raise RuntimeError("adaptive JM image caches require max_batch_size=1")
        state = self._state_from_worker(batch[0].session_id)
        with self._adaptive_model.prediction_session(
            batch[0].session_id,
            state.prewarm_epoch,
        ):
            return super()._run_batch(batch)

    async def start_session(self, request: DriveSessionRequest, context: Any) -> Any:
        response = await super().start_session(request, context)
        epoch = self._prewarmer.start_session(request.session_uuid)
        with self._adaptive_states_guard:
            base_session = self._sessions[request.session_uuid]
            self._adaptive_states[request.session_uuid] = _AdaptiveSession(
                session_uuid=request.session_uuid,
                prewarm_epoch=epoch,
                command_value=int(base_session.current_command),
            )
        return response

    async def close_session(
        self,
        request: DriveSessionCloseRequest,
        context: Any,
    ) -> Empty:
        with self._adaptive_states_guard:
            state = self._adaptive_states.get(request.session_uuid)
        if state is not None:
            async with state.lock:
                # Finish the bounded queue before snapshotting counters. This
                # is outside Drive and makes submitted=completed+discarded an
                # auditable session invariant, including multi-scene runs.
                idle = await asyncio.to_thread(
                    self._prewarmer.wait_idle,
                    timeout_s=30.0,
                )
                if not idle:
                    raise RuntimeError("image prewarm queue did not drain on close")
                prewarm = self._prewarmer.session_metrics(request.session_uuid)
                self._emit(
                    {
                        "event": "session_summary",
                        "session_uuid": request.session_uuid,
                        "drive_calls": state.drive_calls,
                        "inference_calls": state.inference_calls,
                        "temporal_hits": state.temporal_hits,
                        "inference_wall_s": round(state.inference_wall_s, 6),
                        "temporal_wall_s": round(state.temporal_wall_s, 6),
                        "cpu_embedding_runtime": (
                            self._adaptive_model.cpu_embedding_runtime_summary
                        ),
                        **prewarm,
                    }
                )
                self._prewarmer.close_session(request.session_uuid)
                with self._adaptive_states_guard:
                    self._adaptive_states.pop(request.session_uuid, None)
                if self._adaptive_metrics is not None:
                    # CloseSession is outside the latency-sensitive Drive path.
                    # Make the summary durable before the evaluator inspects it.
                    await asyncio.to_thread(self._adaptive_metrics.flush)
        return await super().close_session(request, context)

    def _invalidate_locked(self, state: _AdaptiveSession, *, reason: str) -> None:
        state.plan = None
        state.next_due_us = None
        state.hard_due_us = None
        state.pending_images.clear()
        state.submitted_image_groups.clear()
        state.plan_generation += 1
        state.prewarm_epoch = self._prewarmer.reset_session(state.session_uuid)
        LOGGER.info(
            "JM adaptive session invalidated session=%s reason=%s generation=%d",
            state.session_uuid,
            reason,
            state.plan_generation,
        )

    async def submit_route(self, request: RouteRequest, context: Any) -> Empty:
        with self._adaptive_states_guard:
            state = self._adaptive_states.get(request.session_uuid)
        if state is None:
            return await super().submit_route(request, context)
        async with state.lock:
            before = int(self._sessions[request.session_uuid].current_command)
            response = await super().submit_route(request, context)
            after = int(self._sessions[request.session_uuid].current_command)
            if after != before:
                state.command_value = after
                self._invalidate_locked(state, reason="command_change")
            return response

    async def submit_image_observation(
        self,
        request: RolloutCameraImage,
        context: Any,
    ) -> Empty:
        session = self._sessions[request.session_uuid]
        camera_id = request.camera_image.logical_id
        if camera_id not in session.desired_cameras_logical_ids:
            if camera_id not in session.available_cameras_logical_ids:
                raise ValueError(f"Camera {camera_id} not in available cameras")
            # PAI sends all six cameras even when the model consumes four.
            # Acknowledge declared unused sensors before decoding/prewarming.
            return Empty()

        response = await super().submit_image_observation(request, context)
        if not self._adaptive_model.adaptive_image_prewarm_enabled:
            return response

        with self._adaptive_states_guard:
            state = self._adaptive_states.get(request.session_uuid)
        session = self._sessions.get(request.session_uuid)
        if state is None or session is None:
            return response

        timestamp_us = int(request.camera_image.frame_end_us)
        camera_id = request.camera_image.logical_id
        frame_cache = session.frame_caches.get(camera_id)
        if frame_cache is None:
            return response
        latest = frame_cache.latest_frame_entries(1)[0]
        if int(latest.timestamp_us) != timestamp_us:
            # Out-of-order images remain correct via synchronous fallback.
            return response

        async with state.lock:
            if state.next_due_us is None:
                return response
            window_start_us = (
                state.next_due_us - (self._context_length - 1) * self._frame_step_us
            )
            if not window_start_us <= timestamp_us <= state.next_due_us:
                return response

            group = state.pending_images.setdefault(timestamp_us, {})
            group[camera_id] = latest.image
            expected_cameras = tuple(self._model.camera_ids)
            if not all(camera in group for camera in expected_cameras):
                return response

            marker = (state.plan_generation, timestamp_us)
            if marker in state.submitted_image_groups:
                return response
            frames = [
                (camera, timestamp_us, group[camera]) for camera in expected_cameras
            ]
            submitted = self._prewarmer.submit(
                state.session_uuid,
                state.prewarm_epoch,
                frames,
                generation=state.plan_generation,
                priority=10,
            )
            if submitted:
                state.submitted_image_groups.add(marker)
            state.pending_images.pop(timestamp_us, None)
            for stale_timestamp in tuple(state.pending_images):
                if stale_timestamp < window_start_us:
                    state.pending_images.pop(stale_timestamp, None)
        return response

    @staticmethod
    def _trajectory_is_finite(response: DriveResponse) -> bool:
        if len(response.trajectory.poses) < 2:
            return False
        for pose_at_time in response.trajectory.poses:
            pose = pose_at_time.pose
            values = (
                pose.vec.x,
                pose.vec.y,
                pose.vec.z,
                pose.quat.w,
                pose.quat.x,
                pose.quat.y,
                pose.quat.z,
            )
            if not all(math.isfinite(float(value)) for value in values):
                return False
        return True

    def _max_safe_k(
        self,
        *,
        plan: FrozenLocalPlan,
        time_now_us: int,
        time_query_us: int,
    ) -> int:
        query_lead_us = max(0, int(time_query_us) - int(time_now_us))
        query_lead_ticks = math.ceil(query_lead_us / self._tick_us)
        available_ticks = (
            (plan.end_time_us - int(time_now_us)) // self._tick_us
            - query_lead_ticks
            - self._plan_tail_ticks
        )
        return max(1, min(self._configured_max_k, int(available_ticks)))

    def _cache_response(
        self,
        *,
        state: _AdaptiveSession,
        request: DriveRequest,
        source: str,
    ) -> DriveResponse:
        if state.plan is None:
            raise RuntimeError("cache response requested without a local plan")
        trajectory = state.plan.slice(
            time_now_us=int(request.time_now_us),
            time_query_us=max(int(request.time_now_us), int(request.time_query_us)),
        )
        debug = {
            "jm_adaptive_cache": {
                "source": source,
                "plan_generation": state.plan_generation,
                "cadence_k": state.cadence_k,
                "next_due_us": state.next_due_us,
                "hard_due_us": state.hard_due_us,
                "trajectory_points": len(trajectory.poses),
            }
        }
        return DriveResponse(
            trajectory=trajectory,
            debug_info=DriveResponse.DebugInfo(
                unstructured_debug_info=pickle.dumps(debug)
            ),
        )

    def _plan_reusable(
        self,
        *,
        state: _AdaptiveSession,
        request: DriveRequest,
    ) -> bool:
        now_us = int(request.time_now_us)
        query_us = max(now_us, int(request.time_query_us))
        return (
            state.plan is not None
            and state.next_due_us is not None
            and now_us < state.next_due_us
            and state.plan.covers(time_now_us=now_us, time_query_us=query_us)
        )

    def _record_drive(
        self,
        *,
        state: _AdaptiveSession,
        request: DriveRequest,
        source: str,
        duration_s: float,
        lock_wait_s: float,
    ) -> None:
        prewarm = self._prewarmer.session_metrics(state.session_uuid)
        self._emit(
            {
                "event": "drive",
                "session_uuid": state.session_uuid,
                "sim_time_us": int(request.time_now_us),
                "query_time_us": int(request.time_query_us),
                "source": source,
                "duration_s": round(duration_s, 9),
                "global_lock_wait_s": round(lock_wait_s, 9),
                "plan_generation": state.plan_generation,
                "cadence_k": state.cadence_k,
                "cadence_required_k": state.cadence_required_k,
                "cadence_mode": "fixed",
                "cadence_horizon_clamped": state.cadence_horizon_clamped,
                "next_due_us": state.next_due_us,
                "hard_due_us": state.hard_due_us,
                "global_latency_debt_s": round(self._cadence.debt_s, 9),
                "prewarm_cache": prewarm,
            }
        )

    async def _serve_temporal_hit(
        self,
        *,
        state: _AdaptiveSession,
        request: DriveRequest,
        source: str,
        drive_started: float,
        lock_wait_s: float,
    ) -> DriveResponse:
        response = self._cache_response(state=state, request=request, source=source)
        duration_s = time.perf_counter() - drive_started
        state.temporal_hits += 1
        state.temporal_wall_s += duration_s
        self._cadence.record_cache_hit(response_wall_s=duration_s)
        self._record_drive(
            state=state,
            request=request,
            source=source,
            duration_s=duration_s,
            lock_wait_s=lock_wait_s,
        )
        return response

    async def drive(self, request: DriveRequest, context: Any) -> DriveResponse:
        drive_started = time.perf_counter()
        with self._adaptive_states_guard:
            state = self._adaptive_states.get(request.session_uuid)
        if state is None:
            return await super().drive(request, context)

        async with state.lock:
            now_us = int(request.time_now_us)
            if (
                state.last_drive_time_us is not None
                and now_us < state.last_drive_time_us
            ):
                self._invalidate_locked(state, reason="clock_rewind")
            state.last_drive_time_us = now_us
            state.drive_calls += 1
            if self._plan_reusable(state=state, request=request):
                return await self._serve_temporal_hit(
                    state=state,
                    request=request,
                    source="temporal_cache",
                    drive_started=drive_started,
                    lock_wait_s=0.0,
                )
            # A due fixed-cadence request waits for the shared model. Never
            # extend the cached plan to hide another session's GPU work.

        lock_wait_started = time.perf_counter()
        async with self._global_inference_lock:
            lock_wait_s = time.perf_counter() - lock_wait_started
            # A duplicate same-session request may have waited for a freshly
            # installed plan. Recheck atomically before enqueuing model work.
            async with state.lock:
                if self._plan_reusable(state=state, request=request):
                    return await self._serve_temporal_hit(
                        state=state,
                        request=request,
                        source="temporal_cache_after_wait",
                        drive_started=drive_started,
                        lock_wait_s=lock_wait_s,
                    )

                response = await super().drive(request, context)
                duration_s = time.perf_counter() - drive_started
                source = "inference"

                if self._trajectory_is_finite(response):
                    state.inference_calls += 1
                    state.inference_wall_s += duration_s
                    try:
                        plan = FrozenLocalPlan.from_trajectory(
                            trajectory=response.trajectory,
                            created_time_us=now_us,
                        )
                    except ValueError:
                        LOGGER.exception("JM inference produced an uncacheable plan")
                        plan = None
                    if plan is not None:
                        max_safe_k = self._max_safe_k(
                            plan=plan,
                            time_now_us=now_us,
                            time_query_us=int(request.time_query_us),
                        )
                        decision = self._cadence.record_inference(
                            response_wall_s=duration_s,
                            max_safe_interval_ticks=max_safe_k,
                        )
                        state.plan = plan
                        state.plan_generation += 1
                        state.cadence_k = decision.interval_ticks
                        state.cadence_required_k = decision.required_interval_ticks
                        state.cadence_horizon_clamped = decision.horizon_clamped
                        state.next_due_us = (
                            now_us + decision.interval_ticks * self._tick_us
                        )
                        state.hard_due_us = now_us + max_safe_k * self._tick_us
                        state.pending_images.clear()
                        state.submitted_image_groups.clear()
                        self._prewarmer.set_generation(
                            state.session_uuid,
                            state.prewarm_epoch,
                            state.plan_generation,
                        )
                        if decision.horizon_clamped:
                            LOGGER.warning(
                                "JM cadence requires K=%d but plan safety clamps K=%d",
                                decision.required_interval_ticks,
                                decision.interval_ticks,
                            )
                else:
                    source = "inference_empty"
                    state.plan = None
                    state.next_due_us = None
                    state.hard_due_us = None

                self._record_drive(
                    state=state,
                    request=request,
                    source=source,
                    duration_s=duration_s,
                    lock_wait_s=lock_wait_s,
                )
                return response

    async def stop_worker(self) -> None:
        await super().stop_worker()
        await asyncio.to_thread(self._adaptive_model.close_adaptive_workers)
        if self._adaptive_metrics is not None:
            await asyncio.to_thread(self._adaptive_metrics.close)
