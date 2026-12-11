# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Session-isolated asynchronous CPU image preparation for JM Alpamayo.

The cache stores Qwen image-processor outputs (``pixel_values`` and
``image_grid_thw``), not GPU vision features.  A single bounded background
worker prepares complete four-camera timestamp groups while temporal-plan
hits continue without waiting.  A due inference synchronously fills any
missing images, so prewarming is an optimization and never a correctness
requirement.
"""

from __future__ import annotations

import itertools
import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ImageIdentity:
    camera_id: str
    timestamp_us: int
    data_pointer: int
    shape: tuple[int, ...]
    strides: tuple[int, ...]

    @classmethod
    def from_frame(
        cls,
        camera_id: str,
        timestamp_us: int,
        image: np.ndarray,
    ) -> ImageIdentity:
        return cls(
            camera_id=str(camera_id),
            timestamp_us=int(timestamp_us),
            data_pointer=int(image.__array_interface__["data"][0]),
            shape=tuple(int(value) for value in image.shape),
            strides=tuple(int(value) for value in image.strides),
        )


@dataclass
class _PreparedImage:
    pixel_values: torch.Tensor
    grid_thw: torch.Tensor


@dataclass
class ImageCacheResult:
    tokenized_data: dict[str, Any]
    stages_ms: dict[str, float]
    cache: dict[str, Any]


class SessionCpuImageCache:
    """CPU Qwen image cache owned by exactly one rollout-session epoch."""

    def __init__(
        self,
        *,
        processor: Any,
        message_builder: Callable[[torch.Tensor], Any],
        max_frames_per_camera: int = 4,
        processor_lock: threading.Lock | None = None,
    ) -> None:
        if max_frames_per_camera < 1:
            raise ValueError("max_frames_per_camera must be positive")
        self._processor = processor
        self._message_builder = message_builder
        self._max_frames_per_camera = int(max_frames_per_camera)
        self._processor_lock = processor_lock or threading.Lock()
        self._lock = threading.RLock()
        self._frames: dict[ImageIdentity, _PreparedImage] = {}
        self._static_tokenized_data: dict[str, Any] | None = None
        self._template_grid_thw: torch.Tensor | None = None
        self._reset_token = 0
        self._cumulative_hits = 0
        self._cumulative_misses = 0
        self._prewarmed_images = 0
        self._synchronous_images = 0

    @staticmethod
    def _elapsed_ms(started: float) -> float:
        return round((time.perf_counter() - started) * 1_000.0, 3)

    @staticmethod
    def _to_chw(image: np.ndarray) -> torch.Tensor:
        if image.ndim != 3:
            raise ValueError(f"expected an HWC image, got shape={image.shape}")
        return torch.from_numpy(image).permute(2, 0, 1).contiguous()

    @staticmethod
    def _split_image_output(image_output: Any) -> list[_PreparedImage]:
        pixel_values = image_output["pixel_values"]
        grid_thw = image_output["image_grid_thw"]
        split_sizes = [int(grid.prod().item()) for grid in grid_thw]
        chunks = torch.split(pixel_values, split_sizes, dim=0)
        if len(chunks) != len(grid_thw):
            raise RuntimeError("image processor returned inconsistent patch grids")
        return [
            # Split returns views into the whole processor batch. Clone each
            # retained chunk so pruning one frame can actually release storage.
            _PreparedImage(pixel_values=chunk.clone(), grid_thw=grid.clone())
            for chunk, grid in zip(chunks, grid_thw, strict=True)
        ]

    @staticmethod
    def _identities(
        frames: list[tuple[str, int, np.ndarray]],
    ) -> list[ImageIdentity]:
        if not frames:
            raise ValueError("image preparation requires at least one frame")
        identities = [
            ImageIdentity.from_frame(camera_id, timestamp_us, image)
            for camera_id, timestamp_us, image in frames
        ]
        if len(set(identities)) != len(identities):
            raise ValueError("image preparation contains duplicate frame identities")
        return identities

    def reset(self) -> None:
        """Invalidate all prepared data while preserving the processor object."""
        with self._lock:
            self._reset_token += 1
            self._frames.clear()
            self._static_tokenized_data = None
            self._template_grid_thw = None

    def _prune_locked(self) -> None:
        cameras = {identity.camera_id for identity in self._frames}
        keep: set[ImageIdentity] = set()
        for camera_id in cameras:
            candidates = sorted(
                (
                    identity
                    for identity in self._frames
                    if identity.camera_id == camera_id
                ),
                key=lambda identity: identity.timestamp_us,
                reverse=True,
            )
            keep.update(candidates[: self._max_frames_per_camera])
        self._frames = {
            identity: value
            for identity, value in self._frames.items()
            if identity in keep
        }

    def _process_missing(
        self,
        *,
        identities: list[ImageIdentity],
        frames: list[tuple[str, int, np.ndarray]],
        prewarm: bool,
    ) -> int:
        """Process still-missing frames with a reset-safe atomic install."""
        with self._processor_lock:
            with self._lock:
                reset_token = self._reset_token
                missing_indices = [
                    index
                    for index, identity in enumerate(identities)
                    if identity not in self._frames
                ]
            if not missing_indices:
                return 0

            tensors = [self._to_chw(frames[index][2]) for index in missing_indices]
            image_output = self._processor.image_processor(
                images=tensors,
                return_tensors="pt",
            )
            prepared = self._split_image_output(image_output)
            if len(prepared) != len(missing_indices):
                raise RuntimeError("image processor returned the wrong image count")

            with self._lock:
                if reset_token != self._reset_token:
                    return 0
                installed = 0
                for index, value in zip(missing_indices, prepared, strict=True):
                    identity = identities[index]
                    if identity not in self._frames:
                        self._frames[identity] = value
                        installed += 1
                if prewarm:
                    self._prewarmed_images += installed
                else:
                    self._synchronous_images += installed
                self._prune_locked()
                return installed

    def prewarm(self, frames: list[tuple[str, int, np.ndarray]]) -> int:
        """Prepare a timestamp group without building the full prompt."""
        identities = self._identities(frames)
        return self._process_missing(
            identities=identities,
            frames=frames,
            prewarm=True,
        )

    def _full_prepare(
        self,
        *,
        identities: list[ImageIdentity],
        frames: list[tuple[str, int, np.ndarray]],
    ) -> tuple[dict[str, Any], dict[str, float]]:
        stages: dict[str, float] = {}
        with self._lock:
            reset_token = self._reset_token
        with self._processor_lock:
            started = time.perf_counter()
            stacked = torch.stack(
                [self._to_chw(image) for _camera_id, _timestamp, image in frames]
            )
            stages["input_image_stack_wall"] = self._elapsed_ms(started)

            started = time.perf_counter()
            messages = self._message_builder(stacked)
            stages["input_prompt_build_wall"] = self._elapsed_ms(started)

            started = time.perf_counter()
            tokenized_data = self._processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,
                continue_final_message=True,
                return_dict=True,
                return_tensors="pt",
            )
            stages["input_image_processor_tokenize_wall"] = self._elapsed_ms(started)
            prepared = self._split_image_output(tokenized_data)
            if len(prepared) != len(identities):
                raise RuntimeError("full prompt image count does not match timeline")

            with self._lock:
                if reset_token != self._reset_token:
                    raise RuntimeError("image cache reset during full preparation")
                self._frames.update(zip(identities, prepared, strict=True))
                self._template_grid_thw = tokenized_data["image_grid_thw"].clone()
                self._static_tokenized_data = {
                    key: value
                    for key, value in tokenized_data.items()
                    if key not in {"pixel_values", "image_grid_thw"}
                }
                self._synchronous_images += len(identities)
                self._prune_locked()
            return dict(tokenized_data), stages

    def prepare(self, frames: list[tuple[str, int, np.ndarray]]) -> ImageCacheResult:
        """Assemble one exact camera-major timeline, filling misses safely."""
        total_started = time.perf_counter()
        identities = self._identities(frames)
        lookup_started = time.perf_counter()
        with self._lock:
            has_template = (
                self._static_tokenized_data is not None
                and self._template_grid_thw is not None
            )
            initial_hits = sum(identity in self._frames for identity in identities)
        stages = {"input_cache_lookup_wall": self._elapsed_ms(lookup_started)}

        if not has_template:
            tokenized_data, full_stages = self._full_prepare(
                identities=identities,
                frames=frames,
            )
            stages.update(full_stages)
            hits = 0
            misses = len(identities)
        else:
            hits = initial_hits
            misses = len(identities) - hits
            incremental_started = time.perf_counter()
            if misses:
                self._process_missing(
                    identities=identities,
                    frames=frames,
                    prewarm=False,
                )
            stages["input_image_processor_incremental_wall"] = self._elapsed_ms(
                incremental_started
            )

            assemble_started = time.perf_counter()
            with self._lock:
                try:
                    current = [self._frames[identity] for identity in identities]
                except KeyError as exc:
                    raise RuntimeError(
                        "image cache reset while assembling a due inference"
                    ) from exc
                current_grid = torch.stack([entry.grid_thw for entry in current])
                template_grid = self._template_grid_thw
                static = self._static_tokenized_data
            if (
                template_grid is None
                or static is None
                or not torch.equal(current_grid, template_grid)
            ):
                tokenized_data, full_stages = self._full_prepare(
                    identities=identities,
                    frames=frames,
                )
                stages.update(full_stages)
                hits = 0
                misses = len(identities)
            else:
                tokenized_data = {
                    **static,
                    "pixel_values": torch.cat(
                        [entry.pixel_values for entry in current], dim=0
                    ),
                    "image_grid_thw": current_grid,
                }
            stages["input_cache_assemble_wall"] = self._elapsed_ms(assemble_started)

        with self._lock:
            self._cumulative_hits += hits
            self._cumulative_misses += misses
            # A synchronous fallback may temporarily leave older entries. Keep
            # exactly the active window after a due inference.
            self._frames = {
                identity: self._frames[identity]
                for identity in identities
                if identity in self._frames
            }
            cache_bytes = sum(
                value.pixel_values.numel() * value.pixel_values.element_size()
                + value.grid_thw.numel() * value.grid_thw.element_size()
                for value in self._frames.values()
            )
            entries = len(self._frames)
        stages["input_cached_prepare_wall"] = self._elapsed_ms(total_started)
        return ImageCacheResult(
            tokenized_data=tokenized_data,
            stages_ms=stages,
            cache={
                "enabled": True,
                "hits": hits,
                "misses": misses,
                "entries": entries,
                "hit_ratio": round(hits / len(identities), 4),
                "bytes": cache_bytes,
                "mib": round(cache_bytes / 1024**2, 3),
                "prewarmed_images_total": self._prewarmed_images,
                "synchronous_images_total": self._synchronous_images,
            },
        )

    def metrics(self) -> dict[str, int | float]:
        with self._lock:
            return {
                "cache_hits": self._cumulative_hits,
                "cache_misses": self._cumulative_misses,
                "prewarmed_images": self._prewarmed_images,
                "synchronous_images": self._synchronous_images,
                "entries": len(self._frames),
            }


@dataclass
class _SessionRecord:
    epoch: int
    generation: int
    cache: SessionCpuImageCache
    submitted: int = 0
    completed: int = 0
    discarded: int = 0
    queue_drops: int = 0
    last_prepare_hits: int = 0
    last_prepare_misses: int = 0


@dataclass(frozen=True)
class _PrewarmJob:
    session_id: str
    epoch: int
    generation: int
    frames: tuple[tuple[str, int, np.ndarray], ...] = field(repr=False)


class AsyncImagePrewarmer:
    """One bounded CPU worker serving independent per-session image caches."""

    def __init__(
        self,
        *,
        processor: Any,
        message_builder: Callable[[torch.Tensor], Any],
        max_frames_per_camera: int = 4,
        max_queue_groups: int = 32,
    ) -> None:
        if max_queue_groups < 1:
            raise ValueError("max_queue_groups must be positive")
        self._processor = processor
        self._message_builder = message_builder
        self._max_frames_per_camera = int(max_frames_per_camera)
        self._processor_lock = threading.Lock()
        self._lock = threading.RLock()
        self._foreground_condition = threading.Condition()
        self._foreground_waiters = 0
        self._records: dict[str, _SessionRecord] = {}
        self._next_epoch = itertools.count(1)
        self._sequence = itertools.count()
        self._queue: queue.PriorityQueue[tuple[int, int, _PrewarmJob | None]] = (
            queue.PriorityQueue(maxsize=max_queue_groups)
        )
        self._closed = False
        self._worker = threading.Thread(
            target=self._worker_main,
            name="jm-image-prewarm",
            daemon=True,
        )
        self._worker.start()

    def _new_cache(self) -> SessionCpuImageCache:
        return SessionCpuImageCache(
            processor=self._processor,
            message_builder=self._message_builder,
            max_frames_per_camera=self._max_frames_per_camera,
            processor_lock=self._processor_lock,
        )

    def start_session(self, session_id: str) -> int:
        with self._lock:
            if self._closed:
                raise RuntimeError("image prewarmer is closed")
            if session_id in self._records:
                raise ValueError(f"image prewarm session already exists: {session_id}")
            epoch = next(self._next_epoch)
            self._records[session_id] = _SessionRecord(
                epoch=epoch,
                generation=0,
                cache=self._new_cache(),
            )
            return epoch

    def close_session(self, session_id: str) -> None:
        with self._lock:
            self._records.pop(session_id, None)

    def reset_session(self, session_id: str) -> int:
        with self._lock:
            if session_id not in self._records:
                raise KeyError(f"unknown image prewarm session: {session_id}")
            old = self._records[session_id]
            epoch = next(self._next_epoch)
            self._records[session_id] = _SessionRecord(
                epoch=epoch,
                generation=0,
                cache=self._new_cache(),
                submitted=old.submitted,
                completed=old.completed,
                discarded=old.discarded,
                queue_drops=old.queue_drops,
            )
            return epoch

    def set_generation(self, session_id: str, epoch: int, generation: int) -> bool:
        with self._lock:
            record = self._records.get(session_id)
            if record is None or record.epoch != int(epoch):
                return False
            record.generation = int(generation)
            return True

    def submit(
        self,
        session_id: str,
        epoch: int,
        frames: list[tuple[str, int, np.ndarray]],
        *,
        generation: int | None = None,
        priority: int = 10,
    ) -> bool:
        # Validate and freeze only the small tuple structure. Ndarrays remain
        # the immutable objects owned by the stock FrameCache.
        SessionCpuImageCache._identities(frames)
        with self._lock:
            record = self._records.get(session_id)
            if self._closed or record is None or record.epoch != int(epoch):
                return False
            job_generation = (
                record.generation if generation is None else int(generation)
            )
            if job_generation != record.generation:
                return False
            job = _PrewarmJob(
                session_id=session_id,
                epoch=int(epoch),
                generation=job_generation,
                frames=tuple(frames),
            )
            item = (int(priority), next(self._sequence), job)
            try:
                self._queue.put_nowait(item)
            except queue.Full:
                record.queue_drops += 1
                return False
            record.submitted += 1
            return True

    def prepare(
        self,
        session_id: str,
        epoch: int,
        frames: list[tuple[str, int, np.ndarray]],
    ) -> ImageCacheResult:
        with self._lock:
            record = self._records.get(session_id)
            if record is None or record.epoch != int(epoch):
                raise KeyError(f"stale image prewarm epoch for session {session_id}")
            cache = record.cache
        # Once a due inference is waiting, let at most the currently running
        # background group finish. The worker yields before taking another
        # processor job, preventing a second session's backlog from adding an
        # unbounded foreground delay.
        with self._foreground_condition:
            self._foreground_waiters += 1
        try:
            result = cache.prepare(frames)
        finally:
            with self._foreground_condition:
                self._foreground_waiters -= 1
                self._foreground_condition.notify_all()
        with self._lock:
            current = self._records.get(session_id)
            if current is record and current.epoch == int(epoch):
                current.last_prepare_hits = int(result.cache["hits"])
                current.last_prepare_misses = int(result.cache["misses"])
        return result

    def session_metrics(self, session_id: str) -> dict[str, int | float]:
        with self._lock:
            record = self._records.get(session_id)
            if record is None:
                return {}
            manager = {
                "epoch": record.epoch,
                "generation": record.generation,
                "prewarm_submitted": record.submitted,
                "prewarm_completed": record.completed,
                "prewarm_discarded": record.discarded,
                "prewarm_queue_drops": record.queue_drops,
                "prewarm_queue_depth": self._queue.qsize(),
                "last_prepare_hits": record.last_prepare_hits,
                "last_prepare_misses": record.last_prepare_misses,
            }
            cache = record.cache
        return {**manager, **cache.metrics()}

    def wait_idle(self, *, timeout_s: float) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while time.monotonic() <= deadline:
            if self._queue.unfinished_tasks == 0:
                return True
            time.sleep(0.005)
        return self._queue.unfinished_tasks == 0

    def _worker_main(self) -> None:
        while True:
            _priority, _sequence, job = self._queue.get()
            try:
                if job is None:
                    return
                with self._lock:
                    record = self._records.get(job.session_id)
                    valid = (
                        record is not None
                        and record.epoch == job.epoch
                        and record.generation == job.generation
                    )
                    cache = record.cache if valid and record is not None else None
                    if record is not None and not valid:
                        record.discarded += 1
                if cache is None:
                    continue

                with self._foreground_condition:
                    while self._foreground_waiters > 0:
                        self._foreground_condition.wait()
                try:
                    cache.prewarm(list(job.frames))
                except Exception:
                    LOGGER.exception(
                        "JM image prewarm job failed session=%s epoch=%d generation=%d",
                        job.session_id,
                        job.epoch,
                        job.generation,
                    )
                    with self._lock:
                        current = self._records.get(job.session_id)
                        if current is not None:
                            current.discarded += 1
                    continue
                with self._lock:
                    current = self._records.get(job.session_id)
                    if (
                        current is not None
                        and current is record
                        and current.epoch == job.epoch
                        and current.generation == job.generation
                    ):
                        current.completed += 1
                    elif current is not None:
                        current.discarded += 1
            finally:
                self._queue.task_done()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        if not self._worker.is_alive():
            raise RuntimeError("image prewarm worker stopped unexpectedly")
        # The sentinel has the lowest priority so already accepted jobs drain.
        try:
            self._queue.put(
                (1_000_000, next(self._sequence), None),
                timeout=5.0,
            )
        except queue.Full as exc:
            raise RuntimeError("image prewarm queue did not accept shutdown") from exc
        self._worker.join(timeout=30.0)
        if self._worker.is_alive():
            raise RuntimeError("image prewarm worker did not stop")
