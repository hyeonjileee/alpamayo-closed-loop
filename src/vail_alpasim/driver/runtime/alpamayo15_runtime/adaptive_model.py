# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation
# Copyright (c) 2026 NVIDIA Corporation

"""Alpamayo 1.5 W8 model with session-selected CPU image caches."""

from __future__ import annotations

import contextvars
import logging
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
from alpasim_driver.models.alpamayo_base import (
    CAMERA_NAME_TO_INDEX,
    _format_trajs,
    _validate_ego_history_span,
    build_ego_history,
    so3_to_yaw_torch,
)
from alpasim_driver.models.base import ModelPrediction

from .adaptive_image_cache import AsyncImagePrewarmer, ImageCacheResult
from .model import PrequantizedW8AlpamayoModel, _update_runtime_report

LOGGER = logging.getLogger(__name__)

_ACTIVE_SESSION: contextvars.ContextVar[tuple[str, int] | None] = (
    contextvars.ContextVar("jm_bundle_adaptive_prediction_session", default=None)
)


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.lower() not in {"0", "false", "no", "off", ""}


class _ContextImageCache:
    """Resolve the cache belonging to the Drive job active in the worker."""

    def __init__(self, prewarmer: AsyncImagePrewarmer) -> None:
        self._prewarmer = prewarmer

    def prepare(self, frames: list[tuple[str, int, Any]]) -> ImageCacheResult:
        active = _ACTIVE_SESSION.get()
        if active is None:
            raise RuntimeError(
                "adaptive bundle prediction ran without a session/epoch context"
            )
        session_id, epoch = active
        return self._prewarmer.prepare(session_id, epoch, frames)


class AdaptivePrequantizedW8AlpamayoModel(PrequantizedW8AlpamayoModel):
    """Keep model math unchanged while caching CPU Qwen image preparation."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._adaptive_image_prewarm_enabled = _env_flag(
            "JM_ADAPTIVE_IMAGE_PREWARM",
            default=True,
        )
        self._adaptive_prewarmer = AsyncImagePrewarmer(
            processor=self._processor,
            # Alpamayo 1.5 requires an indexed-camera prompt, unlike R1.
            message_builder=self._create_cached_message,
            max_frames_per_camera=self.context_length,
            max_queue_groups=int(
                os.environ.get("JM_ADAPTIVE_PREWARM_QUEUE_GROUPS", "8")
            ),
        )
        self._context_image_cache = _ContextImageCache(self._adaptive_prewarmer)
        self._prediction_lock = threading.Lock()
        _update_runtime_report(
            adaptive_runtime={
                "dynamic_temporal_cache": False,
                "fixed_temporal_cache": True,
                "fixed_interval_ticks": int(
                    os.environ.get("JM_FIXED_CACHE_TICKS", "32")
                ),
                "cpu_image_prewarm": self._adaptive_image_prewarm_enabled,
                "image_cache_payload": ["pixel_values", "image_grid_thw"],
                "vision_feature_cache": False,
            }
        )

    def _create_cached_message(self, flattened_frames: torch.Tensor) -> list[Any]:
        """Reproduce the stock Alpamayo 1.5 indexed-camera prompt exactly."""
        sorted_camera_ids = sorted(
            self._camera_ids,
            key=lambda camera_id: CAMERA_NAME_TO_INDEX[camera_id],
        )
        camera_indices = torch.tensor(
            [CAMERA_NAME_TO_INDEX[camera_id] for camera_id in sorted_camera_ids]
        )
        return self._helper.create_message(
            flattened_frames,
            camera_indices,
            num_frames_per_camera=self.context_length,
        )

    @property
    def adaptive_prewarmer(self) -> AsyncImagePrewarmer:
        return self._adaptive_prewarmer

    @property
    def adaptive_image_prewarm_enabled(self) -> bool:
        return self._adaptive_image_prewarm_enabled

    @property
    def cpu_embedding_runtime_summary(self) -> dict[str, Any]:
        return self._cpu_offloaded_embedding.runtime_summary()

    @contextmanager
    def prediction_session(self, session_id: str, epoch: int) -> Iterator[None]:
        """Install session identity inside the stock inference worker thread."""
        token = _ACTIVE_SESSION.set((str(session_id), int(epoch)))
        try:
            yield
        finally:
            _ACTIVE_SESSION.reset(token)

    def close_adaptive_workers(self) -> None:
        self._adaptive_prewarmer.close()

    def _predict_with_cpu_image_cache(self, prediction_input: Any) -> ModelPrediction:
        """Run stock Alpamayo inference with cached CPU image-processor output."""
        self._validate_cameras(prediction_input.camera_images)
        camera_images = {
            camera_id: self._select_frames_at_target_rate(frames)
            for camera_id, frames in prediction_input.camera_images.items()
        }
        for camera_id in self._camera_ids:
            if len(camera_images[camera_id]) != self._context_length:
                LOGGER.warning(
                    "%s expects %d frames per camera, got %d for %s",
                    self.__class__.__name__,
                    self._context_length,
                    len(camera_images[camera_id]),
                    camera_id,
                )
                return ModelPrediction(
                    trajectory_xy=np.zeros((0, 2)),
                    headings=np.zeros(0),
                )

        latest_timestamp = max(
            max(timestamp_us for timestamp_us, _ in frames)
            for frames in camera_images.values()
        )
        _validate_ego_history_span(
            prediction_input.ego_pose_history,
            latest_camera_frame_us=latest_timestamp,
            num_history_steps=self.NUM_HISTORY_STEPS,
            history_time_step=self.HISTORY_TIME_STEP,
            model_name=self.__class__.__name__,
        )
        ego_history_xyz, ego_history_rot = build_ego_history(
            prediction_input.ego_pose_history,
            latest_timestamp,
            self.NUM_HISTORY_STEPS,
            self.HISTORY_TIME_STEP,
        )

        sorted_camera_ids = sorted(
            self._camera_ids,
            key=lambda camera_id: CAMERA_NAME_TO_INDEX[camera_id],
        )
        timeline = [
            (camera_id, int(timestamp_us), image)
            for camera_id in sorted_camera_ids
            for timestamp_us, image in camera_images[camera_id]
        ]
        cache_result = self._context_image_cache.prepare(timeline)
        model_inputs = {
            "tokenized_data": cache_result.tokenized_data,
            "ego_history_xyz": ego_history_xyz,
            "ego_history_rot": ego_history_rot,
        }
        model_inputs = self._helper.to_device(model_inputs, self._device)

        with torch.no_grad(), torch.autocast(str(self._device.type), dtype=self.DTYPE):
            pred_xyz, pred_rot, extra = self._run_inference(model_inputs)

        trajectory_xy = _format_trajs(pred_xyz)
        rot_first = pred_rot[0, 0, 0, :, :, :]
        headings = so3_to_yaw_torch(rot_first).detach().cpu().numpy()
        reasoning_text = None
        if "cot" in extra and len(extra["cot"]) > 0:
            reasoning_text = str(extra["cot"][0, 0])
            LOGGER.info(
                "%s Chain-of-Causation: %s",
                self.__class__.__name__,
                reasoning_text,
            )
        return ModelPrediction(
            trajectory_xy=trajectory_xy,
            headings=headings,
            reasoning_text=reasoning_text,
        )

    def predict(self, prediction_input: Any) -> ModelPrediction:
        # The service already serializes GPU work. This lock also protects
        # direct callers and the processor/template state in bundle tests.
        with self._prediction_lock:
            return self._predict_with_cpu_image_cache(prediction_input)
