# Copyright 2025 The Waymo Open Dataset Authors.
# Licensed under the Apache License, Version 2.0.
"""Waymo E2E Rater Feedback Score (vendored from the official WOD utility)."""

from __future__ import annotations

from typing import Iterable

import numpy as np

_TIMES = np.asarray([3, 5], dtype=np.int64)
_BASE_THRESHOLDS = np.asarray([1.0, 1.8], dtype=np.float64)


def _thresholds(initial_speed: np.ndarray, multipliers: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    lateral = _BASE_THRESHOLDS * multipliers[0]
    longitudinal = _BASE_THRESHOLDS * multipliers[1]
    scale = np.clip(0.5 + 0.5 * (initial_speed - 1.4) / (11.0 - 1.4), 0.5, 1.0)
    return scale[..., None] * lateral, scale[..., None] * longitudinal


def _pack(rows: list[list[np.ndarray]], labels: list[np.ndarray], waypoints: int = 20, trajectories: int = 3) -> tuple[np.ndarray, np.ndarray]:
    packed_rows, packed_labels = [], []
    for batch, batch_labels in zip(rows, labels):
        if not batch:
            raise ValueError("Every RFS batch needs at least one preference trajectory")
        chosen = list(batch[:trajectories])
        chosen_labels = list(np.asarray(batch_labels)[:trajectories])
        while len(chosen) < trajectories:
            chosen.append(chosen[-1])
            chosen_labels.append(chosen_labels[-1])
        adjusted = []
        for trajectory in chosen:
            value = np.asarray(trajectory, dtype=np.float32)[:, :2]
            if len(value) < waypoints:
                value = np.concatenate([value, np.repeat(value[-1:], waypoints - len(value), axis=0)])
            adjusted.append(value[:waypoints])
        packed_rows.append(adjusted)
        packed_labels.append(chosen_labels)
    return np.asarray(packed_rows), np.asarray(packed_labels)


def rater_feedback_score(
    predictions: np.ndarray,
    preference_trajectories: list[list[np.ndarray]],
    preference_scores: list[np.ndarray],
    initial_speed: np.ndarray,
    probabilities: np.ndarray | None = None,
) -> np.ndarray:
    """Score predictions shaped `[batch, samples, 20, 2]` on Waymo RFS."""
    predictions = np.asarray(predictions, dtype=np.float32)
    if predictions.ndim != 4 or predictions.shape[-2:] != (20, 2):
        raise ValueError(f"predictions must have shape [batch,samples,20,2], got {predictions.shape}")
    references, labels = _pack(preference_trajectories, preference_scores)
    padded = np.pad(references, ((0, 0), (0, 0), (1, 0), (0, 0)))
    displacements = padded[..., 1:, :] - padded[..., :-1, :]
    longitudinal_directions = displacements.copy()
    magnitudes = np.linalg.norm(longitudinal_directions, axis=-1)
    longitudinal_directions[..., 0, 0] = np.where(magnitudes[..., 0] == 0, 1, longitudinal_directions[..., 0, 0])
    longitudinal_directions[..., 0, 1] = np.where(magnitudes[..., 0] == 0, 0, longitudinal_directions[..., 0, 1])
    for timestep in range(1, longitudinal_directions.shape[2]):
        stopped = magnitudes[..., timestep] == 0
        longitudinal_directions[..., timestep, :] = np.where(stopped[..., None], longitudinal_directions[..., timestep - 1, :], longitudinal_directions[..., timestep, :])
    lateral_directions = np.stack([-longitudinal_directions[..., 1], longitudinal_directions[..., 0]], axis=-1)
    longitudinal_directions /= np.linalg.norm(longitudinal_directions, axis=-1, keepdims=True)
    lateral_directions /= np.linalg.norm(lateral_directions, axis=-1, keepdims=True)
    difference = predictions[..., None, :, :, :] - references[..., None, :, :]
    longitudinal_distance = np.abs(np.sum(longitudinal_directions[..., None, :, :] * difference, axis=-1))
    lateral_distance = np.abs(np.sum(lateral_directions[..., None, :, :] * difference, axis=-1))
    indices = _TIMES * 4 - 1
    lateral_threshold, longitudinal_threshold = _thresholds(np.asarray(initial_speed), (1.0, 4.0))
    normalized = np.maximum(
        longitudinal_distance[..., indices] / longitudinal_threshold[..., None, None, :],
        lateral_distance[..., indices] / lateral_threshold[..., None, None, :],
    )
    trusted = np.any(np.all(normalized <= 1.0, axis=3), axis=1)
    decay = 0.1 ** np.maximum(normalized - 1.0, 0.0)
    pairwise = labels[..., None, None] * decay
    per_axis = np.amax(pairwise, axis=1)
    per_sample = np.mean(per_axis, axis=-1)
    per_sample[~trusted] = np.maximum(4.0, per_sample[~trusted])
    if probabilities is None:
        probabilities = np.full(per_sample.shape, 1.0 / per_sample.shape[1], dtype=np.float32)
    return np.sum(per_sample * np.asarray(probabilities), axis=-1).astype(np.float32)


def score_scene(prediction: np.ndarray, trajectories: Iterable[np.ndarray], scores: np.ndarray, initial_speed: float) -> float:
    result = rater_feedback_score(
        np.asarray(prediction, dtype=np.float32)[None, None],
        [list(trajectories)], [np.asarray(scores, dtype=np.float32)], np.asarray([initial_speed], dtype=np.float32),
    )
    return float(result[0])
