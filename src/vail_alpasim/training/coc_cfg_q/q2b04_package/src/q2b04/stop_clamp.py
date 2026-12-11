"""Frozen Q2B04 low-DOF dynamics adapter and near-stop clamp."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .constants import DEFAULT_STOP_PARAMS
from .utils import load_json

ACTION_STATS = {
    "accel_mean": 0.02902694707164455,
    "accel_std": 0.6810426736454882,
    "curvature_mean": 0.0002692167976330542,
    "curvature_std": 0.026148280660833106,
}


@dataclass(frozen=True)
class ResidualParams:
    g_pos: float = 1.0
    g_neg: float = 1.0
    b_a: float = 0.0
    c_linear: float = 0.0
    c_drag: float = 0.0
    b_stop: float = 0.0
    g_kappa: float = 1.0
    b_kappa: float = 0.0

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ResidualParams":
        return cls(**{name: float(value[name]) for name in cls.__dataclass_fields__ if name in value})


def denormalize_actions(actions: np.ndarray) -> np.ndarray:
    value = np.asarray(actions, dtype=np.float32)
    physical = np.empty_like(value)
    physical[..., 0] = value[..., 0] * ACTION_STATS["accel_std"] + ACTION_STATS["accel_mean"]
    physical[..., 1] = value[..., 1] * ACTION_STATS["curvature_std"] + ACTION_STATS["curvature_mean"]
    return physical


def normalize_actions(actions: np.ndarray) -> np.ndarray:
    value = np.asarray(actions, dtype=np.float32)
    normalized = np.empty_like(value)
    normalized[..., 0] = (value[..., 0] - ACTION_STATS["accel_mean"]) / ACTION_STATS["accel_std"]
    normalized[..., 1] = (value[..., 1] - ACTION_STATS["curvature_mean"]) / ACTION_STATS["curvature_std"]
    return normalized


def rollout_controls(controls: np.ndarray, initial_speed: float, dt: float = 0.1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    controls = np.asarray(controls, dtype=np.float32)
    if controls.ndim != 2 or controls.shape[1] != 2:
        raise ValueError(f"controls must have shape [steps,2], got {controls.shape}")
    steps = len(controls)
    xy = np.zeros((steps + 1, 2), dtype=np.float64)
    speed = np.zeros(steps + 1, dtype=np.float64)
    heading = np.zeros(steps + 1, dtype=np.float64)
    # The frozen adapter batch wrapper cast v0 to float32 before its float64
    # integration.  Preserve that detail for bitwise-compatible trajectories.
    speed[0] = max(0.0, float(np.float32(initial_speed)))
    for index, (acceleration, curvature) in enumerate(controls):
        distance = speed[index] * dt + 0.5 * acceleration * dt * dt
        heading[index + 1] = heading[index] + curvature * distance
        next_speed = max(0.0, speed[index] + acceleration * dt)
        mid_speed = max(0.0, 0.5 * (speed[index] + next_speed))
        mid_heading = 0.5 * (heading[index] + heading[index + 1])
        xy[index + 1, 0] = xy[index, 0] + mid_speed * np.cos(mid_heading) * dt
        xy[index + 1, 1] = xy[index, 1] + mid_speed * np.sin(mid_heading) * dt
        speed[index + 1] = next_speed
    return xy.astype(np.float32), speed.astype(np.float32), heading.astype(np.float32)


def interpolate_waymo_4hz(xy_10hz: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy_10hz, dtype=np.float32)
    target_t = np.arange(1, 21, dtype=np.float32) * 0.25
    positions = np.clip(target_t / 0.1, 0.0, float(len(xy) - 1))
    lower = np.floor(positions).astype(np.int64)
    upper = np.minimum(lower + 1, len(xy) - 1)
    fraction = (positions - lower).astype(np.float32)
    return (xy[lower] * (1.0 - fraction[:, None]) + xy[upper] * fraction[:, None]).astype(np.float32)


def apply_residual(controls: np.ndarray, speed: np.ndarray, payload: dict[str, Any]) -> np.ndarray:
    controls = np.asarray(controls, dtype=np.float32)
    speed = np.asarray(speed, dtype=np.float32)
    params = ResidualParams.from_dict(payload["params"])
    previous_speed = speed[: len(controls)]
    control_speed = speed[1 : len(controls) + 1] if len(speed) == len(controls) + 1 else previous_speed
    acceleration = controls[:, 0]
    refined_acceleration = (
        params.g_pos * np.maximum(acceleration, 0.0)
        + params.g_neg * np.minimum(acceleration, 0.0)
        + params.b_a
        - params.c_linear * control_speed
        - params.c_drag * control_speed * np.abs(control_speed)
        + params.b_stop * (control_speed < float(payload.get("v_stop_mps", 1.0)))
    )
    dt = float(payload.get("integration_dt", 0.1))
    if payload.get("enforce_no_reverse", False):
        refined_acceleration = np.maximum(refined_acceleration, -previous_speed / max(dt, 1e-6))
    threshold = payload.get("stop_clamp_mps")
    if threshold is not None:
        refined_acceleration = np.where((previous_speed < float(threshold)) & (refined_acceleration < 0.0), 0.0, refined_acceleration)
    refined = np.empty_like(controls)
    refined[:, 0] = np.clip(refined_acceleration, -8.0, 6.0)
    refined[:, 1] = np.clip(params.g_kappa * controls[:, 1] + params.b_kappa, -0.5, 0.5)
    blend_min = payload.get("blend_min_mps")
    if blend_min is not None:
        alpha = np.clip((control_speed - float(blend_min)) / max(float(payload.get("blend_width_mps", 1.0)), 1e-3), 0.0, 1.0)
        refined = controls + alpha[:, None] * (refined - controls)
    return refined.astype(np.float32)


def apply_stop_clamp(
    normalized_actions: np.ndarray,
    initial_speed: float,
    params_path: str | Path = DEFAULT_STOP_PARAMS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return refined normalized actions, physical controls, and a 20x2 trajectory."""
    actions = np.asarray(normalized_actions, dtype=np.float32)
    if actions.ndim == 3 and actions.shape[0] == 1:
        actions = actions[0]
    if actions.shape != (64, 2):
        raise ValueError(f"normalized_actions must have shape (64,2), got {actions.shape}")
    payload = load_json(params_path)
    controls = denormalize_actions(actions[:50])
    _, speed, _ = rollout_controls(controls, initial_speed)
    refined_controls = apply_residual(controls, speed, payload)
    xy, _, _ = rollout_controls(refined_controls, initial_speed)
    prediction = interpolate_waymo_4hz(xy)
    refined_actions = actions.copy()
    refined_actions[:50] = normalize_actions(refined_controls)
    return refined_actions, refined_controls, prediction
