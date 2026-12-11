"""Shared data records used by the public pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Scene:
    scene_id: str
    images_pai: dict[str, np.ndarray]
    ego_history_xyz: np.ndarray
    ego_history_rot: np.ndarray
    command: str
    initial_speed: float
    gt_trajectory_20: np.ndarray
    preference_trajectories: list[np.ndarray] = field(default_factory=list)
    preference_scores: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    metadata: dict[str, Any] = field(default_factory=dict)

