"""Original 10 Hz to 4 Hz interpolation, retained for numerical compatibility."""

from __future__ import annotations
import numpy as np


def trajectory_to_waymo_4hz(trajectory_64: np.ndarray) -> np.ndarray:
    trajectory = np.asarray(trajectory_64, dtype=np.float32)
    source_t = np.arange(1, len(trajectory) + 1, dtype=np.float32) * 0.1
    target_t = np.arange(1, 21, dtype=np.float32) * 0.25
    return np.stack(
        [np.interp(target_t, source_t, trajectory[:, axis]) for axis in range(2)], axis=1
    ).astype(np.float32)
