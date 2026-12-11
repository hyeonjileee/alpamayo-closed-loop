"""Frozen camera calibration used by the Q2B04 evaluation."""

from __future__ import annotations

import numpy as np


PAI_CALIB = {
    "camera_cross_left_120fov": {
        "cam_idx": 0,
        "width": 1920,
        "height": 1080,
        "cx": 959.56,
        "cy": 542.05,
        "r2th_coef": [0.0, 0.001076, 0.0, 0.0, -0.0],
        "R_c2v": np.array(
            [[0.9203, 0.0004, 0.3911], [-0.3910, 0.0091, 0.9202], [-0.0031, -0.9998, 0.0086]]
        ),
    },
    "camera_front_wide_120fov": {
        "cam_idx": 1,
        "width": 1920,
        "height": 1080,
        "cx": 961.83,
        "cy": 542.59,
        "r2th_coef": [0.0, 0.001083, 0.0, 0.0, -0.0],
        "R_c2v": np.array(
            [[-0.0052, -0.0056, 0.9999], [-0.9999, 0.0023, -0.0052], [-0.0022, -0.9999, -0.0056]]
        ),
    },
    "camera_cross_right_120fov": {
        "cam_idx": 2,
        "width": 1920,
        "height": 1080,
        "cx": 961.99,
        "cy": 544.76,
        "r2th_coef": [0.0, 0.001076, 0.0, 0.0, -0.0],
        "R_c2v": np.array(
            [[-0.9153, 0.0149, 0.4025], [-0.4027, -0.0285, -0.9147], [-0.0022, -0.9993, 0.0321]]
        ),
    },
    "camera_front_tele_30fov": {
        "cam_idx": 6,
        "width": 1920,
        "height": 1080,
        "cx": 961.97,
        "cy": 544.80,
        "r2th_coef": [0.0, 0.000272, -0.0, 0.0, -0.0],
        "R_c2v": np.array(
            [[0.0015, -0.0028, 0.9999], [-0.9999, 0.0019, 0.0015], [-0.0019, -1.0, -0.0028]]
        ),
    },
}

PAI_CAM_NAMES = tuple(PAI_CALIB)
PAI_CAM_INDICES = tuple(int(PAI_CALIB[name]["cam_idx"]) for name in PAI_CAM_NAMES)


def _waymo(intrinsic: list[float], rotation: list[list[float]], height: int = 1079) -> dict:
    return {
        "intrinsic": np.asarray(intrinsic, dtype=np.float64),
        "R_c2v": np.asarray(rotation, dtype=np.float64),
        "width": 972,
        "height": height,
    }


WAYMO_CALIB = {
    "FRONT": _waymo(
        [1113.3987, 1113.2617, 488.1285, 719.156, -0.0736, -0.0366, 0.0, 0.0, 0.0],
        [[1.0, -0.0008, 0.0081], [0.0007, 0.9999, 0.0111], [-0.0081, -0.0111, 0.9999]],
    ),
    "FRONT_LEFT": _waymo(
        [1109.4607, 1109.3241, 488.1285, 719.156, -0.0736, -0.0366, 0.0, 0.0, 0.0],
        [[0.708, -0.7063, 0.0006], [0.7062, 0.7079, 0.0117], [-0.0087, -0.0079, 0.9999]],
    ),
    "FRONT_RIGHT": _waymo(
        [1114.3407, 1114.2035, 488.1285, 719.156, -0.0736, -0.0366, 0.0, 0.0, 0.0],
        [[0.709, 0.7052, 0.01], [-0.7052, 0.709, 0.0028], [-0.0052, -0.009, 0.9999]],
    ),
    "SIDE_LEFT": _waymo(
        [1112.8306, 1112.6936, 488.1285, 719.156, -0.0736, -0.0366, 0.0, 0.0, 0.0],
        [[-0.0007, -1.0, 0.0003], [1.0, -0.0007, 0.0089], [-0.0089, 0.0003, 1.0]],
    ),
    "SIDE_RIGHT": _waymo(
        [1109.7284, 1109.5918, 488.1285, 719.156, -0.0736, -0.0366, 0.0, 0.0, 0.0],
        [[0.0011, 1.0, 0.005], [-1.0, 0.0011, -0.0002], [-0.0002, -0.005, 1.0]],
    ),
    "REAR_LEFT": _waymo(
        [1113.6284, 1114.1077, 488.1285, 310.7125, -0.0736, -0.0366, 0.0, 0.0, 0.0],
        [[-0.706, -0.7082, -0.0012], [0.7082, -0.706, 0.005], [-0.0044, 0.0027, 1.0]],
        587,
    ),
    "REAR_RIGHT": _waymo(
        [1113.8121, 1114.2916, 488.1285, 310.7125, -0.0736, -0.0366, 0.0, 0.0, 0.0],
        [[-0.7070, 0.7072, 0.0007], [-0.7072, -0.7070, -0.0012], [-0.0003, -0.0013, 1.0]],
        587,
    ),
}

WAYMO_SOURCES = {
    "camera_cross_left_120fov": ("FRONT_LEFT", "SIDE_LEFT", "REAR_LEFT", "FRONT"),
    "camera_front_wide_120fov": ("FRONT", "FRONT_LEFT", "FRONT_RIGHT"),
    "camera_cross_right_120fov": ("FRONT_RIGHT", "SIDE_RIGHT", "REAR_RIGHT", "FRONT"),
    "camera_front_tele_30fov": ("FRONT",),
}
