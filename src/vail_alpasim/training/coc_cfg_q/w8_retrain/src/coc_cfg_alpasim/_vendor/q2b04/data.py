"""Portable NuRec NPZ IO, extracted from Q2B04 data.py."""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np
from .types import Scene


def save_scene(scene: Scene, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lengths = np.asarray([len(row) for row in scene.preference_trajectories], dtype=np.int32)
    width = int(lengths.max()) if lengths.size else 0
    preferences = np.zeros((len(lengths), width, 2), dtype=np.float32)
    for index, row in enumerate(scene.preference_trajectories):
        preferences[index, : len(row)] = row[:, :2]
    arrays: dict[str, Any] = {
        "scene_id": np.asarray(scene.scene_id),
        "command": np.asarray(scene.command),
        "ego_history_xyz": scene.ego_history_xyz,
        "ego_history_rot": scene.ego_history_rot,
        "initial_speed": np.asarray(scene.initial_speed, dtype=np.float32),
        "gt_trajectory_20": scene.gt_trajectory_20,
        "preference_trajectories": preferences,
        "preference_lengths": lengths,
        "preference_scores": scene.preference_scores,
        "metadata_json": np.asarray(json.dumps(scene.metadata)),
    }
    arrays.update({f"image_{name}": value for name, value in scene.images_pai.items()})
    np.savez_compressed(target, **arrays)


def load_scene(path: str | Path) -> Scene:
    data = np.load(path, allow_pickle=False)
    lengths = data["preference_lengths"].astype(np.int32)
    packed = data["preference_trajectories"].astype(np.float32)
    return Scene(
        scene_id=str(data["scene_id"]),
        images_pai={
            key.removeprefix("image_"): data[key] for key in data.files if key.startswith("image_")
        },
        ego_history_xyz=data["ego_history_xyz"].astype(np.float32),
        ego_history_rot=data["ego_history_rot"].astype(np.float32),
        command=str(data["command"]),
        initial_speed=float(data["initial_speed"]),
        gt_trajectory_20=data["gt_trajectory_20"].astype(np.float32),
        preference_trajectories=[packed[i, :length] for i, length in enumerate(lengths)],
        preference_scores=data["preference_scores"].astype(np.float32),
        metadata=json.loads(str(data["metadata_json"])),
    )
