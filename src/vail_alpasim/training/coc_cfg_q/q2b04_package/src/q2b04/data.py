"""Waymo E2E TFRecord indexing, extraction, and portable scene caching."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

from .types import Scene
from .utils import load_scene_ids, write_json
from .view_transform import apply_luts, build_waymo_luts


WAYMO_CAMERA_NAMES = {
    1: "FRONT", 2: "FRONT_LEFT", 3: "FRONT_RIGHT", 4: "SIDE_LEFT",
    5: "SIDE_RIGHT", 6: "REAR_LEFT", 7: "REAR", 8: "REAR_RIGHT",
}


def _tensorflow():
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    return tf


def _proto_type():
    from waymo_open_dataset.protos import end_to_end_driving_data_pb2

    return end_to_end_driving_data_pb2.E2EDFrame


def scene_name(segment_id: str, frame_idx: int) -> str:
    return f"{segment_id}_{frame_idx:06d}"


def split_scene_name(value: str) -> tuple[str, int]:
    segment_id, frame_text = value.rsplit("_", 1)
    return segment_id, int(frame_text)


def _ego_history(past_states) -> tuple[np.ndarray, np.ndarray]:
    xy = np.stack([past_states.pos_x, past_states.pos_y], axis=1).astype(np.float32) if past_states.pos_x else np.zeros((1, 2), dtype=np.float32)
    vx = np.asarray(past_states.vel_x, dtype=np.float32)
    vy = np.asarray(past_states.vel_y, dtype=np.float32)
    if vx.size:
        speed = np.hypot(vx, vy)
        heading = np.arctan2(vy, vx)
        heading[speed < 0.2] = np.nan
        valid = np.flatnonzero(np.isfinite(heading))
        if valid.size:
            heading[: valid[0]] = heading[valid[0]]
            for index in range(1, len(heading)):
                if not np.isfinite(heading[index]):
                    heading[index] = heading[index - 1]
        else:
            heading[:] = 0.0
        heading_degrees = np.degrees(np.unwrap(heading)).astype(np.float32)
    else:
        heading_degrees = np.zeros(len(xy), dtype=np.float32)
    if len(xy) < 16:
        count = 16 - len(xy)
        xy = np.concatenate([np.repeat(xy[:1], count, axis=0), xy])
        heading_degrees = np.concatenate([np.repeat(heading_degrees[:1], count), heading_degrees])
    xy, heading_degrees = xy[-16:], heading_degrees[-16:]
    source_t = np.arange(-15, 1) * 0.25
    target_t = np.arange(-15, 1) * 0.1
    xy_10 = np.stack([np.interp(target_t, source_t, xy[:, axis]) for axis in range(2)], axis=1).astype(np.float32)
    heading_10 = np.interp(target_t, source_t, heading_degrees).astype(np.float32)
    xyz = np.pad(xy_10, ((0, 0), (0, 1)))
    rotations = []
    for angle in heading_10:
        radians = math.radians(float(angle))
        cosine, sine = math.cos(radians), math.sin(radians)
        rotations.append([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])
    return xyz.astype(np.float32), np.asarray(rotations, dtype=np.float32)


def _decode_images(e2d) -> dict[str, np.ndarray]:
    images: dict[str, np.ndarray] = {}
    for encoded in e2d.frame.images:
        name = WAYMO_CAMERA_NAMES.get(int(encoded.name))
        if name and encoded.image:
            images[name] = np.asarray(Image.open(io.BytesIO(encoded.image)).convert("RGB"))
    return images


def _command(e2d) -> str:
    try:
        field = e2d.DESCRIPTOR.fields_by_name["intent"]
        names = {value.number: value.name for value in field.enum_type.values}
        intent = names.get(int(e2d.intent), "").upper()
    except Exception:
        intent = ""
    if "LEFT" in intent:
        return "Turn Left"
    if "RIGHT" in intent:
        return "Turn Right"
    future_y = list(e2d.future_states.pos_y)
    if future_y and future_y[-1] >= 2.0:
        return "Turn Left"
    if future_y and future_y[-1] <= -2.0:
        return "Turn Right"
    return "Go Straight"


def _preferences(e2d) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = [trajectory for trajectory in e2d.preference_trajectories if trajectory.pos_x]
    lengths = np.asarray([len(row.pos_x) for row in rows], dtype=np.int32)
    width = int(lengths.max()) if lengths.size else 0
    trajectories = np.zeros((len(rows), width, 2), dtype=np.float32)
    scores = np.zeros(len(rows), dtype=np.float32)
    for index, row in enumerate(rows):
        trajectories[index, : lengths[index], 0] = row.pos_x
        trajectories[index, : lengths[index], 1] = row.pos_y
        scores[index] = float(row.preference_score)
    return trajectories, lengths, scores


class WaymoE2EDataset:
    """Read only the official Waymo E2E TFRecords supplied by the user."""

    def __init__(self, root: str | Path, split: str = "val", index_path: str | Path | None = None) -> None:
        self.root = Path(root).expanduser().resolve()
        self.split = split
        self.files = sorted(self.root.glob(f"{split}_*.tfrecord-*"))
        if not self.files:
            raise FileNotFoundError(f"No {split}_*.tfrecord-* files found in {self.root}")
        self.index_path = Path(index_path) if index_path else self.root / f"_{split}_frame_index.json"
        self.index: dict[str, dict[str, list[Any]]] | None = None

    def build_index(self, overwrite: bool = False) -> dict[str, dict[str, list[Any]]]:
        if self.index_path.exists() and not overwrite:
            self.index = json.loads(self.index_path.read_text(encoding="utf-8"))
            return self.index
        tf = _tensorflow()
        proto_type = _proto_type()
        index: dict[str, dict[str, list[Any]]] = {}
        for shard in self.files:
            for record_index, raw in enumerate(tf.data.TFRecordDataset(str(shard))):
                message = proto_type()
                message.ParseFromString(raw.numpy())
                context_name = message.frame.context.name
                segment_id, frame_text = context_name.rsplit("-", 1)
                index.setdefault(segment_id, {})[str(int(frame_text))] = [str(shard), record_index]
        write_json(self.index_path, index)
        self.index = index
        return index

    def _read(self, shard_path: str, record_index: int):
        tf = _tensorflow()
        raw = next(iter(tf.data.TFRecordDataset(shard_path).skip(int(record_index)).take(1)), None)
        if raw is None:
            raise IndexError(f"Missing TFRecord {record_index} in {shard_path}")
        message = _proto_type()()
        message.ParseFromString(raw.numpy())
        return message

    def validation_scene_ids(self) -> list[str]:
        index = self.index or self.build_index()
        selected: list[str] = []
        for segment_id, frames in index.items():
            for frame_idx, location in frames.items():
                message = self._read(str(location[0]), int(location[1]))
                if any(trajectory.pos_x for trajectory in message.preference_trajectories):
                    selected.append(scene_name(segment_id, int(frame_idx)))
        return sorted(selected)

    def load(self, scene_id: str, frames_per_camera: int = 4) -> Scene:
        index = self.index or self.build_index()
        segment_id, frame_idx = split_scene_name(scene_id)
        frames = index.get(segment_id)
        if frames is None or str(frame_idx) not in frames:
            raise KeyError(f"Scene {scene_id} is absent from the {self.split} index")
        available = sorted(int(value) for value in frames)
        position = available.index(frame_idx)
        context = available[max(0, position - frames_per_camera + 1) : position + 1]
        context = [context[0]] * (frames_per_camera - len(context)) + context
        luts = build_waymo_luts()
        transformed: list[dict[str, np.ndarray]] = []
        target = None
        for current in context:
            location = frames[str(current)]
            message = self._read(str(location[0]), int(location[1]))
            transformed.append(apply_luts(_decode_images(message), luts))
            if current == frame_idx:
                target = message
        if target is None:
            raise RuntimeError(f"Target frame was not decoded for {scene_id}")
        images_pai = {
            camera: np.stack([frame[camera] for frame in transformed])
            for camera in transformed[-1]
        }
        history_xyz, history_rot = _ego_history(target.past_states)
        future = np.stack([target.future_states.pos_x, target.future_states.pos_y], axis=1).astype(np.float32) if target.future_states.pos_x else np.zeros((0, 2), dtype=np.float32)
        preferences, preference_lengths, preference_scores = _preferences(target)
        vx = float(target.past_states.vel_x[-1]) if target.past_states.vel_x else 0.0
        vy = float(target.past_states.vel_y[-1]) if target.past_states.vel_y else 0.0
        return Scene(
            scene_id=scene_id,
            images_pai=images_pai,
            ego_history_xyz=history_xyz,
            ego_history_rot=history_rot,
            command=_command(target),
            initial_speed=float(np.hypot(vx, vy)),
            gt_trajectory_20=future[:20, :2],
            preference_trajectories=[preferences[i, : preference_lengths[i], :2] for i in range(len(preference_scores))],
            preference_scores=preference_scores,
            metadata={"segment_id": segment_id, "frame_idx": frame_idx},
        )


def save_scene(scene: Scene, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lengths = np.asarray([len(row) for row in scene.preference_trajectories], dtype=np.int32)
    width = int(lengths.max()) if lengths.size else 0
    preferences = np.zeros((len(lengths), width, 2), dtype=np.float32)
    for index, row in enumerate(scene.preference_trajectories):
        preferences[index, : len(row)] = row[:, :2]
    arrays: dict[str, Any] = {
        "scene_id": np.asarray(scene.scene_id), "command": np.asarray(scene.command),
        "ego_history_xyz": scene.ego_history_xyz, "ego_history_rot": scene.ego_history_rot,
        "initial_speed": np.asarray(scene.initial_speed, dtype=np.float32),
        "gt_trajectory_20": scene.gt_trajectory_20, "preference_trajectories": preferences,
        "preference_lengths": lengths, "preference_scores": scene.preference_scores,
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
        images_pai={key.removeprefix("image_"): data[key] for key in data.files if key.startswith("image_")},
        ego_history_xyz=data["ego_history_xyz"].astype(np.float32),
        ego_history_rot=data["ego_history_rot"].astype(np.float32),
        command=str(data["command"]), initial_speed=float(data["initial_speed"]),
        gt_trajectory_20=data["gt_trajectory_20"].astype(np.float32),
        preference_trajectories=[packed[i, : length] for i, length in enumerate(lengths)],
        preference_scores=data["preference_scores"].astype(np.float32),
        metadata=json.loads(str(data["metadata_json"])),
    )


def prepare_scenes(dataset: WaymoE2EDataset, scene_ids: Iterable[str], output_dir: str | Path, overwrite: bool = False) -> dict[str, int]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    complete = skipped = 0
    for scene_id in scene_ids:
        path = output / f"{scene_id}.npz"
        if path.exists() and not overwrite:
            skipped += 1
            continue
        save_scene(dataset.load(scene_id), path)
        complete += 1
    summary = {"complete": complete, "skipped": skipped, "requested": complete + skipped}
    write_json(output / "manifest.json", summary)
    return summary


def prepare_from_split(root: str | Path, scene_ids_file: str | Path, output_dir: str | Path, split: str = "val", overwrite: bool = False) -> dict[str, int]:
    dataset = WaymoE2EDataset(root, split=split)
    dataset.build_index()
    return prepare_scenes(dataset, load_scene_ids(scene_ids_file), output_dir, overwrite=overwrite)
