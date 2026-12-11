"""Create and strictly validate a Waymo E2E test submission archive."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path
from typing import Any

import numpy as np

from .utils import sha256_file, write_json


def _frame_map(path: str | Path) -> dict[str, str]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("submission frames JSON must be {segment_id: frame_index}")
    return {f"{segment}-{int(index):03d}": f"{segment}_{int(index):06d}" for segment, index in payload.items()}


def _load_predictions(results_dir: str | Path, frame_to_scene: dict[str, str]) -> dict[str, np.ndarray]:
    scene_to_frame = {scene: frame for frame, scene in frame_to_scene.items()}
    predictions: dict[str, np.ndarray] = {}
    for path in sorted(Path(results_dir).glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        scene_id = str(payload.get("scene_id", ""))
        if scene_id not in scene_to_frame or payload.get("error") is not None:
            continue
        trajectory = np.asarray(payload.get("pred_trajectory"), dtype=np.float32)
        if trajectory.shape != (20, 2) or not np.isfinite(trajectory).all():
            raise ValueError(f"Invalid 20x2 trajectory in {path}")
        frame = scene_to_frame[scene_id]
        if frame in predictions:
            raise ValueError(f"Duplicate prediction for {frame}")
        predictions[frame] = trajectory
    missing = sorted(set(frame_to_scene) - set(predictions))
    if missing:
        raise ValueError(f"Missing {len(missing)} submission predictions; first={missing[:3]}")
    return predictions


def create_submission(
    results_dir: str | Path,
    frames_json: str | Path,
    output_dir: str | Path,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    from waymo_open_dataset.protos import end_to_end_driving_submission_pb2

    frame_to_scene = _frame_map(frames_json)
    predictions = _load_predictions(results_dir, frame_to_scene)
    required = ("account_name", "method_name", "authors", "affiliation", "description")
    missing_metadata = [name for name in required if not metadata.get(name)]
    if missing_metadata:
        raise ValueError(f"Submission metadata is missing {missing_metadata}")
    frame_predictions = []
    for frame_name in sorted(predictions):
        trajectory = predictions[frame_name]
        frame_predictions.append(
            end_to_end_driving_submission_pb2.FrameTrajectoryPredictions(
                frame_name=frame_name,
                trajectory=end_to_end_driving_submission_pb2.TrajectoryPrediction(
                    pos_x=trajectory[:, 0].astype(float).tolist(),
                    pos_y=trajectory[:, 1].astype(float).tolist(),
                ),
            )
        )
    submission = end_to_end_driving_submission_pb2.E2EDChallengeSubmission(
        predictions=frame_predictions,
        submission_type=end_to_end_driving_submission_pb2.E2EDChallengeSubmission.E2ED_SUBMISSION,
        account_name=str(metadata["account_name"]),
        unique_method_name=str(metadata["method_name"]),
        authors=[str(value) for value in metadata["authors"]],
        affiliation=str(metadata["affiliation"]),
        description=str(metadata["description"]),
        method_link=str(metadata.get("method_link", "")),
        uses_public_model_pretraining=bool(metadata.get("uses_public_model_pretraining", True)),
        public_model_names=[str(value) for value in metadata.get("public_model_names", ["nvidia/Alpamayo-1.5-10B"])],
        num_model_parameters=str(metadata.get("num_model_parameters", "10B")),
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    shard = output / "submission.binproto-00000-of-00001"
    shard.write_bytes(submission.SerializeToString())
    archive = output / f"{metadata['method_name']}.tar.gz"
    with tarfile.open(archive, "w:gz") as handle:
        handle.add(shard, arcname=shard.name)
    report = validate_submission(archive, expected_count=len(frame_to_scene), expected_frames=set(frame_to_scene), method_name=str(metadata["method_name"]))
    write_json(output / "validation.json", report)
    return report


def validate_submission(archive: str | Path, expected_count: int = 1505, expected_frames: set[str] | None = None, method_name: str | None = None) -> dict[str, Any]:
    from waymo_open_dataset.protos import end_to_end_driving_submission_pb2

    archive = Path(archive)
    with tarfile.open(archive, "r:gz") as handle:
        members = [member for member in handle.getmembers() if member.isfile()]
        if len(members) != 1 or not members[0].name.startswith("submission.binproto-"):
            raise ValueError("Archive must contain exactly one submission.binproto shard")
        extracted = handle.extractfile(members[0])
        if extracted is None:
            raise ValueError("Could not read submission shard")
        serialized = extracted.read()
    submission = end_to_end_driving_submission_pb2.E2EDChallengeSubmission()
    submission.ParseFromString(serialized)
    if submission.submission_type != end_to_end_driving_submission_pb2.E2EDChallengeSubmission.E2ED_SUBMISSION:
        raise ValueError("submission_type is not E2ED_SUBMISSION")
    rows = list(submission.predictions)
    names = [row.frame_name for row in rows]
    if len(rows) != expected_count or len(set(names)) != expected_count:
        raise ValueError(f"Expected {expected_count} unique predictions, got {len(rows)}/{len(set(names))}")
    if expected_frames is not None and set(names) != expected_frames:
        raise ValueError("Submission frame set does not match the official frame manifest")
    if method_name is not None and submission.unique_method_name != method_name:
        raise ValueError("Submission method name mismatch")
    for row in rows:
        values = np.stack([row.trajectory.pos_x, row.trajectory.pos_y], axis=1)
        if values.shape != (20, 2) or not np.isfinite(values).all():
            raise ValueError(f"Invalid trajectory for {row.frame_name}")
    return {
        "status": "PASS", "predictions": len(rows), "unique_frames": len(set(names)),
        "method_name": submission.unique_method_name, "archive": str(archive), "archive_sha256": sha256_file(archive),
    }
