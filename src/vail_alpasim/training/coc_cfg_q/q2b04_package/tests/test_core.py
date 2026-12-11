from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from q2b04.coc import _qwen_messages
from q2b04.constants import ACTION_VALUES, PACKAGE_ROOT, STATE_INDICES
from q2b04.q_policy import QEnsemblePolicy, checkpoint_paths, make_state
from q2b04.rfs import rater_feedback_score
from q2b04.stop_clamp import apply_stop_clamp, rollout_controls
from q2b04.submission import create_submission
from q2b04.train import regularized_target
from q2b04.types import Scene
from q2b04.utils import load_scene_ids
from q2b04.view_transform import coverage


def test_frozen_dimensions_and_target() -> None:
    assert len(STATE_INDICES) == 37
    assert STATE_INDICES == tuple(range(13)) + tuple(range(269, 293))
    target = regularized_target(
        np.asarray([1.0, 1.0], dtype=np.float32),
        np.asarray([1.0, 2.0], dtype=np.float32),
        np.asarray([1.0, 1.0], dtype=np.float32),
    )
    assert target == pytest.approx([1.0, 0.9])


def test_state_builder_is_293d() -> None:
    values = torch.arange(128, dtype=torch.float32).view(1, 64, 2)
    state = make_state("Go Straight", 0, 10, 0.0, 0.1, 1.0, 1.0, values, values + 1, values - 1)
    assert state.shape == (293,)
    assert np.isfinite(state).all()


def test_ensemble_uses_per_member_normalization() -> None:
    paths = checkpoint_paths(PACKAGE_ROOT / "checkpoints" / "q2b04")
    policy = QEnsemblePolicy(paths, device="cpu")
    means = [np.asarray(member.normalization["state_mean"]) for member in policy.members]
    assert len(paths) == 4
    assert any(not np.array_equal(means[0], value) for value in means[1:])
    mean, std = policy.predict(1.2, np.linspace(-1.0, 1.0, 293, dtype=np.float32))
    assert mean.shape == std.shape == (len(ACTION_VALUES),)
    assert np.isfinite(mean).all() and np.isfinite(std).all()


def test_stop_clamp_shape_and_no_reverse() -> None:
    normalized = np.zeros((64, 2), dtype=np.float32)
    refined, controls, prediction = apply_stop_clamp(normalized, initial_speed=0.05)
    _, speed, _ = rollout_controls(controls, initial_speed=0.05)
    assert refined.shape == (64, 2)
    assert controls.shape == (50, 2)
    assert prediction.shape == (20, 2)
    assert np.min(speed) >= 0.0
    assert np.isfinite(prediction).all()


def test_rfs_perfect_prediction() -> None:
    reference = np.stack([np.arange(1, 21, dtype=np.float32), np.zeros(20, dtype=np.float32)], axis=1)
    result = rater_feedback_score(
        reference[None, None],
        [[reference]],
        [np.asarray([10.0], dtype=np.float32)],
        np.asarray([5.0], dtype=np.float32),
    )
    assert result == pytest.approx([10.0])


def test_view_transform_frozen_coverage() -> None:
    assert coverage() == pytest.approx({
        "camera_cross_left_120fov": 78.45081018518518,
        "camera_front_wide_120fov": 81.12654320987654,
        "camera_cross_right_120fov": 79.16883680555556,
        "camera_front_tele_30fov": 100.0,
    })


def test_qwen_prompt_contract() -> None:
    scene = Scene(
        scene_id="scene_000149",
        images_pai={"camera_front_wide_120fov": np.zeros((4, 16, 24, 3), dtype=np.uint8)},
        ego_history_xyz=np.zeros((16, 3), dtype=np.float32),
        ego_history_rot=np.repeat(np.eye(3, dtype=np.float32)[None], 16, axis=0),
        command="Turn Left",
        initial_speed=0.0,
        gt_trajectory_20=np.zeros((20, 2), dtype=np.float32),
    )
    messages, metadata = _qwen_messages(scene)
    text = messages[1]["content"][-1]["text"]
    assert "Navigation command: Turn Left" in text
    assert "one or two sentences only" in text
    assert metadata["frames_indices"] == [0, 1, 2, 3]


def test_json_scene_manifest(tmp_path: Path) -> None:
    path = tmp_path / "frames.json"
    path.write_text(json.dumps({"abc": 149, "def": 8}))
    assert load_scene_ids(path) == ["abc_000149", "def_000008"]


def test_submission_roundtrip(tmp_path: Path) -> None:
    pytest.importorskip("waymo_open_dataset.protos.end_to_end_driving_submission_pb2")
    frames = tmp_path / "frames.json"
    frames.write_text(json.dumps({"abc": 149, "def": 8}))
    results = tmp_path / "results"
    results.mkdir()
    trajectory = np.arange(40, dtype=np.float32).reshape(20, 2).tolist()
    for scene_id in ("abc_000149", "def_000008"):
        (results / f"{scene_id}.json").write_text(json.dumps({"scene_id": scene_id, "error": None, "pred_trajectory": trajectory}))
    report = create_submission(
        results,
        frames,
        tmp_path / "submission",
        {
            "account_name": "test@example.com", "method_name": "Q2B04-test",
            "authors": ["Test"], "affiliation": "Test", "description": "round trip",
        },
    )
    assert report["status"] == "PASS"
    assert report["predictions"] == 2
