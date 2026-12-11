#!/usr/bin/env python3
"""Locked shared contracts for command-conditioned NuRec CoC-CFG."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..settings import (
    WORK_ROOT as EXPERIMENT_ROOT,
    REFERENCE_SRC as Q2B04_SRC,  # noqa: F401
    SCENE_ROOT as SCENE_ROOT,
    SCENE_MANIFEST,
    COC_ROOT,
    COC_VALIDATION,
    MODEL_ID,
    MODEL_REVISION,
    EXPECTED_GPU_UUID,
)

PROTOCOL_PATH = EXPERIMENT_ROOT / "outputs" / "protocol.json"

DEVICE = "cuda:0"
ATTENTION_IMPLEMENTATION = "sdpa"

COMMANDS = ("Go Straight", "Turn Left", "Turn Right")
COMMAND_ONE_HOT = {
    "Go Straight": (1.0, 0.0, 0.0),
    "Turn Left": (0.0, 1.0, 0.0),
    "Turn Right": (0.0, 0.0, 1.0),
}
ACTION_VALUES = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
DIFFUSION_SEEDS = (42, 123)
NUM_STEPS = 10
REWARD_WEIGHTS = {"ade3": 0.35, "ade5": 0.35, "fde3": 0.10, "fde5": 0.20}
REWARD_SCALE_FLOORS_M = {"ade3": 0.25, "ade5": 0.50, "fde3": 0.50, "fde5": 1.00}
REWARD_SCHEMA = "nurec_gt_ade_reward_v1"


def ensure_jm_path(path: str | Path) -> Path:
    target = Path(path).resolve()
    try:
        target.relative_to(EXPERIMENT_ROOT.resolve())
    except ValueError as error:
        raise ValueError(f"path must remain inside configured work_dir: {target}") from error
    return target


def guard_new_training(output: str | Path) -> None:
    """Keep existing checkpoint runs intact when a command is repeated."""
    target = ensure_jm_path(output)
    if (target / "experiment_manifest.json").exists() or any(target.glob("seed*.pt")):
        raise FileExistsError(
            f"Training output already exists: {target}. Use a fresh work_dir/output."
        )


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def atomic_json(path: str | Path, payload: object) -> None:
    target = ensure_jm_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.parent / f".{target.name}.tmp-{os.getpid()}"
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, target)


def atomic_npz(path: str | Path, **arrays: np.ndarray) -> None:
    target = ensure_jm_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.parent / f".{target.name}.tmp-{os.getpid()}"
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, target)


def read_ids(path: str | Path) -> list[str]:
    return [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def load_protocol() -> dict[str, Any]:
    payload = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if payload.get("schema") != "nurec_2601_gt_timed_command_coc_cfg_protocol_v1":
        raise RuntimeError("unexpected protocol schema")
    if payload.get("status") != "complete":
        raise RuntimeError("protocol is not complete")
    expected_sources = {
        "scene_manifest_sha256": sha256(SCENE_MANIFEST),
        "coc_validation_sha256": sha256(COC_VALIDATION),
    }
    if any(payload["source"].get(key) != value for key, value in expected_sources.items()):
        raise RuntimeError("frozen protocol source hash changed")
    for name in ("train120", "q_train90", "q_validation30", "eval358", "reserve438"):
        entry = payload["files"][name]
        if sha256(entry["path"]) != entry["sha256"]:
            raise RuntimeError(f"frozen split hash changed: {name}")
    validation = json.loads(COC_VALIDATION.read_text(encoding="utf-8"))
    if not (
        validation.get("status") == "valid"
        and int(validation.get("valid", -1)) == 916
        and int(validation.get("empty_coc_count", -1)) == 0
    ):
        raise RuntimeError("combined CoC/PPL validation is no longer valid")
    return payload


def protocol_rows(protocol: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    current = protocol or load_protocol()
    rows = {str(row["scene_id"]): row for row in current["train_scenes"]}
    if len(rows) != 120:
        raise RuntimeError(f"protocol train row count mismatch: {len(rows)}")
    return rows


def load_coc_record(scene_id: str, row: dict[str, Any]) -> dict[str, Any]:
    path = COC_ROOT / f"{scene_id}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    from .w8_backend import ARTIFACT_SHA
    if payload.get("model_contract", {}).get("artifact_manifest_sha256") != ARTIFACT_SHA:
        raise RuntimeError("CoC/PPL did not originate from the pinned W8 model")
    ppl = float(payload["perplexity"])
    nav_text = str(row["nav_text"])
    q_command = str(row["command"])
    valid = bool(
        payload.get("status") == "complete"
        and payload.get("scene_id") == scene_id
        and payload.get("command") == nav_text
        and payload.get("q_command") == q_command
        and payload.get("same_generation_coc_and_ppl") is True
        and str(payload.get("coc_text", "")).strip()
        and math.isfinite(ppl)
        and ppl > 0.0
        and sha256(path) == row["coc_record_sha256"]
        and payload.get("source_scene", {}).get("npz_sha256") == row["npz_sha256"]
        and payload.get("prompt_audit", {}).get("route_section")
        == f"<|route_start|>{nav_text}<|route_end|>"
    )
    if not valid:
        raise RuntimeError(f"invalid command-conditioned CoC/PPL record: {path}")
    payload["perplexity"] = ppl
    payload["_path"] = str(path.resolve())
    return payload


def _message_text(messages: list[dict[str, Any]]) -> str:
    chunks: list[str] = []
    for message in messages:
        for item in message.get("content", []):
            if item.get("type") == "text":
                chunks.append(str(item.get("text", "")))
    return "".join(chunks)


def build_command_model_input(
    scene: Any,
    nav_text: str,
    processor: Any,
    helper: Any,
    tokenizer: Any,
    device: str,
    frames_per_camera: int = 4,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Rebuild the exact prompt-only navigation input used for native CoC."""

    from ..navigation import validate_navigation_text
    from coc_cfg_alpasim._vendor.q2b04.view_transform.calibrations import (
        PAI_CAM_INDICES,
        PAI_CAM_NAMES,
    )

    validate_navigation_text(nav_text)
    frames: list[torch.Tensor] = []
    camera_indices: list[int] = []
    for camera, camera_index in zip(PAI_CAM_NAMES, PAI_CAM_INDICES, strict=True):
        if camera not in scene.images_pai:
            continue
        images = scene.images_pai[camera]
        if images.ndim == 3:
            images = images[None]
        if len(images) == 0:
            raise ValueError(f"Scene {scene.scene_id} has no frames for {camera}")
        if len(images) < frames_per_camera:
            padding = np.repeat(images[-1:], frames_per_camera - len(images), axis=0)
            images = np.concatenate([padding, images])
        frames.append(torch.from_numpy(images[-frames_per_camera:]).permute(0, 3, 1, 2))
        camera_indices.append(camera_index)
    if len(frames) < 2:
        raise ValueError(f"Scene {scene.scene_id} has fewer than two cameras")

    flat_frames = torch.stack(frames).flatten(0, 1)
    camera_tensor = torch.asarray(camera_indices, dtype=torch.long)
    conditioned = helper.create_message(
        frames=flat_frames,
        camera_indices=camera_tensor,
        num_frames_per_camera=frames_per_camera,
        nav_text=nav_text,
    )
    no_nav = helper.create_message(
        frames=flat_frames,
        camera_indices=camera_tensor,
        num_frames_per_camera=frames_per_camera,
        nav_text=None,
        use_nav_prompt=True,
    )
    conditioned_text = _message_text(conditioned)
    no_nav_text = _message_text(no_nav)
    route_section = f"<|route_start|>{nav_text}<|route_end|>"
    if conditioned_text.count(route_section) != 1:
        raise AssertionError("prompt must contain exactly one requested route section")
    if conditioned_text.replace(route_section, "", 1) != no_nav_text:
        raise AssertionError("command prompt differs from no-nav by more than route section")

    tokenized = processor.apply_chat_template(
        conditioned,
        tokenize=True,
        add_generation_prompt=False,
        continue_final_message=True,
        return_dict=True,
        return_tensors="pt",
    )
    input_ids = tokenized.get("input_ids")
    if not isinstance(input_ids, torch.Tensor) or input_ids.shape[0] != 1:
        raise RuntimeError("invalid batch-one tokenized command prompt")
    marker_counts: dict[str, int] = {}
    for name in ("route_start", "route_end"):
        token_id = tokenizer.convert_tokens_to_ids(f"<|{name}|>")
        marker_counts[name] = int((input_ids == token_id).sum().item())
    if marker_counts != {"route_start": 1, "route_end": 1}:
        raise AssertionError(f"tokenized route marker mismatch: {marker_counts}")
    decoded = tokenizer.decode(
        input_ids[0].detach().cpu().tolist(),
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    if decoded.count(route_section) != 1:
        raise AssertionError("decoded model prompt lacks the exact route section")

    history_xyz = torch.from_numpy(scene.ego_history_xyz).float().unsqueeze(0).unsqueeze(0)
    history_rot = torch.from_numpy(scene.ego_history_rot).float().unsqueeze(0).unsqueeze(0)
    model_input = helper.to_device(
        {
            "tokenized_data": tokenized,
            "ego_history_xyz": history_xyz,
            "ego_history_rot": history_rot,
        },
        device,
    )
    return model_input, {
        "nav_text": nav_text,
        "route_section": route_section,
        "message_route_marker_counts": {"route_start": 1, "route_end": 1},
        "tokenized_route_token_counts": marker_counts,
        "decoded_route_section_count": decoded.count(route_section),
        "only_route_section_added_to_no_nav_reference": True,
        "source_npz_command_used_as_input": False,
        "conditioned_message_text_sha256": text_sha256(conditioned_text),
        "no_nav_reference_message_text_sha256": text_sha256(no_nav_text),
        "decoded_prompt_sha256": text_sha256(decoded),
        "camera_count": len(frames),
        "frames_per_camera": frames_per_camera,
    }


def validate_runtime_prompt(record: dict[str, Any], audit: dict[str, Any]) -> None:
    stored = record["prompt_audit"]
    nav_text = str(record["command"])
    required = (
        "nav_text",
        "route_section",
        "message_route_marker_counts",
        "tokenized_route_token_counts",
        "decoded_route_section_count",
        "conditioned_message_text_sha256",
        "no_nav_reference_message_text_sha256",
        "decoded_prompt_sha256",
        "camera_count",
        "frames_per_camera",
    )
    if audit["nav_text"] != nav_text or any(audit[key] != stored[key] for key in required):
        raise RuntimeError("runtime model prompt does not match stored CoC-generation prompt")


def verify_gpu_contract() -> dict[str, Any]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not EXPECTED_GPU_UUID.startswith("GPU-") or visible != EXPECTED_GPU_UUID:
        raise RuntimeError(
            f"only physical GPU1 UUID may be visible; CUDA_VISIBLE_DEVICES={visible!r}"
        )
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one visible CUDA GPU")
    properties = torch.cuda.get_device_properties(0)
    if int(properties.total_memory) < 80 * 1024**3:
        raise RuntimeError("visible device is not the full physical H200 GPU1")
    return {
        "requested_physical_gpu": 1,
        "cuda_visible_devices": visible,
        "torch_device_count": 1,
        "device_name": str(properties.name),
        "total_memory_bytes": int(properties.total_memory),
        "model_device": DEVICE,
    }


def load_model(device: str = DEVICE, attention: str = ATTENTION_IMPLEMENTATION):
    from .w8_backend import load_w8
    return load_w8(device, attention)


def raw_trajectory_metrics(prediction: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    prediction = np.asarray(prediction, dtype=np.float32)
    gt = np.asarray(gt, dtype=np.float32)
    if prediction.shape != (20, 2) or gt.shape != (20, 2):
        raise ValueError(f"expected two (20,2) trajectories, got {prediction.shape}, {gt.shape}")
    if not np.isfinite(prediction).all() or not np.isfinite(gt).all():
        raise ValueError("trajectory contains a non-finite value")
    distance = np.linalg.norm(prediction - gt, axis=-1)
    return {
        "ade3_m": float(distance[:12].mean()),
        "ade5_m": float(distance.mean()),
        "fde3_m": float(distance[11]),
        "fde5_m": float(distance[-1]),
    }


def reward_contract() -> dict[str, Any]:
    return {
        "schema": REWARD_SCHEMA,
        "formula": "-(0.35*ADE3/s_A3 + 0.35*ADE5/s_A5 + 0.10*FDE3/s_F3 + 0.20*FDE5/s_F5)",
        "trajectory": "raw Alpamayo output resampled to 4 Hz, 20 points",
        "stop_clamp": False,
        "gt_source": "Scene.gt_trajectory_20; never passed to Q-policy",
        "weights": REWARD_WEIGHTS,
        "scale_source": "frozen BF16 Q-train90 medians from 0903; no W8 recalibration",
        "scale_seeds": list(DIFFUSION_SEEDS),
        "scale_floors_m": REWARD_SCALE_FLOORS_M,
        "d1_advantage": "candidate_reward - same-state w=1 reward",
        "training_target": "clip(advantage, -4, 4)",
        "training_action_penalty": 0.0,
    }


def load_reward_scales(path: str | Path | None = None) -> dict[str, float]:
    source = Path(path or (EXPERIMENT_ROOT / "outputs" / "reward_scales.json"))
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not (
        payload.get("schema") == "nurec_gt_ade_reward_scales_v1"
        and payload.get("status") == "complete"
        and payload.get("protocol_sha256") == sha256(PROTOCOL_PATH)
        and payload.get("q_train90_sha256") == sha256(EXPERIMENT_ROOT / "splits" / "q_train90.txt")
        and payload.get("scene_feature") == "raw_perplexity"
        and payload.get("reward") == reward_contract()
    ):
        raise RuntimeError("reward scale contract is invalid or stale")
    scales = {key: float(payload["scales_m"][key]) for key in REWARD_WEIGHTS}
    if any(not math.isfinite(value) or value <= 0 for value in scales.values()):
        raise RuntimeError(f"invalid reward scales: {scales}")
    return scales


def trajectory_reward(
    context: Any,
    action: torch.Tensor,
    gt: np.ndarray,
    scales: dict[str, float],
) -> tuple[float, np.ndarray, dict[str, float]]:
    from coc_cfg_alpasim._vendor.q2b04.evaluate import trajectory_to_waymo_4hz

    prediction = trajectory_to_waymo_4hz(context.trajectory(action)[:, :2])
    metrics = raw_trajectory_metrics(prediction, gt)
    cost = sum(REWARD_WEIGHTS[key] * metrics[f"{key}_m"] / scales[key] for key in REWARD_WEIGHTS)
    enriched = {**metrics, "normalized_cost": float(cost), "reward": float(-cost)}
    return float(-cost), prediction, enriched
