"""Eval358 and test inference for Q1Argmax/Q2B04."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .coc import load_coc
from .constants import DEFAULT_STOP_PARAMS
from .data import load_scene
from .modeling import load_alpamayo, prepare_forced_coc, sample_with_policy, scene_to_model_input
from .q_policy import QEnsemblePolicy, checkpoint_paths
from .rfs import score_scene
from .stop_clamp import apply_stop_clamp
from .utils import load_scene_ids, write_json


def trajectory_to_waymo_4hz(trajectory_64: np.ndarray) -> np.ndarray:
    trajectory = np.asarray(trajectory_64, dtype=np.float32)
    source_t = np.arange(1, len(trajectory) + 1, dtype=np.float32) * 0.1
    target_t = np.arange(1, 21, dtype=np.float32) * 0.25
    return np.stack([np.interp(target_t, source_t, trajectory[:, axis]) for axis in range(2)], axis=1).astype(np.float32)


def evaluate_directory(
    scene_dir: str | Path,
    coc_dir: str | Path,
    scene_ids_file: str | Path,
    output_dir: str | Path,
    checkpoint_dir: str | Path,
    model_id: str,
    device: str = "cuda:0",
    seed: int = 42,
    max_scenes: int | None = None,
    overwrite: bool = False,
) -> dict:
    scene_ids = load_scene_ids(scene_ids_file)
    if max_scenes is not None:
        scene_ids = scene_ids[:max_scenes]
    output = Path(output_dir)
    results_dir = output / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    model, processor, helper = load_alpamayo(model_id, device=device)
    policy = QEnsemblePolicy(checkpoint_paths(checkpoint_dir), device=device)
    rows, errors = [], []
    for scene_id in scene_ids:
        result_path = results_dir / f"{scene_id}.json"
        if result_path.exists() and not overwrite:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            rows.append(payload)
            continue
        try:
            scene = load_scene(Path(scene_dir) / f"{scene_id}.npz")
            coc_text, perplexity = load_coc(Path(coc_dir) / f"{scene_id}.json")
            model_input = scene_to_model_input(scene, processor, helper, device)
            context = prepare_forced_coc(model, model_input, coc_text, device)
            normalized_action, guidance_log = sample_with_policy(context, scene.command, perplexity, policy, seed=seed)
            raw_prediction = trajectory_to_waymo_4hz(context.trajectory(normalized_action)[:, :2])
            _, _, stop_prediction = apply_stop_clamp(normalized_action.detach().float().cpu().numpy()[0], scene.initial_speed, DEFAULT_STOP_PARAMS)
            has_rfs = bool(scene.preference_trajectories)
            raw_rfs = score_scene(raw_prediction, scene.preference_trajectories, scene.preference_scores, scene.initial_speed) if has_rfs else None
            stop_rfs = score_scene(stop_prediction, scene.preference_trajectories, scene.preference_scores, scene.initial_speed) if has_rfs else None
            gt = scene.gt_trajectory_20
            raw_ade3 = float(np.linalg.norm(raw_prediction[:12] - gt[:12], axis=-1).mean()) if len(gt) >= 12 else None
            raw_ade5 = float(np.linalg.norm(raw_prediction - gt[:20], axis=-1).mean()) if len(gt) >= 20 else None
            stop_ade3 = float(np.linalg.norm(stop_prediction[:12] - gt[:12], axis=-1).mean()) if len(gt) >= 12 else None
            stop_ade5 = float(np.linalg.norm(stop_prediction - gt[:20], axis=-1).mean()) if len(gt) >= 20 else None
            payload = {
                "scene_id": scene_id, "command": scene.command, "error": None,
                "trajectory_key": "q2b04_stopclamp", "pred_trajectory": stop_prediction.astype(float).tolist(),
                "raw_trajectory": raw_prediction.astype(float).tolist(), "perplexity": perplexity,
                "guidance": guidance_log,
                "metrics": {
                    "raw_rfs": raw_rfs, "stop_clamp_rfs": stop_rfs,
                    "raw_minADE_3s": raw_ade3, "raw_minADE_5s": raw_ade5,
                    "stop_minADE_3s": stop_ade3, "stop_minADE_5s": stop_ade5,
                },
            }
            write_json(result_path, payload)
            rows.append(payload)
        except Exception as error:
            payload = {"scene_id": scene_id, "error": repr(error)}
            write_json(result_path, payload)
            errors.append(payload)
    successful = [row for row in rows if row.get("error") is None]

    def mean_metric(name: str) -> float | None:
        values = [row["metrics"][name] for row in successful if row["metrics"].get(name) is not None]
        return float(np.mean(values)) if values else None

    summary = {
        "requested": len(scene_ids), "complete": len(successful), "errors": len(errors),
        "raw": {"rfs": mean_metric("raw_rfs"), "minADE_3s": mean_metric("raw_minADE_3s"), "minADE_5s": mean_metric("raw_minADE_5s")},
        "stop_clamp": {"rfs": mean_metric("stop_clamp_rfs"), "minADE_3s": mean_metric("stop_minADE_3s"), "minADE_5s": mean_metric("stop_minADE_5s")},
    }
    write_json(output / "summary.json", summary)
    return summary
