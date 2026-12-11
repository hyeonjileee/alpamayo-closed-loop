"""Collect the all-action paired-terminal D1 and D2 replay datasets."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from .coc import load_coc
from .constants import ACTION_VALUES, DEFAULT_STOP_PARAMS, DIFFUSION_SEEDS, NUM_DIFFUSION_STEPS
from .data import load_scene
from .modeling import DiffusionContext, guided_velocity, load_alpamayo, prepare_forced_coc, scene_to_model_input
from .q_policy import QEnsemblePolicy, checkpoint_paths, make_state
from .rfs import score_scene
from .stop_clamp import apply_stop_clamp
from .utils import load_scene_ids, write_json


def _choose_epsilon(
    scene_id: str,
    command: str,
    episode_seed: int,
    step: int,
    greedy: float,
    probabilities: tuple[float, ...],
    random_seed: int,
) -> float:
    material = f"{random_seed}:{episode_seed}:{scene_id}:{command}:{step}".encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "little") % (2**32)
    rng = np.random.default_rng(seed)
    if float(rng.random()) >= 0.2:
        return greedy
    nonbase = np.asarray([value for value in ACTION_VALUES if value != 1.0], dtype=np.float32)
    return float(rng.choice(nonbase, p=np.asarray(probabilities, dtype=np.float64)))


def _rollout(
    context: DiffusionContext,
    x: torch.Tensor,
    start: int,
    time: torch.Tensor,
    selector: Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor, float], float],
    previous: float,
) -> torch.Tensor:
    output = x.detach()
    shape = (1,) + (1,) * len(context.model.diffusion.x_dims)
    for index in range(start, NUM_DIFFUSION_STEPS):
        t = time[index].view(shape)
        dt = (time[index + 1] - time[index]).view(shape)
        v_coc, v_prompt = context.velocities(output, t)
        weight = selector(index, output, v_coc, v_prompt, previous)
        output = (output + dt.to(v_prompt.dtype) * guided_velocity(v_coc, v_prompt, weight)).detach()
        previous = weight
    return output


def _reward(context: DiffusionContext, action: torch.Tensor, scene) -> tuple[float, np.ndarray]:
    normalized = action.detach().float().cpu().numpy()[0]
    _refined, _controls, prediction = apply_stop_clamp(normalized, scene.initial_speed, DEFAULT_STOP_PARAMS)
    return score_scene(prediction, scene.preference_trajectories, scene.preference_scores, scene.initial_speed), prediction


def capture_scene(
    scene,
    context: DiffusionContext,
    scene_feature: float,
    stage: str,
    q1_policy: QEnsemblePolicy | None,
) -> dict[str, np.ndarray]:
    if stage not in {"d1", "d2"}:
        raise ValueError("stage must be d1 or d2")
    if stage == "d2" and q1_policy is None:
        raise ValueError("D2 capture requires the Q1 ensemble")
    result: dict[str, list[Any]] = {name: [] for name in (
        "scene_features", "state_features", "actions", "q_rfs", "advantage", "base_rfs",
        "step_idx", "seed", "base_w", "behavior_w", "scene_ids", "episode_id",
    )}
    time = torch.linspace(0.0, 1.0, NUM_DIFFUSION_STEPS + 1, device=context.device)
    shape = (1,) + (1,) * len(context.model.diffusion.x_dims)
    probabilities = (0.12, 0.18, 0.20, 0.20, 0.18, 0.12)
    for seed in DIFFUSION_SEEDS:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        x = torch.randn(1, *context.model.diffusion.x_dims, device=context.device)
        previous = 1.0
        for step in range(NUM_DIFFUSION_STEPS):
            t = time[step].view(shape)
            dt = (time[step + 1] - time[step]).view(shape)
            v_coc, v_prompt = context.velocities(x, t)
            state = make_state(scene.command, step, NUM_DIFFUSION_STEPS, float(time[step]), float(time[step + 1] - time[step]), 1.0, previous, x, v_coc, v_prompt)

            def continuation(index, value, conditional, prompt, previous_weight):
                if stage == "d1":
                    return 1.0
                next_state = make_state(scene.command, index, NUM_DIFFUSION_STEPS, float(time[index]), float(time[index + 1] - time[index]), 1.0, previous_weight, value, conditional, prompt)
                return q1_policy.select(scene_feature, next_state)[0]

            base_next = (x + dt.to(v_prompt.dtype) * guided_velocity(v_coc, v_prompt, 1.0)).detach()
            base_terminal = _rollout(context, base_next, step + 1, time, continuation, 1.0)
            base_score, _ = _reward(context, base_terminal, scene)
            for action in ACTION_VALUES:
                next_x = (x + dt.to(v_prompt.dtype) * guided_velocity(v_coc, v_prompt, action)).detach()
                terminal = _rollout(context, next_x, step + 1, time, continuation, float(action))
                score, _ = _reward(context, terminal, scene)
                result["scene_features"].append(np.asarray([scene_feature], dtype=np.float32))
                result["state_features"].append(state)
                result["actions"].append([action])
                result["q_rfs"].append(score)
                result["advantage"].append(score - base_score)
                result["base_rfs"].append(base_score)
                result["step_idx"].append(step)
                result["seed"].append(seed)
                result["base_w"].append(1.0)
                result["behavior_w"].append(previous)
                result["scene_ids"].append(scene.scene_id)
                result["episode_id"].append(0)
            if stage == "d1":
                greedy = 1.0
            else:
                greedy = q1_policy.select(scene_feature, state)[0]
            behavior = _choose_epsilon(
                scene.scene_id,
                scene.command,
                seed,
                step,
                greedy,
                probabilities,
                random_seed=260714 if stage == "d1" else 260715,
            )
            x = (x + dt.to(v_prompt.dtype) * guided_velocity(v_coc, v_prompt, behavior)).detach()
            previous = behavior
    dtypes = {
        "scene_features": np.float32, "state_features": np.float32, "actions": np.float32,
        "q_rfs": np.float32, "advantage": np.float32, "base_rfs": np.float32,
        "step_idx": np.int32, "seed": np.int32, "base_w": np.float32,
        "behavior_w": np.float32, "scene_ids": str, "episode_id": np.int32,
    }
    return {name: np.asarray(values, dtype=dtypes[name]) for name, values in result.items()}


def capture_directory(
    stage: str,
    scene_dir: str | Path,
    coc_dir: str | Path,
    scene_ids_file: str | Path,
    output_path: str | Path,
    model_id: str,
    q1_dir: str | Path | None = None,
    device: str = "cuda:0",
    max_scenes: int | None = None,
) -> dict:
    scene_ids = load_scene_ids(scene_ids_file)
    if max_scenes is not None:
        scene_ids = scene_ids[:max_scenes]
    model, processor, helper = load_alpamayo(model_id, device=device)
    # D2 collection used the raw Q1 ensemble argmax.  The |w-1| penalty is a
    # deployment-only choice and must not leak into D2 behavior/continuation.
    q1 = None
    if stage == "d2":
        if q1_dir is None:
            raise ValueError("D2 capture requires --q1-dir")
        q1 = QEnsemblePolicy(
            checkpoint_paths(q1_dir), device=device, action_penalty=0.0
        )
    pieces = []
    for scene_id in scene_ids:
        scene = load_scene(Path(scene_dir) / f"{scene_id}.npz")
        text, perplexity = load_coc(Path(coc_dir) / f"{scene_id}.json")
        model_input = scene_to_model_input(scene, processor, helper, device)
        context = prepare_forced_coc(model, model_input, text, device)
        pieces.append(capture_scene(scene, context, perplexity, stage, q1))
    merged = {name: np.concatenate([piece[name] for piece in pieces], axis=0) for name in pieces[0]} if pieces else {}
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **merged)
    summary = {"stage": stage, "scenes": len(scene_ids), "groups": len(scene_ids) * 20, "rows": len(scene_ids) * 140, "output": str(target)}
    write_json(target.with_suffix(".manifest.json"), summary)
    return summary
