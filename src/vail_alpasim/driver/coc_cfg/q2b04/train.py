"""Group-ranked Q1 and Q2B04 training from D1/D2 replay files."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as functional

from .constants import ACTION_VALUES, ENSEMBLE_SEEDS, REPLAY_ROWS, STATE_INDICES
from .q_policy import QNet
from .utils import sha256_file, write_json


def regularized_target(
    advantage: np.ndarray, actions: np.ndarray, base_weights: np.ndarray
) -> np.ndarray:
    changed = (np.abs(actions - base_weights) > 1e-6).astype(np.float32)
    return np.clip(
        advantage - 0.08 * changed - 0.02 * np.abs(actions - base_weights), -4.0, 4.0
    ).astype(np.float32)


def _normalization(value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean, std = value.mean(axis=0).astype(np.float32), value.std(axis=0).astype(np.float32)
    std[std < 1e-6] = 1.0
    return mean, std


def _groups(
    scene_ids: np.ndarray, seeds: np.ndarray, steps: np.ndarray, episodes: np.ndarray
) -> list[np.ndarray]:
    grouped: dict[tuple[str, int, int, int], list[int]] = defaultdict(list)
    for index, key in enumerate(
        zip(scene_ids.astype(str), seeds.astype(int), steps.astype(int), episodes.astype(int))
    ):
        grouped[key].append(index)
    return [np.asarray(indices, dtype=np.int64) for _, indices in sorted(grouped.items())]


def _load_replay(path: str | Path) -> dict[str, Any]:
    data = np.load(path, allow_pickle=True)
    required = {
        "scene_features",
        "state_features",
        "actions",
        "q_rfs",
        "advantage",
        "base_rfs",
        "step_idx",
        "seed",
        "base_w",
        "scene_ids",
    }
    missing = required - set(data.files)
    if missing:
        raise KeyError(f"Replay is missing arrays: {sorted(missing)}")
    rows = len(data["actions"])
    episodes = (
        data["episode_id"].astype(np.int32)
        if "episode_id" in data.files
        else np.zeros(rows, dtype=np.int32)
    )
    result = {
        "path": Path(path),
        "scene": data["scene_features"].astype(np.float32),
        "state": data["state_features"].astype(np.float32)[:, STATE_INDICES],
        "action": data["actions"].astype(np.float32).reshape(rows, 1),
        "q_rfs": data["q_rfs"].astype(np.float32),
        "advantage": data["advantage"].astype(np.float32),
        "base_rfs": data["base_rfs"].astype(np.float32),
        "base_w": data["base_w"].astype(np.float32),
        "scene_ids": data["scene_ids"].astype(str),
        "seeds": data["seed"].astype(np.int32),
        "steps": data["step_idx"].astype(np.int32),
        "episodes": episodes,
    }
    result["target"] = regularized_target(
        result["advantage"], result["action"][:, 0], result["base_w"]
    )
    result["groups"] = _groups(result["scene_ids"], result["seeds"], result["steps"], episodes)
    return result


def validate_replay(path: str | Path, strict: bool = True) -> dict[str, Any]:
    replay = _load_replay(path)
    actions = sorted(np.unique(replay["action"][:, 0]).astype(float).tolist())
    report = {
        "rows": len(replay["action"]),
        "groups": len(replay["groups"]),
        "scenes": len(np.unique(replay["scene_ids"])),
        "steps": sorted(np.unique(replay["steps"]).tolist()),
        "actions": actions,
        "sha256": sha256_file(path),
    }
    if strict:
        expected = {
            "rows": REPLAY_ROWS,
            "groups": 2400,
            "scenes": 120,
            "steps": list(range(10)),
            "actions": list(ACTION_VALUES),
        }
        for key, value in expected.items():
            if report[key] != value:
                raise ValueError(f"Replay {key} mismatch: {report[key]} != {value}")
    return report


def _rank_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    target_difference = target[:, :, None] - target[:, None, :]
    prediction_difference = prediction[:, :, None] - prediction[:, None, :]
    mask = target_difference > 1e-6
    if not bool(mask.any()):
        return prediction.sum() * 0.0
    weights = target_difference[mask].abs().clamp_min(1e-4).pow(0.5)
    return (
        functional.softplus(-prediction_difference[mask]) * weights
    ).sum() / weights.sum().clamp_min(1e-6)


def _listwise_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probability = torch.softmax((target - target.max(dim=1, keepdim=True).values) / 0.25, dim=1)
    return -(probability * torch.log_softmax(prediction, dim=1)).sum(dim=1).mean()


def _split(scene_ids: np.ndarray, seed: int) -> tuple[set[str], set[str]]:
    unique = np.unique(scene_ids.astype(str))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    validation = set(unique[: round(len(unique) * 0.25)].tolist())
    return set(unique.tolist()) - validation, validation


def _tensorize(replay: dict[str, Any], normalization: dict[str, Any], device: torch.device) -> None:
    for name in ("scene", "state", "action"):
        value = (replay[name] - normalization[f"{name}_mean"]) / normalization[f"{name}_std"]
        replay[f"{name}_tensor"] = torch.from_numpy(value.astype(np.float32)).to(device)
    target = (replay["target"] - normalization["target_mean"]) / normalization["target_std"]
    replay["target_tensor"] = torch.from_numpy(target.astype(np.float32)).to(device)


def _batch_loss(model: QNet, replay: dict[str, Any], groups: list[np.ndarray]) -> torch.Tensor:
    indices = np.stack(groups)
    flat = torch.from_numpy(indices.reshape(-1)).to(replay["scene_tensor"].device)
    prediction = model(
        replay["scene_tensor"][flat], replay["state_tensor"][flat], replay["action_tensor"][flat]
    ).view(indices.shape)
    target = replay["target_tensor"][flat].view(indices.shape)
    return (
        0.45 * nn.SmoothL1Loss()(prediction, target)
        + 0.35 * _rank_loss(prediction, target)
        + 0.85 * _listwise_loss(prediction, target)
    )


def _eval_rows(model: QNet, replay: dict[str, Any], indices: np.ndarray) -> tuple[float, float]:
    if not len(indices):
        return float("nan"), float("nan")
    predictions = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(indices), 4096):
            index = torch.from_numpy(indices[start : start + 4096]).to(
                replay["scene_tensor"].device
            )
            predictions.append(
                model(
                    replay["scene_tensor"][index],
                    replay["state_tensor"][index],
                    replay["action_tensor"][index],
                )
            )
    prediction = torch.cat(predictions)
    target = replay["target_tensor"][torch.from_numpy(indices).to(prediction.device)]
    error = prediction - target
    scale = float(replay["normalization"]["target_std"])
    return float(error.square().mean().sqrt() * scale), float(error.abs().mean() * scale)


def _predict_all(model: QNet, replay: dict[str, Any]) -> np.ndarray:
    rows = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(replay["action_tensor"]), 4096):
            sl = slice(start, start + 4096)
            value = (
                model(
                    replay["scene_tensor"][sl],
                    replay["state_tensor"][sl],
                    replay["action_tensor"][sl],
                )
                .cpu()
                .numpy()
            )
            rows.append(value)
    norm = replay["normalization"]
    return (np.concatenate(rows) * float(norm["target_std"]) + float(norm["target_mean"])).astype(
        np.float32
    )


def _decision_eval(
    prediction: np.ndarray, replay: dict[str, Any], groups: list[np.ndarray]
) -> dict[str, float]:
    chosen_rfs, chosen_advantage, base_rfs, oracle_rfs = [], [], [], []
    changed = helpful = harmful = oracle_hits = 0
    actions = replay["action"][:, 0]
    for group in groups:
        base_candidates = group[np.isclose(actions[group], replay["base_w"][group])]
        base_index = int(base_candidates[0]) if len(base_candidates) else int(group[0])
        chosen_index = int(group[int(np.argmax(prediction[group]))])
        oracle_index = int(group[int(np.argmax(replay["q_rfs"][group]))])
        chosen_rfs.append(float(replay["q_rfs"][chosen_index]))
        chosen_advantage.append(float(replay["advantage"][chosen_index]))
        base_rfs.append(float(replay["base_rfs"][base_index]))
        oracle_rfs.append(float(replay["q_rfs"][oracle_index]))
        oracle_hits += int(chosen_index == oracle_index)
        changed += int(chosen_index != base_index)
        helpful += int(replay["advantage"][chosen_index] > 1e-9)
        harmful += int(replay["advantage"][chosen_index] < -1e-9)
    count = max(len(groups), 1)
    return {
        "groups": float(len(groups)),
        "chosen_mean_rfs": float(np.mean(chosen_rfs)),
        "base_mean_rfs": float(np.mean(base_rfs)),
        "oracle_mean_rfs": float(np.mean(oracle_rfs)),
        "chosen_mean_advantage": float(np.mean(chosen_advantage)),
        "oracle_hit_rate": float(oracle_hits / count),
        "changed_groups": float(changed),
        "helpful_groups": float(helpful),
        "harmful_groups": float(harmful),
    }


def _selection_key(decision: dict[str, float], rmse: float) -> tuple[float, float, float, float]:
    groups = max(float(decision["groups"]), 1.0)
    changed_fraction = float(decision["changed_groups"]) / groups
    harmful_fraction = float(decision["harmful_groups"]) / groups
    sparse_score = (
        float(decision["chosen_mean_advantage"]) - 0.08 * changed_fraction - 0.45 * harmful_fraction
    )
    return sparse_score, -harmful_fraction, -changed_fraction, -rmse if np.isfinite(rmse) else -1e9


def _evaluate(
    model: QNet,
    replay: dict[str, Any],
    train_groups: list[np.ndarray],
    validation_groups: list[np.ndarray],
) -> dict[str, Any]:
    prediction = _predict_all(model, replay)
    train_indices = np.concatenate(train_groups)
    validation_indices = np.concatenate(validation_groups)
    train_rmse, train_mae = _eval_rows(model, replay, train_indices)
    validation_rmse, validation_mae = _eval_rows(model, replay, validation_indices)
    return {
        "train_rmse": train_rmse,
        "train_mae": train_mae,
        "val_rmse": validation_rmse,
        "val_mae": validation_mae,
        "train_decision": _decision_eval(prediction, replay, train_groups),
        "val_decision": _decision_eval(prediction, replay, validation_groups),
    }


def _mixed_decision(
    d2: dict[str, float], d1: dict[str, float], beta: float = 0.4
) -> dict[str, float]:
    mass = float(d2["groups"]) + beta * float(d1["groups"])
    return {
        "groups": mass,
        "chosen_mean_advantage": (
            float(d2["groups"]) * float(d2["chosen_mean_advantage"])
            + beta * float(d1["groups"]) * float(d1["chosen_mean_advantage"])
        )
        / mass,
        "harmful_groups": float(d2["harmful_groups"]) + beta * float(d1["harmful_groups"]),
        "changed_groups": float(d2["changed_groups"]) + beta * float(d1["changed_groups"]),
    }


def train_member(
    d1_path: str | Path,
    output_path: str | Path,
    seed: int,
    d2_path: str | Path | None = None,
    teacher_path: str | Path | None = None,
    epochs: int = 180,
    device: str | None = None,
) -> dict[str, Any]:
    d1 = _load_replay(d1_path)
    d2 = _load_replay(d2_path) if d2_path else None
    target_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    train_scenes, validation_scenes = _split(d1["scene_ids"], seed)
    if teacher_path:
        teacher = torch.load(teacher_path, map_location="cpu", weights_only=False)
        normalization = teacher["normalization"]
        model_config = teacher["model_config"]
        model = QNet(**model_config).to(target_device)
        model.load_state_dict(teacher["model_state"], strict=True)
        train_scenes = set(teacher["split"]["train_scenes"])
        validation_scenes = set(teacher["split"]["val_scenes"])
    else:
        train_mask = np.asarray([value in train_scenes for value in d1["scene_ids"]])
        scene_mean, scene_std = _normalization(d1["scene"][train_mask])
        state_mean, state_std = _normalization(d1["state"][train_mask])
        action_mean, action_std = _normalization(d1["action"][train_mask])
        target_mean = float(d1["target"][train_mask].mean())
        target_std = max(float(d1["target"][train_mask].std()), 1e-6)
        normalization = {
            "scene_mean": scene_mean,
            "scene_std": scene_std,
            "scene_feature_mode": "full",
            "scene_original_dim": 1,
            "scene_feature_dim": 1,
            "state_mean": state_mean,
            "state_std": state_std,
            "state_original_dim": 293,
            "state_indices": list(STATE_INDICES),
            "state_feature_groups": ["command", "step_time", "base_prev", "geometry", "stats"],
            "action_mean": action_mean,
            "action_std": action_std,
            "target_mean": target_mean,
            "target_std": target_std,
            "target_name": "regularized_advantage",
            "target_meta": {
                "source_target": "advantage",
                "change_cost": 0.08,
                "magnitude_cost": 0.02,
                "base_eps": 1e-6,
                "target_clip_min": -4.0,
                "target_clip_max": 4.0,
            },
        }
        model_config = {"scene_dim": 1, "state_dim": 37, "hidden_dim": 192, "scene_proj_dim": 16}
        model = QNet(**model_config).to(target_device)
    _tensorize(d1, normalization, target_device)
    d1["normalization"] = normalization
    if d2 is not None:
        _tensorize(d2, normalization, target_device)
        d2["normalization"] = normalization
    train_groups_d1 = [group for group in d1["groups"] if d1["scene_ids"][group[0]] in train_scenes]
    validation_groups_d1 = [
        group for group in d1["groups"] if d1["scene_ids"][group[0]] in validation_scenes
    ]
    train_groups_d2 = (
        [group for group in d2["groups"] if d2["scene_ids"][group[0]] in train_scenes] if d2 else []
    )
    validation_groups_d2 = (
        [group for group in d2["groups"] if d2["scene_ids"][group[0]] in validation_scenes]
        if d2
        else []
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00045, weight_decay=0.0005)
    rng = np.random.default_rng(seed)
    best_state, best_key, best_epoch, history = None, None, None, []
    for epoch in range(1, epochs + 1):
        order_d1 = rng.permutation(len(train_groups_d1))
        order_d2 = rng.permutation(len(train_groups_d2)) if d2 is not None else None
        losses = []
        model.train()
        for start in range(0, len(order_d1), 64):
            chosen_d1 = order_d1[start : start + 64]
            loss_d1 = _batch_loss(model, d1, [train_groups_d1[index] for index in chosen_d1])
            if d2 is None:
                loss = loss_d1
            else:
                assert order_d2 is not None
                chosen_d2 = order_d2[start : start + 64]
                loss_d2 = _batch_loss(model, d2, [train_groups_d2[index] for index in chosen_d2])
                loss = loss_d2 + 0.4 * loss_d1
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.item()))
        evaluation_d1 = _evaluate(model, d1, train_groups_d1, validation_groups_d1)
        if d2 is None:
            decision = evaluation_d1["val_decision"]
            selection_rmse = evaluation_d1["val_rmse"]
            row = {
                "epoch": epoch,
                "loss": float(np.mean(losses)),
                "train_rmse": evaluation_d1["train_rmse"],
                "val_rmse": evaluation_d1["val_rmse"],
                "val_chosen_mean_advantage": decision["chosen_mean_advantage"],
                "val_harmful_groups": decision["harmful_groups"],
            }
        else:
            evaluation_d2 = _evaluate(model, d2, train_groups_d2, validation_groups_d2)
            decision = _mixed_decision(evaluation_d2["val_decision"], evaluation_d1["val_decision"])
            selection_rmse = float(
                np.sqrt(
                    (evaluation_d2["val_rmse"] ** 2 + 0.4 * evaluation_d1["val_rmse"] ** 2) / 1.4
                )
            )
            row = {
                "epoch": epoch,
                "loss": float(np.mean(losses)),
                "d2_val_rmse": evaluation_d2["val_rmse"],
                "d1_val_rmse": evaluation_d1["val_rmse"],
                "mixed_val_rmse": selection_rmse,
                "d2_val_chosen_mean_advantage": evaluation_d2["val_decision"][
                    "chosen_mean_advantage"
                ],
                "d1_val_chosen_mean_advantage": evaluation_d1["val_decision"][
                    "chosen_mean_advantage"
                ],
                "mixed_val_chosen_mean_advantage": decision["chosen_mean_advantage"],
                "d2_val_harmful_groups": evaluation_d2["val_decision"]["harmful_groups"],
                "d1_val_harmful_groups": evaluation_d1["val_decision"]["harmful_groups"],
            }
        history.append(row)
        key = _selection_key(decision, selection_rmse)
        if best_key is None or key > best_key:
            best_key, best_epoch, best_state = key, epoch, deepcopy(model.state_dict())
    if best_state is not None:
        model.load_state_dict(best_state)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state": model.state_dict(),
        "model_config": model_config,
        "normalization": normalization,
        "split": {
            "train_scenes": sorted(train_scenes),
            "val_scenes": sorted(validation_scenes),
            "scene_bootstrap": {"enabled": False},
        },
        "train_config": {
            "target": "regularized_advantage",
            "change_cost": 0.08,
            "magnitude_cost": 0.02,
            "target_clip_min": -4.0,
            "target_clip_max": 4.0,
            "epochs": epochs,
            "group_batch_size": 64,
            "lr": 0.00045,
            "weight_decay": 0.0005,
            "pointwise_weight": 0.45,
            "ranking_weight": 0.35,
            "ranking_gap_power": 0.5,
            "listwise_weight": 0.85,
            "listwise_temperature": 0.25,
            "selection_objective": "sparse",
            "selection_change_penalty": 0.08,
            "selection_harm_penalty": 0.45,
            "seed": seed,
        },
        "target_meta": normalization["target_meta"],
        "decision_config": {
            "threshold": None,
            "action_penalty": 0.0,
            "relative_to_base": False,
            "ensemble_std_penalty": 0.0,
            "max_nonbase_steps": None,
        },
        "lineage": {
            "method": "Q2B04" if d2_path else "Q1Argmax",
            "objective": "L_D2 + 0.4 * L_D1" if d2_path else "L_D1",
            "d1_sha256": sha256_file(d1_path),
            "d2_sha256": sha256_file(d2_path) if d2_path else None,
            "teacher_sha256": sha256_file(teacher_path) if teacher_path else None,
        },
    }
    torch.save(checkpoint, output)
    summary = {
        "checkpoint": str(output),
        "seed": seed,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_key": list(best_key) if best_key else None,
        "history": history,
    }
    write_json(output.with_name(f"{output.stem}_train_summary.json"), summary)
    return summary


def train_ensemble(
    stage: str,
    d1_path: str | Path,
    output_dir: str | Path,
    d2_path: str | Path | None = None,
    q1_dir: str | Path | None = None,
    epochs: int = 180,
    device: str | None = None,
) -> list[dict[str, Any]]:
    if stage == "q2" and (d2_path is None or q1_dir is None):
        raise ValueError("Q2 training requires --d2 and --q1-dir")
    validate_replay(d1_path, strict=True)
    if d2_path is not None:
        validate_replay(d2_path, strict=True)
        d1_scenes = set(_load_replay(d1_path)["scene_ids"].tolist())
        d2_scenes = set(_load_replay(d2_path)["scene_ids"].tolist())
        if d1_scenes != d2_scenes:
            raise ValueError("D1 and D2 must contain the same 120 scenes")
    summaries = []
    for index, seed in enumerate(ENSEMBLE_SEEDS):
        teacher = Path(q1_dir) / f"seed{index}.pt" if q1_dir else None
        summaries.append(
            train_member(
                d1_path,
                Path(output_dir) / f"seed{index}.pt",
                seed,
                d2_path=d2_path,
                teacher_path=teacher,
                epochs=epochs,
                device=device,
            )
        )
    write_json(
        Path(output_dir) / "train_manifest.json",
        {
            "stage": stage,
            "members": summaries,
        },
    )
    return summaries
