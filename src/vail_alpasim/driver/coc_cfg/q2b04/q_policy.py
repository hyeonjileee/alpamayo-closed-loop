"""Exact scalar-Q architecture, feature builder, and Q2B04 ensemble selector."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn

from .constants import ACTION_PENALTY, ACTION_VALUES, ANCHOR_WEIGHT, STATE_INDICES


class QNet(nn.Module):
    def __init__(
        self, scene_dim: int, state_dim: int, hidden_dim: int, scene_proj_dim: int
    ) -> None:
        super().__init__()
        self.scene_proj = nn.Sequential(
            nn.Linear(scene_dim, scene_proj_dim), nn.LayerNorm(scene_proj_dim), nn.GELU()
        )
        self.net = nn.Sequential(
            nn.Linear(scene_proj_dim + state_dim + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, scene: torch.Tensor, state: torch.Tensor, action: torch.Tensor
    ) -> torch.Tensor:
        return self.net(torch.cat([self.scene_proj(scene), state, action], dim=-1)).squeeze(-1)


def _command_one_hot(command: str) -> np.ndarray:
    return np.asarray(
        [command == "Go Straight", command == "Turn Left", command == "Turn Right"],
        dtype=np.float32,
    )


def _flat_128(value: torch.Tensor) -> np.ndarray:
    array = value.detach().float().reshape(-1).cpu().numpy().astype(np.float32)
    return array[:128] if array.size >= 128 else np.pad(array, (0, 128 - array.size))


def _stats(value: torch.Tensor) -> np.ndarray:
    flat = value.detach().float().reshape(-1)
    return np.asarray(
        [
            flat.mean(),
            flat.std(unbiased=False),
            flat.square().mean().sqrt(),
            flat.abs().amax(),
            flat.amin(),
            flat.amax(),
        ],
        dtype=np.float32,
    )


def _cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    lhs, rhs = left.detach().float().reshape(-1), right.detach().float().reshape(-1)
    denominator = float(lhs.norm() * rhs.norm())
    return 0.0 if denominator <= 1e-12 else float(torch.dot(lhs, rhs) / denominator)


def make_state(
    command: str,
    step_idx: int,
    n_steps: int,
    t_value: float,
    dt_value: float,
    base_weight: float,
    previous_weight: float,
    x: torch.Tensor,
    v_coc: torch.Tensor,
    v_prompt: torch.Tensor,
) -> np.ndarray:
    difference = v_coc - v_prompt
    scalars = np.asarray(
        [
            step_idx,
            step_idx / max(n_steps - 1, 1),
            t_value,
            dt_value,
            (n_steps - step_idx - 1) / max(n_steps, 1),
            base_weight,
            previous_weight,
            base_weight - previous_weight,
            _cosine(v_coc, v_prompt),
            _cosine(difference, x),
        ],
        dtype=np.float32,
    )
    return np.concatenate(
        [
            _command_one_hot(command),
            scalars,
            _flat_128(x),
            _flat_128(difference),
            _stats(x),
            _stats(v_coc),
            _stats(v_prompt),
            _stats(difference),
        ]
    ).astype(np.float32)


@dataclass
class QMember:
    model: QNet
    normalization: dict
    path: Path


def load_member(path: str | Path, device: str | torch.device = "cpu") -> QMember:
    path = Path(path).resolve()
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = {
        name: int(checkpoint["model_config"][name])
        for name in ("scene_dim", "state_dim", "hidden_dim", "scene_proj_dim")
    }
    model = QNet(**config).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    return QMember(model=model, normalization=checkpoint["normalization"], path=path)


class QEnsemblePolicy:
    """Select `argmax_w(mean_4_Q(state,w) - 0.04 * abs(w-1))`."""

    def __init__(
        self,
        checkpoints: Iterable[str | Path],
        device: str | torch.device = "cpu",
        actions: Iterable[float] = ACTION_VALUES,
        action_penalty: float = ACTION_PENALTY,
    ) -> None:
        self.device = torch.device(device)
        self.members = [load_member(path, self.device) for path in checkpoints]
        if not self.members:
            raise ValueError("At least one Q checkpoint is required")
        self.actions = np.asarray(list(actions), dtype=np.float32)
        self.action_penalty = float(action_penalty)
        self.previous_weight = float(ANCHOR_WEIGHT)
        # Each member was trained with its own scene-level 90/30 split.  The
        # four normalization records are therefore intentionally different.
        # Normalize independently before running each head.

    @property
    def normalization(self) -> dict:
        return self.members[0].normalization

    def predict(self, scene_feature: float, raw_state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raw = np.asarray(raw_state, dtype=np.float32).reshape(-1)
        rows = []
        with torch.no_grad():
            for member in self.members:
                norm = member.normalization
                indices = np.asarray(norm.get("state_indices", STATE_INDICES), dtype=np.int64)
                state = raw[indices][None]
                scene = np.asarray([[scene_feature]], dtype=np.float32)
                action = self.actions[:, None]
                scene = (scene - np.asarray(norm["scene_mean"])) / np.asarray(norm["scene_std"])
                state = (state - np.asarray(norm["state_mean"])) / np.asarray(norm["state_std"])
                action = (action - np.asarray(norm["action_mean"])) / np.asarray(norm["action_std"])
                scene_t = torch.from_numpy(
                    np.repeat(scene, len(self.actions), axis=0).astype(np.float32)
                ).to(self.device)
                state_t = torch.from_numpy(
                    np.repeat(state, len(self.actions), axis=0).astype(np.float32)
                ).to(self.device)
                action_t = torch.from_numpy(action.astype(np.float32)).to(self.device)
                prediction = member.model(scene_t, state_t, action_t).cpu().numpy()
                prediction = prediction * float(member.normalization["target_std"]) + float(
                    member.normalization["target_mean"]
                )
                rows.append(prediction)
        member_q = np.stack(rows).astype(np.float32)
        return member_q.mean(axis=0), member_q.std(axis=0)

    def select(self, scene_feature: float, raw_state: np.ndarray) -> tuple[float, dict]:
        mean_q, std_q = self.predict(scene_feature, raw_state)
        score = mean_q - self.action_penalty * np.abs(self.actions - ANCHOR_WEIGHT)
        index = int(np.argmax(score))
        selected = float(self.actions[index])
        self.previous_weight = selected
        return selected, {
            "selected_weight": selected,
            "q_mean": mean_q.astype(float).tolist(),
            "q_std": std_q.astype(float).tolist(),
            "score": score.astype(float).tolist(),
        }


def checkpoint_paths(directory: str | Path) -> list[Path]:
    root = Path(directory)
    direct = sorted(root.glob("seed*.pt"))
    return direct or sorted(root.glob("seed*/q_model.pt"))
