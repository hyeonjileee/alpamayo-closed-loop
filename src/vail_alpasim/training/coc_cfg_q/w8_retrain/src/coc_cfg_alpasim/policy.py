"""Supported loading API for the released Q1-Q4 policies (inference penalty zero)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ._vendor.q2b04.q_policy import QEnsemblePolicy
from .settings import RELEASE_ROOT


def load_policy(
    stage: str = "q3", *, checkpoint_dir: str | Path | None = None, device: str = "cpu"
) -> QEnsemblePolicy:
    if stage not in {"q1", "q2", "q3", "q4"}:
        raise ValueError(f"unknown stage: {stage}")
    root = Path(checkpoint_dir) if checkpoint_dir else RELEASE_ROOT / "checkpoints" / stage
    paths = [root / f"seed{i}.pt" for i in range(4)]
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError(f"Expected seed0.pt through seed3.pt in {root}")
    policy = QEnsemblePolicy(paths, device=device, action_penalty=0.0)
    for member in policy.members:
        meta = member.normalization.get("target_meta", {})
        if not (
            meta.get("anchor_weight") == 0.5
            and meta.get("lambda") == 0.01
            and meta.get("inference_action_penalty") == 0.0
            and member.normalization.get("scene_feature_mode") == "raw_perplexity"
        ):
            raise ValueError(f"Checkpoint has a different training contract: {member.path}")
    return policy


def choose_weight(
    policy: QEnsemblePolicy, raw_ppl: float, state_293: np.ndarray
) -> tuple[float, dict]:
    """Select one diffusion action using raw PPL and the canonical 293-D state."""
    state = np.asarray(state_293, dtype=np.float32)
    if not math.isfinite(raw_ppl) or raw_ppl <= 0:
        raise ValueError("raw_ppl must be positive and finite; do not apply log")
    if state.shape != (293,) or not np.isfinite(state).all():
        raise ValueError("Expected one finite 293-D raw state")
    return policy.select(float(raw_ppl), state)
