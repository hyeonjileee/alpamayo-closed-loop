#!/usr/bin/env python3
"""CPU-safe command-aware adapter for the canonical 293-D Q state."""

from __future__ import annotations

import numpy as np
import torch
from .common import COMMAND_ONE_HOT
from coc_cfg_alpasim._vendor.q2b04.q_policy import make_state as canonical_make_state


def make_command_state(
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
    if command not in COMMAND_ONE_HOT:
        raise ValueError(f"unsupported Q command: {command!r}")
    state = canonical_make_state(
        command,
        step_idx,
        n_steps,
        t_value,
        dt_value,
        base_weight,
        previous_weight,
        x.detach().cpu(),
        v_coc.detach().cpu(),
        v_prompt.detach().cpu(),
    )
    if state.shape != (293,) or not np.isfinite(state).all():
        raise RuntimeError(f"invalid Q state: shape={state.shape}")
    expected = np.asarray(COMMAND_ONE_HOT[command], dtype=np.float32)
    if not np.array_equal(state[:3], expected):
        raise RuntimeError(
            f"Q command one-hot mismatch: {state[:3].tolist()} != {expected.tolist()}"
        )
    return state
