"""Frozen constants for the released Q2B04 protocol."""

from __future__ import annotations

from pathlib import Path

METHOD_NAME = "Q2B04"
MODEL_ID = "nvidia/Alpamayo-1.5-10B"
ACTION_VALUES = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
ACTION_PENALTY = 0.04
ANCHOR_WEIGHT = 1.0
NUM_DIFFUSION_STEPS = 10
DIFFUSION_SEEDS = (42, 123)
ENSEMBLE_SEEDS = (42, 1042, 2042, 3042)
STATE_INDICES = tuple(range(13)) + tuple(range(269, 293))
TRAIN_SCENES = 120
EVAL_SCENES = 358
REPLAY_GROUPS = 2_400
REPLAY_ROWS = 16_800

_SOURCE_RELEASE_ROOT = Path(__file__).resolve().parents[2]
_WHEEL_RELEASE_ROOT = Path(__file__).resolve().parent / "_release"
PACKAGE_ROOT = (
    _SOURCE_RELEASE_ROOT
    if (_SOURCE_RELEASE_ROOT / "provenance" / "manifest.json").is_file()
    else _WHEEL_RELEASE_ROOT
)
DEFAULT_CONFIG = PACKAGE_ROOT / "configs" / "q2b04.yaml"
DEFAULT_STOP_PARAMS = PACKAGE_ROOT / "configs" / "stop_clamp.json"
DEFAULT_SPLITS = PACKAGE_ROOT / "splits"
DEFAULT_CHECKPOINTS = PACKAGE_ROOT / "checkpoints"
