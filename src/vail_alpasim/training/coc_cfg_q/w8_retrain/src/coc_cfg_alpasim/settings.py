"""Filesystem configuration; importing this module never creates directories."""

from __future__ import annotations

import json
import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
SOURCE_RELEASE_ROOT = PACKAGE_ROOT.parents[1]
RELEASE_ROOT = (
    SOURCE_RELEASE_ROOT
    if (SOURCE_RELEASE_ROOT / "configs" / "default.json").is_file()
    else PACKAGE_ROOT / "_release"
)
CODE_ROOT = PACKAGE_ROOT / "pipeline"
REFERENCE_SRC = PACKAGE_ROOT / "_vendor"
CONFIG_PATH = (
    Path(os.environ.get("COC_CFG_CONFIG", RELEASE_ROOT / "configs" / "default.json"))
    .expanduser()
    .resolve()
)


def read_settings(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    allowed = {
        "work_dir",
        "scenes_dir",
        "scene_manifest",
        "coc_dir",
        "coc_validation",
        "model_id",
        "model_revision",
        "gpu_uuid",
    }
    if not isinstance(value, dict) or set(value) != allowed:
        raise ValueError(f"Config must contain exactly {sorted(allowed)}: {path}")
    for key in ("work_dir", "scenes_dir", "scene_manifest", "coc_dir", "coc_validation"):
        raw = Path(value[key]).expanduser()
        value[key] = (raw if raw.is_absolute() else path.parent / raw).resolve()
    if value["work_dir"] == Path("/") or value["work_dir"] == Path.home():
        raise ValueError("work_dir must be a dedicated run directory")
    # Outputs and protected inputs must not share a directory tree.
    for key in ("scenes_dir", "scene_manifest", "coc_dir", "coc_validation"):
        target = value[key]
        if target.is_relative_to(value["work_dir"]) or value["work_dir"].is_relative_to(target):
            raise ValueError(f"{key} must be outside the writable work_dir")
    for source in (PACKAGE_ROOT, RELEASE_ROOT / "checkpoints"):
        if source.is_relative_to(value["work_dir"]) or value["work_dir"].is_relative_to(source):
            raise ValueError("work_dir must not contain package code or release checkpoints")
    return value


SETTINGS = read_settings(CONFIG_PATH)
WORK_ROOT = SETTINGS["work_dir"]
SCENE_ROOT = SETTINGS["scenes_dir"]
SCENE_MANIFEST = SETTINGS["scene_manifest"]
COC_ROOT = SETTINGS["coc_dir"]
COC_VALIDATION = SETTINGS["coc_validation"]
MODEL_ID = SETTINGS["model_id"]
MODEL_REVISION = SETTINGS["model_revision"]
EXPECTED_GPU_UUID = SETTINGS["gpu_uuid"] or os.environ.get("CUDA_VISIBLE_DEVICES", "")
