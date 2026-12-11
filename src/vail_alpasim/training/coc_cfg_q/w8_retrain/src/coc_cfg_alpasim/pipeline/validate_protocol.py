#!/usr/bin/env python3
"""Independently validate frozen GT-timed CoC-CFG split files."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .prepare_protocol import (
    COC_ROOT,
    COMMANDS,
    EVAL_QUOTA,
    EXPERIMENT_ROOT,
    OUTPUT,
    Q_TRAIN_QUOTA,
    Q_VALIDATION_QUOTA,
    SCENE_MANIFEST,
    TRAIN_QUOTA,
    sha256,
)


EXPECTED = {
    "train120": (120, TRAIN_QUOTA),
    "q_train90": (90, Q_TRAIN_QUOTA),
    "q_validation30": (30, Q_VALIDATION_QUOTA),
    "eval358": (358, EVAL_QUOTA),
    "reserve438": (438, {"Go Straight": 438, "Turn Left": 0, "Turn Right": 0}),
}


def read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    protocol = json.loads(OUTPUT.read_text(encoding="utf-8"))
    scene_manifest = json.loads(SCENE_MANIFEST.read_text(encoding="utf-8"))
    by_id = {row["scene_id"]: row for row in scene_manifest["scenes"]}
    split_ids: dict[str, list[str]] = {}
    distributions: dict[str, dict[str, int]] = {}
    for name, (count, expected_distribution) in EXPECTED.items():
        entry = protocol["files"][name]
        path = Path(entry["path"])
        ids = read_ids(path)
        if len(ids) != count or len(ids) != len(set(ids)):
            raise AssertionError(f"{name} size/uniqueness mismatch")
        if entry["sha256"] != sha256(path) or any(scene_id not in by_id for scene_id in ids):
            raise AssertionError(f"{name} hash/membership mismatch")
        counts = Counter(by_id[scene_id]["command"] for scene_id in ids)
        observed = {command: counts[command] for command in COMMANDS}
        if observed != expected_distribution:
            raise AssertionError(f"{name} distribution mismatch: {observed}")
        split_ids[name] = ids
        distributions[name] = observed

    train = set(split_ids["train120"])
    q_train = set(split_ids["q_train90"])
    q_validation = set(split_ids["q_validation30"])
    evaluation = set(split_ids["eval358"])
    reserve = set(split_ids["reserve438"])
    if q_train | q_validation != train or q_train & q_validation:
        raise AssertionError("Q train/validation does not partition train120")
    if train & evaluation or train & reserve or evaluation & reserve:
        raise AssertionError("top-level split overlap")
    if train | evaluation | reserve != set(by_id):
        raise AssertionError("top-level split does not cover all 916 Scenes")
    if len({by_id[scene_id]["source_scene_id"] for scene_id in set(by_id)}) != 916:
        raise AssertionError("source CLIP duplication")
    for scene_id in set(by_id):
        record = json.loads((COC_ROOT / f"{scene_id}.json").read_text(encoding="utf-8"))
        if not str(record.get("coc_text", "")).strip():
            raise AssertionError(f"empty CoC: {scene_id}")

    report = {
        "schema": "nurec_2601_gt_timed_command_coc_cfg_protocol_validation_v1",
        "status": "valid",
        "scene_count": 916,
        "unique_source_clips": 916,
        "empty_coc_count": 0,
        "split_distributions": distributions,
        "q_train_validation_partition_train120": True,
        "top_level_partitions_all_916": True,
        "prior_experiment_usage_is_not_a_split_constraint": True,
        "reporting_contract": protocol["reporting_contract"],
        "protocol": str(OUTPUT.resolve()),
        "protocol_sha256": sha256(OUTPUT),
    }
    report_path = EXPERIMENT_ROOT / "outputs" / "protocol_validation.json"
    from .prepare_protocol import atomic_json

    atomic_json(report_path, report)
    print("protocol validation valid: all 916 Scenes partitioned without CLIP leakage", flush=True)


if __name__ == "__main__":
    main()
