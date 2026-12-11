#!/usr/bin/env python3
"""Freeze command-stratified train/validation/eval splits for GT-timed CoC-CFG."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


from ..settings import (
    WORK_ROOT as EXPERIMENT_ROOT,
    SCENE_ROOT,
    SCENE_MANIFEST,
    COC_ROOT,
    COC_VALIDATION,
)

SPLIT_ROOT = EXPERIMENT_ROOT / "splits"
OUTPUT = EXPERIMENT_ROOT / "outputs" / "protocol.json"
PROTOCOL_SEED = 260903
COMMANDS = ("Go Straight", "Turn Left", "Turn Right")
TOTAL_COUNTS = {"Go Straight": 846, "Turn Left": 29, "Turn Right": 41}
TRAIN_QUOTA = {"Go Straight": 80, "Turn Left": 17, "Turn Right": 23}
Q_TRAIN_QUOTA = {"Go Straight": 60, "Turn Left": 13, "Turn Right": 17}
Q_VALIDATION_QUOTA = {"Go Straight": 20, "Turn Left": 4, "Turn Right": 6}
EVAL_QUOTA = {"Go Straight": 328, "Turn Left": 12, "Turn Right": 18}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_text(path: Path, value: str) -> None:
    resolved = path.resolve()
    resolved.relative_to(EXPERIMENT_ROOT.resolve())
    resolved.parent.mkdir(parents=True, exist_ok=True)
    temporary = resolved.parent / f".{resolved.name}.tmp-{os.getpid()}"
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, resolved)


def atomic_json(path: Path, payload: object) -> None:
    atomic_text(
        path,
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )


def rank(scene_id: str, namespace: str) -> str:
    return hashlib.sha256(f"{PROTOCOL_SEED}:{namespace}:{scene_id}".encode("utf-8")).hexdigest()


def distribution(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(str(row["command"]) for row in rows)
    return {command: counts[command] for command in COMMANDS}


def write_ids(name: str, rows: list[dict[str, Any]]) -> Path:
    path = SPLIT_ROOT / name
    atomic_text(path, "\n".join(sorted(str(row["scene_id"]) for row in rows)) + "\n")
    return path


def main() -> None:
    scene_manifest = json.loads(SCENE_MANIFEST.read_text(encoding="utf-8"))
    coc_validation = json.loads(COC_VALIDATION.read_text(encoding="utf-8"))
    if not (
        scene_manifest.get("status") == "complete"
        and int(scene_manifest.get("complete", -1)) == 916
        and coc_validation.get("status") == "valid"
        and int(coc_validation.get("valid", -1)) == 916
        and int(coc_validation.get("errors", -1)) == 0
        and int(coc_validation.get("empty_coc_count", -1)) == 0
        and int(coc_validation.get("load_coc_usable_count", -1)) == 916
    ):
        raise RuntimeError("Scene or CoC/PPL source is not fully usable")

    rows = list(scene_manifest["scenes"])
    if len(rows) != 916 or distribution(rows) != TOTAL_COUNTS:
        raise RuntimeError("source Scene count/distribution mismatch")
    if len({row["source_scene_id"] for row in rows}) != 916:
        raise RuntimeError("source CLIP IDs are not unique")
    for row in rows:
        # Rebind exported Scene paths without altering the source manifest.
        row["npz"] = str((SCENE_ROOT / f"{row['scene_id']}.npz").resolve())
        record_path = COC_ROOT / f"{row['scene_id']}.json"
        record = json.loads(record_path.read_text(encoding="utf-8"))
        ppl = float(record["perplexity"])
        if not (
            record.get("status") == "complete"
            and record.get("scene_id") == row["scene_id"]
            and record.get("q_command") == row["command"]
            and str(record.get("coc_text", "")).strip()
            and record.get("same_generation_coc_and_ppl") is True
            and math.isfinite(ppl)
            and ppl > 0
        ):
            raise RuntimeError(f"unusable CoC/PPL record: {record_path}")
        row["coc_record"] = str(record_path.resolve())
        row["coc_record_sha256"] = sha256(record_path)
        row["perplexity"] = ppl

    eval_rows: list[dict[str, Any]] = []
    for command in COMMANDS:
        candidates = sorted(
            [row for row in rows if row["command"] == command],
            key=lambda row: rank(str(row["scene_id"]), "eval"),
        )
        eval_rows.extend(candidates[: EVAL_QUOTA[command]])
    eval_ids = {row["scene_id"] for row in eval_rows}

    train_rows: list[dict[str, Any]] = []
    for command in COMMANDS:
        candidates = sorted(
            [row for row in rows if row["command"] == command and row["scene_id"] not in eval_ids],
            key=lambda row: rank(str(row["scene_id"]), "train"),
        )
        train_rows.extend(candidates[: TRAIN_QUOTA[command]])
    train_ids = {row["scene_id"] for row in train_rows}

    q_train_rows: list[dict[str, Any]] = []
    q_validation_rows: list[dict[str, Any]] = []
    for command in COMMANDS:
        candidates = sorted(
            [row for row in train_rows if row["command"] == command],
            key=lambda row: rank(str(row["scene_id"]), "q_split"),
        )
        cutoff = Q_TRAIN_QUOTA[command]
        q_train_rows.extend(candidates[:cutoff])
        q_validation_rows.extend(candidates[cutoff:])

    reserve_rows = [
        row for row in rows if row["scene_id"] not in train_ids and row["scene_id"] not in eval_ids
    ]
    partitions = [train_rows, eval_rows, reserve_rows]
    partition_ids = [{row["scene_id"] for row in part} for part in partitions]
    if any(partition_ids[i] & partition_ids[j] for i in range(3) for j in range(i + 1, 3)):
        raise AssertionError("split overlap")
    if set.union(*partition_ids) != {row["scene_id"] for row in rows}:
        raise AssertionError("split partition is incomplete")
    if (
        len(train_rows) != 120
        or len(q_train_rows) != 90
        or len(q_validation_rows) != 30
        or len(eval_rows) != 358
        or len(reserve_rows) != 438
        or distribution(train_rows) != TRAIN_QUOTA
        or distribution(q_train_rows) != Q_TRAIN_QUOTA
        or distribution(q_validation_rows) != Q_VALIDATION_QUOTA
        or distribution(eval_rows) != EVAL_QUOTA
        or distribution(reserve_rows) != {"Go Straight": 438, "Turn Left": 0, "Turn Right": 0}
    ):
        raise AssertionError("split size/distribution mismatch")
    paths = {
        "train120": write_ids("train120.txt", train_rows),
        "q_train90": write_ids("q_train90.txt", q_train_rows),
        "q_validation30": write_ids("q_validation30.txt", q_validation_rows),
        "eval358": write_ids("eval358.txt", eval_rows),
        "reserve438": write_ids("reserve438.txt", reserve_rows),
    }
    payload = {
        "schema": "nurec_2601_gt_timed_command_coc_cfg_protocol_v1",
        "status": "complete",
        "created_at": utc_now(),
        "protocol_seed": PROTOCOL_SEED,
        "source": {
            "scene_manifest": str(SCENE_MANIFEST.resolve()),
            "scene_manifest_sha256": sha256(SCENE_MANIFEST),
            "coc_validation": str(COC_VALIDATION.resolve()),
            "coc_validation_sha256": sha256(COC_VALIDATION),
            "scene_count": 916,
            "unique_source_clips": 916,
            "empty_coc_count": 0,
            "load_coc_usable_count": 916,
        },
        "method": {
            "ranking": "SHA256(protocol_seed:namespace:scene_id)",
            "stratification": "q_command",
            "leakage_unit": "source_scene_id (NuRec source CLIP)",
            "eval_selected_first": True,
            "prior_experiment_usage_is_not_a_split_constraint": True,
            "only_current_protocol_leakage_is_forbidden": True,
        },
        "splits": {
            "train120": {"count": 120, "distribution": distribution(train_rows)},
            "q_train90": {"count": 90, "distribution": distribution(q_train_rows)},
            "q_validation30": {
                "count": 30,
                "distribution": distribution(q_validation_rows),
            },
            "eval358": {
                "count": 358,
                "distribution": distribution(eval_rows),
            },
            "reserve438": {
                "count": 438,
                "distribution": distribution(reserve_rows),
            },
        },
        "reporting_contract": {
            "per_command_means_required": ["Go Straight", "Turn Left", "Turn Right"],
            "overall_micro_mean_required": True,
            "command_macro_mean_required": True,
            "command_macro_definition": "unweighted mean of the three command-wise means",
            "deployment_weighted_mean_required": True,
            "deployment_weighted_definition": (
                "command-wise means weighted by full-set counts 846/29/41"
            ),
            "deployment_command_counts": TOTAL_COUNTS,
            "test_tuning_forbidden": True,
        },
        "files": {
            key: {"path": str(path.resolve()), "sha256": sha256(path)}
            for key, path in paths.items()
        },
        "train_scenes": sorted(train_rows, key=lambda row: row["scene_id"]),
        "eval_scenes": sorted(eval_rows, key=lambda row: row["scene_id"]),
    }
    atomic_json(OUTPUT, payload)
    print(
        "protocol complete: train120=80/17/23, q_train90=60/13/17, "
        "q_validation30=20/4/6, eval358=328/12/18, reserve438=438/0/0",
        flush=True,
    )


if __name__ == "__main__":
    main()
