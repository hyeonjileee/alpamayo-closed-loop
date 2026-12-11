"""Validate the completed command-conditioned NuRec Q1 ensemble."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from .common import atomic_json, sha256, utc_now
from .train_q1 import (
    CHECKPOINT_SELECTION,
    DEFAULT_OUTPUT,
    TARGET_CONTRACT,
    TRAIN_QUOTA,
    VALIDATION_QUOTA,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest_path = args.checkpoints / "experiment_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if manifest.get("status") != "complete":
        errors.append("manifest is not complete")
    if manifest.get("target_contract") != TARGET_CONTRACT:
        errors.append("target contract mismatch")
    if manifest.get("checkpoint_selection") != CHECKPOINT_SELECTION:
        errors.append("checkpoint selection mismatch")
    if manifest.get("inference", {}).get("action_penalty") != 0.0:
        errors.append("inference action penalty is not zero")

    for member in manifest.get("member_split", {}).get("members", []):
        if member["train_command_counts"] != TRAIN_QUOTA:
            errors.append(f"member {member['member_index']} train quota mismatch")
        if member["validation_command_counts"] != VALIDATION_QUOTA:
            errors.append(f"member {member['member_index']} validation quota mismatch")

    checkpoints = sorted(args.checkpoints.glob("seed*.pt"))
    if len(checkpoints) != 4:
        errors.append(f"checkpoint count={len(checkpoints)}")
    expected_hashes = manifest.get("checkpoint_sha256", [])
    for index, path in enumerate(checkpoints):
        if index >= len(expected_hashes) or sha256(path) != expected_hashes[index]:
            errors.append(f"checkpoint hash mismatch: {path.name}")
            continue
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        normalization = checkpoint.get("normalization", {})
        contract = checkpoint.get("experiment_contract", {})
        if normalization.get("scene_feature_mode") != "raw_perplexity":
            errors.append(f"{path.name}: scene feature mode mismatch")
        if normalization.get("target_meta") != TARGET_CONTRACT:
            errors.append(f"{path.name}: target metadata mismatch")
        if contract.get("target_contract") != TARGET_CONTRACT:
            errors.append(f"{path.name}: experiment target mismatch")
        if checkpoint.get("decision_config", {}).get("action_penalty") != 0.0:
            errors.append(f"{path.name}: inference penalty mismatch")
        expected_member = manifest["member_split"]["members"][index]
        if checkpoint["split"]["train_scenes"] != expected_member["train_scene_ids"]:
            errors.append(f"{path.name}: train split mismatch")
        if checkpoint["split"]["val_scenes"] != expected_member["validation_scene_ids"]:
            errors.append(f"{path.name}: validation split mismatch")

    report = {
        "schema": "nurec_gt_timed_command_q1_validation_v1",
        "status": "valid" if not errors else "invalid",
        "validated_at": utc_now(),
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha256(manifest_path),
        "members": len(checkpoints),
        "target_contract": TARGET_CONTRACT,
        "checkpoint_selection": CHECKPOINT_SELECTION,
        "inference_action_penalty": 0.0,
        "errors": errors,
    }
    atomic_json(args.checkpoints / "validation.json", report)
    print(json.dumps(report, indent=2), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
