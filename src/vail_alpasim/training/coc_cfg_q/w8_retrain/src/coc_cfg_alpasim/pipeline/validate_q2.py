"""Validate Q2 lineage, inherited Q1 state, and training contracts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from .common import (
    PROTOCOL_PATH,
    atomic_json,
    ensure_jm_path,
    reward_contract,
    sha256,
    utc_now,
)
from .train_q1 import TARGET_CONTRACT, TRAIN_QUOTA, VALIDATION_QUOTA
from .train_q2 import (
    CHECKPOINT_SELECTION,
    DEFAULT_D1,
    DEFAULT_D2,
    DEFAULT_OUTPUT,
    DEFAULT_PREFLIGHT,
    OBJECTIVE_CONTRACT,
    Q2_SCHEMA,
    load_q1_contract,
    normalization_equal,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--d1", type=Path, default=DEFAULT_D1)
    parser.add_argument("--d2", type=Path, default=DEFAULT_D2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest_path = args.checkpoints / "experiment_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    preflight_path = ensure_jm_path(Path(manifest.get("preflight_path", DEFAULT_PREFLIGHT)))
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    q1_dir = Path(manifest.get("q1_dir", ""))
    errors: list[str] = []

    try:
        q1 = load_q1_contract(q1_dir, args.d1)
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        q1 = None
        errors.append(f"Q1 teacher contract invalid: {error}")

    expected_common = bool(
        manifest.get("schema") == Q2_SCHEMA
        and manifest.get("status") == "complete"
        and manifest.get("stage") == "q2"
        and manifest.get("d1_sha256") == sha256(args.d1)
        and manifest.get("d2_sha256") == sha256(args.d2)
        and manifest.get("d2_manifest_sha256") == sha256(args.d2.with_suffix(".manifest.json"))
        and manifest.get("d2_validation_sha256") == sha256(args.d2.with_suffix(".validation.json"))
        and manifest.get("protocol_sha256") == sha256(PROTOCOL_PATH)
        and manifest.get("reward") == reward_contract()
        and manifest.get("target_contract") == TARGET_CONTRACT
        and manifest.get("objective_contract") == OBJECTIVE_CONTRACT
        and manifest.get("checkpoint_selection") == CHECKPOINT_SELECTION
        and manifest.get("inference", {}).get("action_penalty") == 0.0
        and manifest.get("normalization") == "inherited unchanged from matching Q1 member"
        and manifest.get("preflight_sha256") == sha256(preflight_path)
        and manifest.get("data_firewall", {}).get("eval358_used") is False
        and manifest.get("data_firewall", {}).get("reserve438_used") is False
        and manifest.get("data_firewall", {}).get("post_hoc_fixed_weight_results_used") is False
        and preflight.get("status") == "valid"
        and preflight.get("d1_sha256") == sha256(args.d1)
        and preflight.get("d2_sha256") == sha256(args.d2)
        and preflight.get("target_contract") == TARGET_CONTRACT
        and preflight.get("objective_contract") == OBJECTIVE_CONTRACT
        and preflight.get("checkpoint_selection") == CHECKPOINT_SELECTION
    )
    if not expected_common:
        errors.append("Q2 manifest or preflight contract mismatch")

    if q1 is not None and (
        manifest.get("q1_manifest_sha256") != sha256(q1["manifest_path"])
        or manifest.get("q1_validation_sha256") != sha256(q1["validation_path"])
        or manifest.get("q1_checkpoint_sha256") != q1["checkpoint_hashes"]
        or manifest.get("member_split") != q1["manifest"].get("member_split")
    ):
        errors.append("Q2 manifest does not exactly inherit Q1 lineage")

    members = manifest.get("member_split", {}).get("members", [])
    if len(members) != 4:
        errors.append(f"member split count={len(members)}")
    for member in members:
        if member.get("train_command_counts") != TRAIN_QUOTA:
            errors.append(f"member {member.get('member_index')} train quota mismatch")
        if member.get("validation_command_counts") != VALIDATION_QUOTA:
            errors.append(f"member {member.get('member_index')} validation quota mismatch")

    checkpoints = sorted(args.checkpoints.glob("seed*.pt"))
    if len(checkpoints) != 4:
        errors.append(f"checkpoint count={len(checkpoints)}")
    expected_hashes = manifest.get("checkpoint_sha256", [])
    member_results = manifest.get("member_results", [])
    for index, path in enumerate(checkpoints):
        if index >= len(expected_hashes) or sha256(path) != expected_hashes[index]:
            errors.append(f"checkpoint hash mismatch: {path.name}")
            continue
        if q1 is None or index >= len(q1["checkpoints"]):
            continue
        teacher_path = q1["checkpoints"][index]
        teacher = torch.load(teacher_path, map_location="cpu", weights_only=False)
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        contract = checkpoint.get("experiment_contract", {})
        expected_member = members[index]
        result = member_results[index] if index < len(member_results) else {}
        checks = {
            "scene feature mode": checkpoint.get("normalization", {}).get("scene_feature_mode")
            == "raw_perplexity",
            "normalization inheritance": normalization_equal(
                checkpoint.get("normalization"), teacher.get("normalization")
            ),
            "target metadata": checkpoint.get("target_meta") == TARGET_CONTRACT,
            "inference penalty": checkpoint.get("decision_config", {}).get("action_penalty") == 0.0,
            "train split": checkpoint.get("split", {}).get("train_scenes")
            == expected_member.get("train_scene_ids"),
            "validation split": checkpoint.get("split", {}).get("val_scenes")
            == expected_member.get("validation_scene_ids"),
            "warm-start lineage": checkpoint.get("lineage", {}).get("teacher_sha256")
            == sha256(teacher_path),
            "D1 lineage": checkpoint.get("lineage", {}).get("d1_sha256") == sha256(args.d1),
            "D2 lineage": checkpoint.get("lineage", {}).get("d2_sha256") == sha256(args.d2),
            "contract target": contract.get("target_contract") == TARGET_CONTRACT,
            "contract objective": contract.get("objective_contract") == OBJECTIVE_CONTRACT,
            "contract selection": contract.get("checkpoint_selection") == CHECKPOINT_SELECTION,
            "contract inference": contract.get("inference_action_penalty") == 0.0,
            "contract D1": contract.get("d1_sha256") == sha256(args.d1),
            "contract D2": contract.get("d2_sha256") == sha256(args.d2),
            "contract Q1": contract.get("q1_teacher_checkpoint_sha256") == sha256(teacher_path),
            "manifest member teacher": result.get("q1_teacher_checkpoint_sha256")
            == sha256(teacher_path),
            "manifest normalization flag": result.get("normalization_inherited_exactly") is True,
        }
        errors.extend(
            f"{path.name}: {name} mismatch" for name, passed in checks.items() if not passed
        )

    report = {
        "schema": "nurec_gt_timed_command_q2_validation_v1",
        "status": "valid" if not errors else "invalid",
        "validated_at": utc_now(),
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha256(manifest_path),
        "preflight_path": str(preflight_path),
        "preflight_sha256": sha256(preflight_path),
        "d1_sha256": sha256(args.d1),
        "d2_sha256": sha256(args.d2),
        "q1_manifest_sha256": (sha256(q1["manifest_path"]) if q1 is not None else None),
        "q1_validation_sha256": (sha256(q1["validation_path"]) if q1 is not None else None),
        "q1_checkpoint_sha256": (q1["checkpoint_hashes"] if q1 is not None else []),
        "members": len(checkpoints),
        "target_contract": TARGET_CONTRACT,
        "objective_contract": OBJECTIVE_CONTRACT,
        "checkpoint_selection": CHECKPOINT_SELECTION,
        "normalization_inheritance": "exact matching-member Q1 normalization",
        "inference_action_penalty": 0.0,
        "data_firewall": manifest.get("data_firewall"),
        "errors": errors,
    }
    atomic_json(args.checkpoints / "validation.json", report)
    print(json.dumps(report, indent=2), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
