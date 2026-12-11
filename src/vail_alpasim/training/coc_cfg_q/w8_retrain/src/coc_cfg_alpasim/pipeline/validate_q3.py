"""Strictly validate Q3 replay, teacher, frozen-protocol, and checkpoint lineage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from .common import atomic_json, sha256, utc_now
from .train_q1 import ENSEMBLE_SEEDS, TARGET_CONTRACT
from .train_q2 import normalization_equal
from .train_q3 import (
    CHECKPOINT_SELECTION,
    DATA_FIREWALL,
    DEFAULT_D1,
    DEFAULT_D2,
    DEFAULT_D3,
    DEFAULT_OUTPUT,
    EPOCH0_FALLBACK,
    OBJECTIVE_CONTRACT,
    Q3_SCHEMA,
    load_q2,
    validate_frozen_protocol,
    validate_replay,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--d1", type=Path, default=DEFAULT_D1)
    parser.add_argument("--d2", type=Path, default=DEFAULT_D2)
    parser.add_argument("--d3", type=Path, default=DEFAULT_D3)
    return parser.parse_args()


def _state_equal(left: dict, right: dict) -> bool:
    return left.keys() == right.keys() and all(torch.equal(left[key], right[key]) for key in left)


def main() -> None:
    args = parse_args()
    root = args.checkpoints.resolve()
    manifest_path = root / "experiment_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    try:
        frozen_path = Path(manifest["frozen_protocol_path"])
        q2 = load_q2(Path(manifest["q2_dir"]), args.d1, args.d2)
        validate_frozen_protocol(
            frozen_path,
            {
                "d1_sha256": sha256(args.d1),
                "d2_sha256": sha256(args.d2),
                "q2_manifest_sha256": sha256(q2["manifest_path"]),
                "q2_validation_sha256": sha256(q2["validation_path"]),
                "q2_checkpoint_sha256": [sha256(path) for path in q2["checkpoints"]],
            },
        )
        d3_contract = validate_replay(args.d3, "d3", args.d1, args.d2, q2)
        if d3_contract["manifest"].get("frozen_protocol_sha256") != sha256(frozen_path):
            raise RuntimeError("D3/frozen-protocol hash binding mismatch")
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        errors.append(str(error))
        q2 = None
        d3_contract = None
        frozen_path = Path(".")
    common = (
        manifest.get("schema") == Q3_SCHEMA
        and manifest.get("status") == "complete"
        and manifest.get("stage") == "q3"
        and manifest.get("epochs") == 180
        and manifest.get("members") == 4
        and manifest.get("d1_sha256") == sha256(args.d1)
        and manifest.get("d2_sha256") == sha256(args.d2)
        and manifest.get("d3_sha256") == sha256(args.d3)
        and manifest.get("target_contract") == TARGET_CONTRACT
        and manifest.get("objective_contract") == OBJECTIVE_CONTRACT
        and manifest.get("checkpoint_selection") == CHECKPOINT_SELECTION
        and manifest.get("epoch0_fallback") == EPOCH0_FALLBACK
        and manifest.get("inference", {}).get("action_penalty") == 0.0
        and manifest.get("data_firewall") == DATA_FIREWALL
    )
    if q2 is not None:
        common = common and (
            manifest.get("member_split") == q2["manifest"].get("member_split")
            and manifest.get("q1_manifest_sha256") == q2["manifest"].get("q1_manifest_sha256")
            and manifest.get("q1_validation_sha256") == q2["manifest"].get("q1_validation_sha256")
            and manifest.get("q1_checkpoint_sha256") == q2["manifest"].get("q1_checkpoint_sha256")
            and manifest.get("q2_manifest_sha256") == sha256(q2["manifest_path"])
            and manifest.get("q2_validation_sha256") == sha256(q2["validation_path"])
            and manifest.get("q2_checkpoint_sha256") == [sha256(path) for path in q2["checkpoints"]]
        )
    if not common:
        errors.append("Q3 manifest contract/firewall mismatch")
    paths = [root / f"seed{i}.pt" for i in range(4)]
    if set(root.glob("seed*.pt")) != set(paths):
        errors.append("checkpoint filenames are not exactly seed0.pt..seed3.pt")
    if manifest.get("checkpoint_paths") != [str(path.resolve()) for path in paths]:
        errors.append("manifest checkpoint paths/order mismatch")
    if all(path.is_file() for path in paths) and manifest.get("checkpoint_sha256") != [
        sha256(path) for path in paths
    ]:
        errors.append("checkpoint hashes/order mismatch")
    members = manifest.get("member_results", [])
    for index, path in enumerate(paths):
        if not path.is_file() or q2 is None:
            continue
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        teacher_path = q2["checkpoints"][index]
        teacher = torch.load(teacher_path, map_location="cpu", weights_only=False)
        result = members[index] if index < len(members) else {}
        lineage = checkpoint.get("lineage", {})
        contract = checkpoint.get("experiment_contract", {})
        checks = {
            "seed": int(result.get("seed", -1)) == ENSEMBLE_SEEDS[index],
            "path": result.get("checkpoint") == str(path.resolve()),
            "hash": result.get("checkpoint_sha256") == sha256(path),
            "split": checkpoint.get("split") == teacher.get("split"),
            "normalization": normalization_equal(
                checkpoint.get("normalization"), teacher.get("normalization")
            ),
            "target": checkpoint.get("target_meta") == TARGET_CONTRACT,
            "objective": contract.get("objective_contract") == OBJECTIVE_CONTRACT,
            "selection": contract.get("checkpoint_selection") == CHECKPOINT_SELECTION,
            "epoch0": contract.get("epoch0_fallback") == EPOCH0_FALLBACK,
            "inference": checkpoint.get("decision_config", {}).get("action_penalty") == 0.0,
            "D1": lineage.get("d1_sha256") == sha256(args.d1),
            "D2": lineage.get("d2_sha256") == sha256(args.d2),
            "D3": lineage.get("d3_sha256") == sha256(args.d3),
            "Q2 manifest": lineage.get("q2_manifest_sha256") == sha256(q2["manifest_path"]),
            "Q2 validation": lineage.get("q2_validation_sha256") == sha256(q2["validation_path"]),
            "Q2 teacher": lineage.get("q2_teacher_checkpoint_sha256") == sha256(teacher_path),
            "frozen protocol": lineage.get("frozen_protocol_sha256") == sha256(frozen_path),
            "lineage firewall": lineage.get("data_firewall") == DATA_FIREWALL,
            "contract firewall": contract.get("data_firewall") == DATA_FIREWALL,
            "best epoch": 0 <= int(result.get("best_epoch", -1)) <= 180,
        }
        if int(result.get("best_epoch", -1)) == 0:
            checks["epoch0 state"] = _state_equal(checkpoint["model_state"], teacher["model_state"])
        errors.extend(
            f"seed{index}.pt: {name} mismatch" for name, passed in checks.items() if not passed
        )
    report = {
        "schema": "nurec_gt_timed_command_q3_validation_v1",
        "status": "valid" if not errors else "invalid",
        "validated_at": utc_now(),
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "d1_sha256": sha256(args.d1),
        "d2_sha256": sha256(args.d2),
        "d3_sha256": sha256(args.d3),
        "d3_manifest_sha256": sha256(d3_contract["manifest_path"]) if d3_contract else None,
        "q2_manifest_sha256": sha256(q2["manifest_path"]) if q2 else None,
        "q2_validation_sha256": sha256(q2["validation_path"]) if q2 else None,
        "q2_checkpoint_sha256": [sha256(p) for p in q2["checkpoints"]] if q2 else [],
        "frozen_protocol_sha256": sha256(frozen_path) if frozen_path.is_file() else None,
        "members": sum(path.is_file() for path in paths),
        "target_contract": TARGET_CONTRACT,
        "objective_contract": OBJECTIVE_CONTRACT,
        "checkpoint_selection": CHECKPOINT_SELECTION,
        "epoch0_fallback": EPOCH0_FALLBACK,
        "inference_action_penalty": 0.0,
        "errors": errors,
    }
    atomic_json(root / "validation.json", report)
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
