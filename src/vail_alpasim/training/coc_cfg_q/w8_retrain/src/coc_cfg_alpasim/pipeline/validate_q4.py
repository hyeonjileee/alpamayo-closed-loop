"""Strictly validate Q4 replay, Q3 teacher, and checkpoint lineage."""

from __future__ import annotations

from ..settings import CODE_ROOT

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from .common import (
    EXPECTED_GPU_UUID,
    Q2B04_SRC,
    atomic_json,
    ensure_jm_path,
    reward_contract,
    sha256,
    utc_now,
)
from .train_q1 import ANCHOR_WEIGHT, ENSEMBLE_SEEDS, TARGET_CONTRACT
from .train_q2 import normalization_equal
from .train_q4 import (
    CHECKPOINT_SELECTION,
    DATA_FIREWALL,
    DEFAULT_D1,
    DEFAULT_D2,
    DEFAULT_D3,
    DEFAULT_D4,
    DEFAULT_OUTPUT,
    DEFAULT_Q3,
    EPOCH0_FALLBACK,
    FROZEN_PROTOCOL,
    OBJECTIVE_CONTRACT,
    Q4_SCHEMA,
    STAGE_WEIGHTS,
    load_q3_lineage,
    selection_key,
    validate_d4_replay,
    validate_q4_frozen_protocol,
)

VALIDATION_SCHEMA = "nurec_gt_timed_command_q4_validation_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--d1", type=Path, default=DEFAULT_D1)
    parser.add_argument("--d2", type=Path, default=DEFAULT_D2)
    parser.add_argument("--d3", type=Path, default=DEFAULT_D3)
    parser.add_argument("--d4", type=Path, default=DEFAULT_D4)
    parser.add_argument("--q3-dir", type=Path, default=DEFAULT_Q3)
    parser.add_argument("--frozen-protocol", type=Path, default=FROZEN_PROTOCOL)
    return parser.parse_args()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object: {path}")
    return value


def state_equal(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return left.keys() == right.keys() and all(torch.equal(left[key], right[key]) for key in left)


def expected_history_best(history: Any) -> tuple[int, list[float]] | None:
    if not isinstance(history, list) or len(history) != 181:
        return None
    best_key: tuple[float, float, float, float] | None = None
    best_epoch = -1
    for expected_epoch, row in enumerate(history):
        if not isinstance(row, dict) or int(row.get("epoch", -1)) != expected_epoch:
            return None
        decision = row.get("mixed_val_decision")
        try:
            key = selection_key(decision, float(row["mixed_val_rmse"]))
        except (KeyError, TypeError, ValueError):
            return None
        if best_key is None or key > best_key:
            best_key = key
            best_epoch = expected_epoch
    if history[0].get("loss") is not None or best_key is None:
        return None
    return best_epoch, list(best_key)


def main() -> None:
    args = parse_args()
    root = ensure_jm_path(args.checkpoints)
    d1 = ensure_jm_path(args.d1)
    d2 = ensure_jm_path(args.d2)
    d3 = ensure_jm_path(args.d3)
    d4 = ensure_jm_path(args.d4)
    q3_dir = ensure_jm_path(args.q3_dir)
    frozen_protocol = ensure_jm_path(args.frozen_protocol)
    manifest_path = root / "experiment_manifest.json"
    manifest = _json(manifest_path)
    errors: list[str] = []
    try:
        q3_lineage = load_q3_lineage(
            q3_dir,
            d3,
            d2,
            d1,
        )
        _frozen, frozen_hash = validate_q4_frozen_protocol(frozen_protocol, q3_lineage)
        d4_contract = validate_d4_replay(
            d4,
            d1,
            d2,
            d3,
            q3_lineage,
            frozen_protocol,
        )
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        errors.append(str(error))
        q3_lineage = None
        frozen_hash = None
        d4_contract = None

    try:
        preflight_path = ensure_jm_path(Path(str(manifest["preflight_path"])))
        preflight_valid = preflight_path.is_file() and manifest.get("preflight_sha256") == sha256(
            preflight_path
        )
    except (KeyError, OSError, TypeError, ValueError):
        preflight_valid = False
    expected_implementation = {
        "runner": sha256(CODE_ROOT / "train_q4.py"),
        "canonical_train": sha256(Q2B04_SRC / "q2b04" / "train.py"),
        "canonical_q_policy": sha256(Q2B04_SRC / "q2b04" / "q_policy.py"),
    }
    gpu_contract = manifest.get("gpu_contract", {})
    valid_gpu_contract = bool(
        gpu_contract.get("requested_physical_gpu") == 1
        and gpu_contract.get("cuda_visible_devices") == EXPECTED_GPU_UUID
        and gpu_contract.get("torch_device_count") == 1
        and int(gpu_contract.get("total_memory_bytes", 0)) >= 80 * 1024**3
        and gpu_contract.get("model_device") == "cuda:0"
    )

    common = (
        manifest.get("schema") == Q4_SCHEMA
        and manifest.get("status") == "complete"
        and manifest.get("stage") == "q4"
        and int(manifest.get("epochs", -1)) == 180
        and int(manifest.get("members", -1)) == 4
        and manifest.get("d1_sha256") == sha256(d1)
        and manifest.get("d2_sha256") == sha256(d2)
        and manifest.get("d3_sha256") == sha256(d3)
        and manifest.get("d4_sha256") == sha256(d4)
        and manifest.get("reward") == reward_contract()
        and manifest.get("target_contract") == TARGET_CONTRACT
        and manifest.get("objective_contract") == OBJECTIVE_CONTRACT
        and manifest.get("checkpoint_selection") == CHECKPOINT_SELECTION
        and manifest.get("epoch0_fallback") == EPOCH0_FALLBACK
        and manifest.get("model_config") == "inherited exactly from matching Q3 member"
        and manifest.get("normalization") == "inherited unchanged from matching Q3 member"
        and manifest.get("inference", {}).get("action_penalty") == 0.0
        and manifest.get("data_firewall") == DATA_FIREWALL
        and manifest.get("frozen_protocol_sha256") == frozen_hash
        and manifest.get("implementation_sha256") == expected_implementation
        and valid_gpu_contract
        and preflight_valid
    )
    if d4_contract is not None:
        common = common and (
            manifest.get("d4_manifest_sha256") == sha256(d4_contract["manifest_path"])
            and manifest.get("d4_validation_sha256") == sha256(d4_contract["validation_path"])
        )
    if q3_lineage is not None:
        q3_manifest = _json(Path(q3_lineage["experiment_manifest"]))
        common = common and (
            manifest.get("member_split") == q3_manifest.get("member_split")
            and manifest.get("q3_manifest_sha256") == q3_lineage["experiment_manifest_sha256"]
            and manifest.get("q3_validation_sha256") == q3_lineage["validation_sha256"]
            and manifest.get("q3_checkpoint_sha256") == q3_lineage["checkpoint_sha256"]
            and manifest.get("q2_manifest_sha256")
            == q3_lineage["q2_lineage"]["experiment_manifest_sha256"]
            and manifest.get("q2_validation_sha256")
            == q3_lineage["q2_lineage"]["validation_sha256"]
            and manifest.get("q2_checkpoint_sha256")
            == q3_lineage["q2_lineage"]["checkpoint_sha256"]
            and manifest.get("q1_manifest_sha256")
            == q3_lineage["q1_lineage"]["experiment_manifest_sha256"]
            and manifest.get("q1_validation_sha256")
            == q3_lineage["q1_lineage"]["validation_sha256"]
            and manifest.get("q1_checkpoint_sha256")
            == q3_lineage["q1_lineage"]["checkpoint_sha256"]
        )
    if not common:
        errors.append("Q4 manifest contract/firewall mismatch")

    paths = [root / f"seed{index}.pt" for index in range(4)]
    if set(root.glob("seed*.pt")) != set(paths):
        errors.append("checkpoint filenames are not exactly seed0.pt through seed3.pt")
    if manifest.get("checkpoint_paths") != [str(path.resolve()) for path in paths]:
        errors.append("manifest checkpoint paths/order mismatch")
    if all(path.is_file() for path in paths) and manifest.get("checkpoint_sha256") != [
        sha256(path) for path in paths
    ]:
        errors.append("checkpoint hashes/order mismatch")

    members = manifest.get("member_results", [])
    summaries = manifest.get("upstream_summaries", [])
    if len(members) != 4 or len(summaries) != 4:
        errors.append("Q4 member results/summaries are incomplete")
    for index, path in enumerate(paths):
        if not path.is_file() or q3_lineage is None:
            continue
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        teacher_path = Path(q3_lineage["checkpoint_paths"][index])
        teacher = torch.load(teacher_path, map_location="cpu", weights_only=False)
        result = members[index] if index < len(members) else {}
        summary = summaries[index] if index < len(summaries) else {}
        lineage = checkpoint.get("lineage", {})
        contract = checkpoint.get("experiment_contract", {})
        expected_best = expected_history_best(summary.get("history"))
        checks = {
            "member index": int(result.get("member_index", -1)) == index,
            "seed": int(result.get("seed", -1)) == ENSEMBLE_SEEDS[index],
            "path": result.get("checkpoint") == str(path.resolve()),
            "hash": result.get("checkpoint_sha256") == sha256(path),
            "teacher hash": result.get("q3_teacher_checkpoint_sha256") == sha256(teacher_path),
            "model config": checkpoint.get("model_config") == teacher.get("model_config"),
            "split": checkpoint.get("split") == teacher.get("split"),
            "normalization": normalization_equal(
                checkpoint.get("normalization"), teacher.get("normalization")
            ),
            "target": checkpoint.get("target_meta") == TARGET_CONTRACT,
            "decision anchor": checkpoint.get("decision_config", {}).get("anchor_weight")
            == ANCHOR_WEIGHT,
            "inference penalty": checkpoint.get("decision_config", {}).get("action_penalty") == 0.0,
            "training epochs": int(checkpoint.get("train_config", {}).get("epochs", -1)) == 180,
            "training objective": checkpoint.get("train_config", {}).get("objective")
            == OBJECTIVE_CONTRACT["formula"],
            "training aggregation": checkpoint.get("train_config", {}).get("aggregation")
            == OBJECTIVE_CONTRACT["aggregation"],
            "training batch size": int(
                checkpoint.get("train_config", {}).get("group_batch_size_per_replay", -1)
            )
            == 64,
            "training learning rate": checkpoint.get("train_config", {}).get("lr") == 0.00045,
            "training weight decay": checkpoint.get("train_config", {}).get("weight_decay")
            == 0.0005,
            "training seed": int(checkpoint.get("train_config", {}).get("seed", -1))
            == ENSEMBLE_SEEDS[index],
            "experiment schema": contract.get("schema") == Q4_SCHEMA,
            "experiment stage": contract.get("stage") == "q4",
            "experiment target": contract.get("target_contract") == TARGET_CONTRACT,
            "experiment objective": contract.get("objective_contract") == OBJECTIVE_CONTRACT,
            "experiment selection": contract.get("checkpoint_selection") == CHECKPOINT_SELECTION,
            "experiment epoch0": contract.get("epoch0_fallback") == EPOCH0_FALLBACK,
            "experiment model config": contract.get("model_config")
            == "inherited exactly from matching Q3 member",
            "experiment normalization": contract.get("normalization")
            == "inherited unchanged from matching Q3 member",
            "experiment penalty": contract.get("inference_action_penalty") == 0.0,
            "lineage D1": lineage.get("d1_sha256") == sha256(d1),
            "lineage D2": lineage.get("d2_sha256") == sha256(d2),
            "lineage D3": lineage.get("d3_sha256") == sha256(d3),
            "lineage D4": lineage.get("d4_sha256") == sha256(d4),
            "lineage D4 manifest": lineage.get("d4_manifest_sha256")
            == manifest.get("d4_manifest_sha256"),
            "lineage D4 validation": lineage.get("d4_validation_sha256")
            == manifest.get("d4_validation_sha256"),
            "lineage Q1 manifest": lineage.get("q1_manifest_sha256")
            == q3_lineage["q1_lineage"]["experiment_manifest_sha256"],
            "lineage Q1 validation": lineage.get("q1_validation_sha256")
            == q3_lineage["q1_lineage"]["validation_sha256"],
            "lineage Q1 checkpoints": lineage.get("q1_checkpoint_sha256")
            == q3_lineage["q1_lineage"]["checkpoint_sha256"],
            "lineage Q2 manifest": lineage.get("q2_manifest_sha256")
            == q3_lineage["q2_lineage"]["experiment_manifest_sha256"],
            "lineage Q2 validation": lineage.get("q2_validation_sha256")
            == q3_lineage["q2_lineage"]["validation_sha256"],
            "lineage Q2 checkpoints": lineage.get("q2_checkpoint_sha256")
            == q3_lineage["q2_lineage"]["checkpoint_sha256"],
            "lineage Q3 manifest": lineage.get("q3_manifest_sha256")
            == q3_lineage["experiment_manifest_sha256"],
            "lineage Q3 validation": lineage.get("q3_validation_sha256")
            == q3_lineage["validation_sha256"],
            "lineage Q3 teacher": lineage.get("q3_teacher_checkpoint_sha256")
            == sha256(teacher_path),
            "lineage frozen protocol": lineage.get("frozen_protocol_sha256") == frozen_hash,
            "lineage firewall": lineage.get("data_firewall") == DATA_FIREWALL,
            "contract firewall": contract.get("data_firewall") == DATA_FIREWALL,
            "best epoch": 0 <= int(result.get("best_epoch", -1)) <= 180,
            "history selection": expected_best
            == (result.get("best_epoch"), result.get("best_key")),
            "summary selection": expected_best
            == (summary.get("best_epoch"), summary.get("best_key")),
            "summary checkpoint": summary.get("checkpoint") == str(path.resolve()),
            "summary seed": int(summary.get("seed", -1)) == ENSEMBLE_SEEDS[index],
            "summary epochs": int(summary.get("epochs", -1)) == 180,
            "summary teacher candidate": summary.get("epoch0_q3_teacher_candidate") is True,
            "result teacher candidate": result.get("epoch0_teacher_was_candidate") is True,
            "result model inheritance": result.get("model_config_inherited_exactly") is True,
            "result normalization inheritance": result.get("normalization_inherited_exactly")
            is True,
            "result split inheritance": result.get("split_inherited_exactly") is True,
        }
        if int(result.get("best_epoch", -1)) == 0:
            checks["epoch0 state"] = state_equal(checkpoint["model_state"], teacher["model_state"])
        errors.extend(
            f"seed{index}.pt: {name} mismatch" for name, passed in checks.items() if not passed
        )

    report = {
        "schema": VALIDATION_SCHEMA,
        "status": "valid" if not errors else "invalid",
        "validated_at": utc_now(),
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "d1_sha256": sha256(d1),
        "d2_sha256": sha256(d2),
        "d3_sha256": sha256(d3),
        "d4_sha256": sha256(d4),
        "d4_manifest_sha256": (sha256(d4_contract["manifest_path"]) if d4_contract else None),
        "d4_validation_sha256": (sha256(d4_contract["validation_path"]) if d4_contract else None),
        "q3_manifest_sha256": (q3_lineage["experiment_manifest_sha256"] if q3_lineage else None),
        "q3_validation_sha256": (q3_lineage["validation_sha256"] if q3_lineage else None),
        "q3_checkpoint_sha256": (q3_lineage["checkpoint_sha256"] if q3_lineage else []),
        "frozen_protocol_sha256": frozen_hash,
        "members": sum(path.is_file() for path in paths),
        "target_contract": TARGET_CONTRACT,
        "objective_contract": OBJECTIVE_CONTRACT,
        "stage_weights": STAGE_WEIGHTS,
        "checkpoint_selection": CHECKPOINT_SELECTION,
        "epoch0_fallback": EPOCH0_FALLBACK,
        "inference_action_penalty": 0.0,
        "data_firewall": DATA_FIREWALL,
        "errors": errors,
    }
    atomic_json(root / "validation.json", report)
    print(json.dumps(report, indent=2), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
