#!/usr/bin/env python3
"""Evaluate Q4 with the frozen Q2/Q3 Eval358 implementation.

This adapter does not alter the frozen evaluator.  It registers the Q4
checkpoint schemas and paths, delegates every rollout to that evaluator, and
writes a sidecar that content-binds both this adapter and the frozen evaluator.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import evaluate_q_policy as frozen_evaluator

from .common import EXPERIMENT_ROOT

FROZEN_PROTOCOL = EXPERIMENT_ROOT / "outputs" / "d4_q4_protocol_frozen.json"
FROZEN_EVALUATOR = Path(frozen_evaluator.__file__).resolve()
DEFAULT_CHECKPOINTS = EXPERIMENT_ROOT / "outputs" / "checkpoints" / "q4_anchor0p5_lambda0p01"
DEFAULT_OUTPUT = EXPERIMENT_ROOT / "outputs" / "evaluation_q4_anchor0p5_lambda0p01"
ADAPTER_PROVENANCE_NAME = "adapter_provenance.json"
ADAPTER_PROVENANCE_SCHEMA = "nurec_gt_timed_command_q4_eval_adapter_provenance_v1"

Q4_STAGE = {
    "checkpoint_root": DEFAULT_CHECKPOINTS,
    "output": DEFAULT_OUTPUT,
    "checkpoint_schema": "nurec_gt_timed_command_q4_ensemble_v1",
    "validation_schema": "nurec_gt_timed_command_q4_validation_v1",
}

# parse_args() in the frozen evaluator derives its choices at call time.
frozen_evaluator.STAGES["q4"] = Q4_STAGE


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected a JSON object: {path}")
    return value


def verify_frozen_evaluator() -> tuple[str, str]:
    """Require the evaluator hash recorded before the first D4 row."""

    protocol = read_json(FROZEN_PROTOCOL)
    expected = str(protocol.get("implementation_sha256", {}).get("evaluate_q_policy.py", ""))
    actual = frozen_evaluator.sha256(FROZEN_EVALUATOR)
    if not (
        protocol.get("schema") == "nurec_gt_timed_command_d4_q4_protocol_frozen_v1"
        and protocol.get("status") == "frozen"
        and expected
        and actual == expected
    ):
        raise RuntimeError("frozen Eval358 evaluator no longer matches the D4/Q4 protocol")
    return actual, frozen_evaluator.sha256(FROZEN_PROTOCOL)


def adapter_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--stage")
    parser.add_argument("--scene-ids", type=Path, default=frozen_evaluator.DEFAULT_IDS)
    parser.add_argument("--checkpoints", type=Path, default=DEFAULT_CHECKPOINTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-scenes", type=int)
    parser.add_argument("--validate-only", action="store_true")
    args, _unknown = parser.parse_known_args()
    if args.stage != "q4":
        raise RuntimeError("the Q4 adapter requires exactly `--stage q4`")
    return args


def write_adapter_provenance(
    args: argparse.Namespace,
    frozen_evaluator_hash: str,
    frozen_protocol_hash: str,
) -> dict[str, Any]:
    output = frozen_evaluator.ensure_jm_path(args.output)
    checkpoints = frozen_evaluator.ensure_jm_path(args.checkpoints)
    scene_ids = frozen_evaluator.ensure_jm_path(args.scene_ids)
    preflight_path = output / "preflight.json"
    manifest_path = output / "manifest.json"
    preflight = read_json(preflight_path)
    manifest = read_json(manifest_path) if manifest_path.is_file() else None
    complete = bool(
        not args.validate_only
        and manifest
        and manifest.get("schema") == frozen_evaluator.MANIFEST_SCHEMA_TEMPLATE.format(stage="q4")
        and manifest.get("status") == "complete"
        and manifest.get("stage") == "q4"
        and int(manifest.get("requested", -1)) == int(preflight.get("scenes", -2))
        and int(manifest.get("complete", -1)) == int(preflight.get("scenes", -2))
        and int(manifest.get("errors", -1)) == 0
        and manifest.get("checkpoint_sha256") == preflight.get("checkpoint_sha256")
        and manifest.get("policy_manifest_sha256") == preflight.get("policy_manifest_sha256")
        and manifest.get("policy_validation_sha256") == preflight.get("policy_validation_sha256")
        and manifest.get("eval_ids_sha256") == preflight.get("eval_ids_sha256")
        and manifest.get("protocol_sha256") == preflight.get("protocol_sha256")
        and manifest.get("reward_scales_sha256") == preflight.get("reward_scales_sha256")
        and manifest.get("implementation_sha256") == preflight.get("implementation_sha256")
    )
    provenance = {
        "schema": ADAPTER_PROVENANCE_SCHEMA,
        "status": "complete" if complete else "preflight_valid",
        "created_at": frozen_evaluator.utc_now(),
        "stage": "q4",
        "adapter": {
            "path": str(Path(__file__).resolve()),
            "sha256": frozen_evaluator.sha256(Path(__file__).resolve()),
        },
        "frozen_evaluator": {
            "path": str(FROZEN_EVALUATOR),
            "sha256": frozen_evaluator_hash,
        },
        "frozen_d4_q4_protocol": {
            "path": str(FROZEN_PROTOCOL.resolve()),
            "sha256": frozen_protocol_hash,
        },
        "adapter_semantics": (
            "register only Q4 paths/schemas, then delegate all preflight, caching, "
            "rollout, reward, and manifest logic to the frozen evaluator"
        ),
        "invocation": {
            "scene_ids": str(scene_ids),
            "scene_ids_sha256": frozen_evaluator.sha256(scene_ids),
            "checkpoints": str(checkpoints),
            "output": str(output),
            "max_scenes": args.max_scenes,
            "validate_only": bool(args.validate_only),
        },
        "checkpoint_manifest_sha256": frozen_evaluator.sha256(
            checkpoints / "experiment_manifest.json"
        ),
        "checkpoint_validation_sha256": frozen_evaluator.sha256(checkpoints / "validation.json"),
        "evaluation_preflight_sha256": frozen_evaluator.sha256(preflight_path),
        "evaluation_manifest_sha256": (
            frozen_evaluator.sha256(manifest_path) if complete else None
        ),
    }
    frozen_evaluator.atomic_json(output / ADAPTER_PROVENANCE_NAME, provenance)
    return provenance


def validate_complete_adapter_provenance(root: Path) -> tuple[dict[str, Any], str]:
    """Strictly validate the full-Eval358 adapter sidecar for analysis."""

    output = frozen_evaluator.ensure_jm_path(root)
    path = output / ADAPTER_PROVENANCE_NAME
    value = read_json(path)
    frozen_hash, protocol_hash = verify_frozen_evaluator()
    manifest_path = output / "manifest.json"
    checkpoint_manifest = DEFAULT_CHECKPOINTS / "experiment_manifest.json"
    checkpoint_validation = DEFAULT_CHECKPOINTS / "validation.json"
    invocation = value.get("invocation", {})
    if not (
        value.get("schema") == ADAPTER_PROVENANCE_SCHEMA
        and value.get("status") == "complete"
        and value.get("stage") == "q4"
        and value.get("adapter", {}).get("path") == str(Path(__file__).resolve())
        and value.get("adapter", {}).get("sha256")
        == frozen_evaluator.sha256(Path(__file__).resolve())
        and value.get("frozen_evaluator", {}).get("path") == str(FROZEN_EVALUATOR)
        and value.get("frozen_evaluator", {}).get("sha256") == frozen_hash
        and value.get("frozen_d4_q4_protocol", {}).get("path") == str(FROZEN_PROTOCOL.resolve())
        and value.get("frozen_d4_q4_protocol", {}).get("sha256") == protocol_hash
        and invocation.get("scene_ids") == str(frozen_evaluator.DEFAULT_IDS.resolve())
        and invocation.get("scene_ids_sha256")
        == frozen_evaluator.sha256(frozen_evaluator.DEFAULT_IDS)
        and invocation.get("checkpoints") == str(DEFAULT_CHECKPOINTS.resolve())
        and invocation.get("output") == str(DEFAULT_OUTPUT.resolve())
        and invocation.get("max_scenes") is None
        and invocation.get("validate_only") is False
        and value.get("checkpoint_manifest_sha256") == frozen_evaluator.sha256(checkpoint_manifest)
        and value.get("checkpoint_validation_sha256")
        == frozen_evaluator.sha256(checkpoint_validation)
        and value.get("evaluation_preflight_sha256")
        == frozen_evaluator.sha256(output / "preflight.json")
        and value.get("evaluation_manifest_sha256") == frozen_evaluator.sha256(manifest_path)
    ):
        raise RuntimeError("Q4 Eval358 adapter provenance mismatch")
    return value, frozen_evaluator.sha256(path)


def main() -> None:
    if any(value in {"-h", "--help"} for value in sys.argv[1:]):
        frozen_evaluator.main()
        return
    args = adapter_args()
    evaluator_hash, protocol_hash = verify_frozen_evaluator()
    frozen_evaluator.main()
    value = write_adapter_provenance(args, evaluator_hash, protocol_hash)
    print(
        json.dumps(
            {
                "adapter_provenance": str(Path(args.output).resolve() / ADAPTER_PROVENANCE_NAME),
                "status": value["status"],
                "adapter_sha256": value["adapter"]["sha256"],
                "frozen_evaluator_sha256": value["frozen_evaluator"]["sha256"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
