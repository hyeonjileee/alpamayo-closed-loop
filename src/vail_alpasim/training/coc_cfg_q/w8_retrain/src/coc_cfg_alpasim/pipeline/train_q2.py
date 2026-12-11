"""Train Q2 from validated D2 with matching-member Q1 warm starts."""

from __future__ import annotations

from ..settings import CODE_ROOT

import argparse
import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from .capture_d2 import DEFAULT_IDS as TRAIN_IDS
from .capture_d2 import DEFAULT_OUTPUT as DEFAULT_D2
from .capture_d2 import REPLAY_SCHEMA as D2_SCHEMA
from .capture_d2 import load_q1_lineage as capture_q1_lineage
from .capture_d2 import validate_d1_lineage
from .common import (
    EXPECTED_GPU_UUID,
    EXPERIMENT_ROOT,
    PROTOCOL_PATH,
    Q2B04_SRC,
    atomic_json,
    ensure_jm_path,
    reward_contract,
    sha256,
    utc_now,
)
from .train_q1 import (
    ANCHOR_DEPARTURE_FACTOR,
    ANCHOR_WEIGHT,
    DEFAULT_D1,
    ENSEMBLE_SEEDS,
    PENALTY_LAMBDA,
    TARGET_CONTRACT,
    TRAIN_QUOTA,
    VALIDATION_QUOTA,
    command_counts,
    load_scene_commands,
    penalty_table,
    regularized_target,
    stratified_split,
)
from .train_q1 import (
    CHECKPOINT_SELECTION as Q1_CHECKPOINT_SELECTION,
)
from .train_q1 import (
    DEFAULT_OUTPUT as DEFAULT_Q1,
)
from .train_q1 import (
    validate_inputs as validate_d1_inputs,
)

DEFAULT_OUTPUT = EXPERIMENT_ROOT / "outputs" / "checkpoints" / "q2_anchor0p5_lambda0p01"
DEFAULT_PREFLIGHT = EXPERIMENT_ROOT / "outputs" / "q2_training_preflight_anchor0p5_lambda0p01.json"
REWARD_SCALES = EXPERIMENT_ROOT / "outputs" / "reward_scales.json"

D2_VALIDATION_SCHEMA = "nurec_gt_timed_command_coc_cfg_d2_validation_v1"
Q1_SCHEMA = "nurec_gt_timed_command_q1_ensemble_v1"
Q1_VALIDATION_SCHEMA = "nurec_gt_timed_command_q1_validation_v1"
Q2_SCHEMA = "nurec_gt_timed_command_q2_ensemble_v1"

D1_LOSS_WEIGHT = 0.4
D2_LOSS_WEIGHT = 1.0
OBJECTIVE_CONTRACT = {
    "name": "q1_continuation_mc_d2_plus_0p4_d1_v1",
    "formula": "L_D2 + 0.4 * L_D1",
    "d2_loss_weight": D2_LOSS_WEIGHT,
    "d1_loss_weight": D1_LOSS_WEIGHT,
    "d2_state_distribution": ("80% frozen Q1 ensemble argmax, 20% deterministic random non-base"),
    "d2_counterfactual": ("current candidate w, then frozen Q1 ensemble argmax through terminal"),
    "d2_baseline": ("same encountered state: current w=1, then the same frozen Q1 continuation"),
    "warm_start": "matching Q1 ensemble member",
    "split": "matching Q1 member command-stratified train90/validation30",
    "normalization": "inherited unchanged from matching Q1 member",
    "backup": "terminal Monte-Carlo counterfactual; no TD/Bellman backup",
}

CHECKPOINT_SELECTION = {
    "name": "mixed_d2_plus_0p4_d1_raw_gt_reward_first_v1",
    "validation_mixing": ("D2 + 0.4*D1 group mass; RMSE=sqrt((D2_RMSE^2+0.4*D1_RMSE^2)/1.4)"),
    "ordered_criteria": [
        "maximize mixed validation chosen_mean_raw_advantage",
        "minimize mixed validation harmful_fraction",
        "minimize mixed validation target_RMSE",
        "minimize mixed validation anchor0p5_departure_fraction",
    ],
    "numeric_change_penalty": 0.0,
    "numeric_harm_penalty": 0.0,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d1", type=Path, default=DEFAULT_D1)
    parser.add_argument("--d2", type=Path, default=DEFAULT_D2)
    parser.add_argument("--q1-dir", type=Path, default=DEFAULT_Q1)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--preflight", type=Path, default=DEFAULT_PREFLIGHT)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def normalization_equal(left: Any, right: Any) -> bool:
    """Exact recursive equality, including numpy-valued normalization fields."""

    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        try:
            return bool(np.array_equal(np.asarray(left), np.asarray(right)))
        except (TypeError, ValueError):
            return False
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            normalization_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            normalization_equal(lhs, rhs) for lhs, rhs in zip(left, right, strict=True)
        )
    return bool(left == right)


def load_q1_contract(q1_dir: Path, d1_path: Path) -> dict[str, Any]:
    manifest_path = q1_dir / "experiment_manifest.json"
    validation_path = q1_dir / "validation.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    checkpoints = sorted(q1_dir.glob("seed*.pt"))
    checkpoint_hashes = [sha256(path) for path in checkpoints]
    valid = bool(
        manifest.get("schema") == Q1_SCHEMA
        and manifest.get("status") == "complete"
        and manifest.get("stage") == "q1"
        and manifest.get("d1_sha256") == sha256(d1_path)
        and manifest.get("protocol_sha256") == sha256(PROTOCOL_PATH)
        and manifest.get("reward") == reward_contract()
        and manifest.get("target_contract") == TARGET_CONTRACT
        and manifest.get("checkpoint_selection") == Q1_CHECKPOINT_SELECTION
        and manifest.get("inference", {}).get("action_penalty") == 0.0
        and manifest.get("checkpoint_sha256") == checkpoint_hashes
        and len(checkpoints) == len(ENSEMBLE_SEEDS)
        and validation.get("schema") == Q1_VALIDATION_SCHEMA
        and validation.get("status") == "valid"
        and validation.get("manifest_sha256") == sha256(manifest_path)
        and validation.get("target_contract") == TARGET_CONTRACT
        and validation.get("inference_action_penalty") == 0.0
        and int(validation.get("members", -1)) == len(ENSEMBLE_SEEDS)
    )
    if not valid:
        raise RuntimeError("validated lambda=0.01 Q1 teacher contract mismatch")

    members = manifest.get("member_split", {}).get("members", [])
    if len(members) != len(ENSEMBLE_SEEDS):
        raise RuntimeError("Q1 teacher member split is incomplete")
    for index, (path, member) in enumerate(zip(checkpoints, members, strict=True)):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if (
            int(member.get("member_index", -1)) != index
            or int(member.get("seed", -1)) != ENSEMBLE_SEEDS[index]
            or member.get("train_command_counts") != TRAIN_QUOTA
            or member.get("validation_command_counts") != VALIDATION_QUOTA
            or checkpoint.get("split", {}).get("train_scenes") != member.get("train_scene_ids")
            or checkpoint.get("split", {}).get("val_scenes") != member.get("validation_scene_ids")
            or checkpoint.get("normalization", {}).get("scene_feature_mode") != "raw_perplexity"
            or checkpoint.get("normalization", {}).get("target_meta") != TARGET_CONTRACT
            or checkpoint.get("decision_config", {}).get("action_penalty") != 0.0
            or checkpoint.get("experiment_contract", {}).get("target_contract") != TARGET_CONTRACT
        ):
            raise RuntimeError(f"Q1 teacher checkpoint contract mismatch: {path}")
    return {
        "manifest_path": manifest_path,
        "validation_path": validation_path,
        "manifest": manifest,
        "validation": validation,
        "checkpoints": checkpoints,
        "checkpoint_hashes": checkpoint_hashes,
    }


def validate_d2_inputs(
    d2_path: Path,
    d1_path: Path,
    q1: dict[str, Any],
    d1_scene_ids: set[str],
    d1_commands: dict[str, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest_path = d2_path.with_suffix(".manifest.json")
    validation_path = d2_path.with_suffix(".validation.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    expected_q1_lineage = capture_q1_lineage(q1["manifest_path"].parent, d1_path)
    expected_d1_lineage = validate_d1_lineage(d1_path)
    expected = bool(
        manifest.get("schema") == D2_SCHEMA
        and manifest.get("status") == "complete"
        and manifest.get("stage") == "d2"
        and int(manifest.get("scenes", -1)) == 120
        and int(manifest.get("groups", -1)) == 2400
        and int(manifest.get("rows", -1)) == 16800
        and manifest.get("sha256") == sha256(d2_path)
        and manifest.get("protocol_sha256") == sha256(PROTOCOL_PATH)
        and manifest.get("scene_ids_sha256") == sha256(TRAIN_IDS)
        and manifest.get("reward_scales_sha256") == sha256(REWARD_SCALES)
        and manifest.get("reward") == reward_contract()
        and manifest.get("scene_feature") == "raw_perplexity"
        and manifest.get("q1_lineage") == expected_q1_lineage
        and manifest.get("d1_lineage") == expected_d1_lineage
        and manifest.get("baseline") == "current w=1, then raw unpenalized Q1 through terminal"
        and manifest.get("continuation")
        == "current candidate w, then raw unpenalized Q1 through terminal"
        and manifest.get("behavior")
        == ("80% raw unpenalized Q1 ensemble argmax, 20% deterministic random non-base")
        and validation.get("schema") == D2_VALIDATION_SCHEMA
        and validation.get("status") == "valid"
        and validation.get("replay_sha256") == sha256(d2_path)
        and validation.get("manifest_sha256") == sha256(manifest_path)
        and validation.get("scene_ids_sha256") == sha256(TRAIN_IDS)
        and validation.get("q1_lineage") == expected_q1_lineage
        and validation.get("d1_lineage") == expected_d1_lineage
        and int(validation.get("scenes", -1)) == 120
        and int(validation.get("groups", -1)) == 2400
        and int(validation.get("rows", -1)) == 16800
    )
    if not expected:
        raise RuntimeError("validated D2 replay contract mismatch")

    d2_scene_ids, d2_commands = load_scene_commands(d2_path)
    if d2_scene_ids != d1_scene_ids or d2_commands != d1_commands:
        raise RuntimeError("D1/D2 Scene membership or command mapping differs")
    if command_counts(d2_scene_ids, d2_commands) != {
        "Go Straight": 80,
        "Turn Left": 17,
        "Turn Right": 23,
    }:
        raise RuntimeError("D2 command distribution mismatch")

    with np.load(d1_path, allow_pickle=False) as d1, np.load(d2_path, allow_pickle=False) as d2:
        for name in ("scene_features", "state_features", "actions", "advantage"):
            if name not in d2.files or len(d2[name]) != 16800:
                raise RuntimeError(f"D2 replay array mismatch: {name}")
        if d2["scene_features"].shape != (16800, 1):
            raise RuntimeError("D2 scene feature shape mismatch")
        if d2["state_features"].shape != (16800, 293):
            raise RuntimeError("D2 state feature shape mismatch")
        if d2["actions"].shape != (16800, 1):
            raise RuntimeError("D2 action shape mismatch")
        if set(d1["scene_ids"].astype(str)) != set(d2["scene_ids"].astype(str)):
            raise RuntimeError("D1/D2 replay Scene sets differ")
        base_mask = np.isclose(d2["actions"][:, 0], 1.0)
        if int(base_mask.sum()) != 2400 or not np.all(
            d2["advantage"][base_mask].astype(np.float32) == 0.0
        ):
            raise RuntimeError("D2 w=1 rows must have exactly zero advantage")
    return manifest, validation


def target_stats(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as replay:
        advantages = replay["advantage"].astype(np.float32)
        actions = replay["actions"][:, 0].astype(np.float32)
        base_weights = replay["base_w"].astype(np.float32)
        targets = regularized_target(advantages, actions, base_weights)
        base_mask = np.isclose(actions, 1.0)
        if not np.all(targets[base_mask] == 0.0):
            raise RuntimeError(f"{path.name}: w=1 regularized target is not exact zero")
    return {
        "count": len(targets),
        "min": float(targets.min()),
        "mean": float(targets.mean()),
        "max": float(targets.max()),
        "w1_exact_zero_count": int(base_mask.sum()),
    }


def verify_training_device(device: str) -> None:
    if not device.startswith("cuda"):
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != EXPECTED_GPU_UUID:
        raise RuntimeError(
            "Q2 CUDA training requires physical GPU1 UUID as the only visible device"
        )
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one visible CUDA device")


def mixed_decision(
    d2: dict[str, float], d1: dict[str, float], beta: float = D1_LOSS_WEIGHT
) -> dict[str, float]:
    """Combine validation mass while retaining the custom anchor diagnostic."""

    mass = float(d2["groups"]) + beta * float(d1["groups"])
    return {
        "groups": mass,
        "chosen_mean_advantage": (
            float(d2["groups"]) * float(d2["chosen_mean_advantage"])
            + beta * float(d1["groups"]) * float(d1["chosen_mean_advantage"])
        )
        / mass,
        "harmful_groups": float(d2["harmful_groups"]) + beta * float(d1["harmful_groups"]),
        "changed_groups": float(d2["changed_groups"]) + beta * float(d1["changed_groups"]),
        "anchor_departure_groups": float(d2["anchor_departure_groups"])
        + beta * float(d1["anchor_departure_groups"]),
    }


def selection_key(decision: dict[str, float], rmse: float) -> tuple[float, ...]:
    groups = max(float(decision["groups"]), 1.0)
    harmful_fraction = float(decision["harmful_groups"]) / groups
    departure_fraction = float(decision["anchor_departure_groups"]) / groups
    finite_rmse = rmse if np.isfinite(rmse) else 1e9
    return (
        float(decision["chosen_mean_advantage"]),
        -harmful_fraction,
        -float(finite_rmse),
        -departure_fraction,
    )


def main() -> None:
    args = parse_args()
    if not args.validate_only:
        from .common import guard_new_training

        guard_new_training(args.output)
    d1_path = ensure_jm_path(args.d1)
    d2_path = ensure_jm_path(args.d2)
    q1_dir = ensure_jm_path(args.q1_dir)
    output = ensure_jm_path(args.output)
    preflight_path = ensure_jm_path(args.preflight)
    if preflight_path == DEFAULT_PREFLIGHT.resolve() and (
        d1_path != DEFAULT_D1.resolve()
        or d2_path != DEFAULT_D2.resolve()
        or q1_dir != DEFAULT_Q1.resolve()
        or output != DEFAULT_OUTPUT.resolve()
    ):
        raise RuntimeError(
            "the default Q2 preflight path is reserved for the default frozen "
            "inputs/output; pass a distinct --preflight for custom paths"
        )

    d1_scene_ids, d1_commands = validate_d1_inputs(d1_path)
    q1 = load_q1_contract(q1_dir, d1_path)
    d2_manifest, d2_validation = validate_d2_inputs(d2_path, d1_path, q1, d1_scene_ids, d1_commands)
    split_manifest = deepcopy(q1["manifest"]["member_split"])
    preflight = {
        "schema": "nurec_gt_timed_command_q2_training_preflight_v1",
        "status": "valid",
        "validated_at": utc_now(),
        "d1_path": str(d1_path.resolve()),
        "d1_sha256": sha256(d1_path),
        "d2_path": str(d2_path.resolve()),
        "d2_sha256": sha256(d2_path),
        "d2_manifest_sha256": sha256(d2_path.with_suffix(".manifest.json")),
        "d2_validation_sha256": sha256(d2_path.with_suffix(".validation.json")),
        "q1_manifest_sha256": sha256(q1["manifest_path"]),
        "q1_validation_sha256": sha256(q1["validation_path"]),
        "q1_checkpoint_sha256": q1["checkpoint_hashes"],
        "target_contract": TARGET_CONTRACT,
        "penalty_table": penalty_table(),
        "objective_contract": OBJECTIVE_CONTRACT,
        "checkpoint_selection": CHECKPOINT_SELECTION,
        "member_split": split_manifest,
        "target_stats": {
            "d1": target_stats(d1_path),
            "d2": target_stats(d2_path),
        },
        "data_firewall": {
            "training_scene_source": "frozen train120 only",
            "eval358_used": False,
            "reserve438_used": False,
            "post_hoc_fixed_weight_results_used": False,
        },
    }
    atomic_json(preflight_path, preflight)
    if args.validate_only:
        print(json.dumps(preflight, indent=2), flush=True)
        return

    verify_training_device(args.device)
    output.mkdir(parents=True, exist_ok=True)
    implementation_hashes = {
        "runner": sha256(Path(__file__).resolve()),
        "common": sha256(CODE_ROOT / "common.py"),
        "q1_contract": sha256(CODE_ROOT / "train_q1.py"),
        "canonical_train": sha256(Q2B04_SRC / "q2b04" / "train.py"),
        "canonical_q_policy": sha256(Q2B04_SRC / "q2b04" / "q_policy.py"),
    }
    running_manifest = {
        "schema": Q2_SCHEMA,
        "status": "running",
        "started_at": utc_now(),
        "stage": "q2",
        "epochs": args.epochs,
        "training_device": args.device,
        "members": len(ENSEMBLE_SEEDS),
        "d1_path": str(d1_path.resolve()),
        "d1_sha256": sha256(d1_path),
        "d2_path": str(d2_path.resolve()),
        "d2_sha256": sha256(d2_path),
        "d2_manifest_sha256": sha256(d2_path.with_suffix(".manifest.json")),
        "d2_validation_sha256": sha256(d2_path.with_suffix(".validation.json")),
        "q1_dir": str(q1_dir.resolve()),
        "q1_manifest_sha256": sha256(q1["manifest_path"]),
        "q1_validation_sha256": sha256(q1["validation_path"]),
        "q1_checkpoint_sha256": q1["checkpoint_hashes"],
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "reward": reward_contract(),
        "target_contract": TARGET_CONTRACT,
        "objective_contract": OBJECTIVE_CONTRACT,
        "checkpoint_selection": CHECKPOINT_SELECTION,
        "member_split": split_manifest,
        "normalization": "inherited unchanged from matching Q1 member",
        "inference": {"action_penalty": 0.0, "anchor_weight_metadata": 0.5},
        "data_firewall": preflight["data_firewall"],
        "implementation_sha256": implementation_hashes,
        "preflight_path": str(preflight_path),
        "preflight_sha256": sha256(preflight_path),
    }
    atomic_json(output / "experiment_manifest.json", running_manifest)

    import coc_cfg_alpasim._vendor.q2b04.train as training

    original_decision_eval = training._decision_eval

    def member_split(scene_ids: np.ndarray, seed: int) -> tuple[set[str], set[str]]:
        return stratified_split(scene_ids, seed, d1_scene_ids, d1_commands)

    def decision_eval(
        prediction: np.ndarray,
        replay: dict[str, Any],
        groups: list[np.ndarray],
    ) -> dict[str, float]:
        result = original_decision_eval(prediction, replay, groups)
        actions = replay["action"][:, 0]
        departures = 0
        for group in groups:
            chosen_index = int(group[int(np.argmax(prediction[group]))])
            departures += int(not np.isclose(actions[chosen_index], ANCHOR_WEIGHT))
        result["anchor_departure_groups"] = float(departures)
        return result

    # Experiment-local overrides; canonical coc_cfg-main remains untouched.
    training._split = member_split
    training.regularized_target = regularized_target
    training._decision_eval = decision_eval
    training._mixed_decision = mixed_decision
    training._selection_key = selection_key
    summaries = training.train_ensemble(
        "q2",
        d1_path,
        output,
        d2_path=d2_path,
        q1_dir=q1_dir,
        epochs=args.epochs,
        device=args.device,
    )

    checkpoint_paths = sorted(output.glob("seed*.pt"))
    if len(checkpoint_paths) != len(ENSEMBLE_SEEDS):
        raise RuntimeError(f"expected four Q2 checkpoints, found {checkpoint_paths}")
    checkpoint_hashes: list[str] = []
    member_records: list[dict[str, Any]] = []
    expected_members = {row["member_index"]: row for row in split_manifest["members"]}
    for index, (path, teacher_path) in enumerate(
        zip(checkpoint_paths, q1["checkpoints"], strict=True)
    ):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        teacher = torch.load(teacher_path, map_location="cpu", weights_only=False)
        expected_split = expected_members[index]
        if (
            checkpoint["split"]["train_scenes"] != expected_split["train_scene_ids"]
            or checkpoint["split"]["val_scenes"] != expected_split["validation_scene_ids"]
        ):
            raise RuntimeError(f"Q2 split did not inherit Q1 member {index}")
        if not normalization_equal(checkpoint["normalization"], teacher["normalization"]):
            raise RuntimeError(f"Q2 normalization did not inherit Q1 member {index}")
        if checkpoint.get("lineage", {}).get("teacher_sha256") != sha256(teacher_path):
            raise RuntimeError(f"Q2 warm-start lineage mismatch: {path}")
        if checkpoint.get("lineage", {}).get("d1_sha256") != sha256(d1_path) or checkpoint.get(
            "lineage", {}
        ).get("d2_sha256") != sha256(d2_path):
            raise RuntimeError(f"Q2 replay lineage mismatch: {path}")

        checkpoint["target_meta"] = TARGET_CONTRACT
        checkpoint["train_config"].update(
            {
                "target": TARGET_CONTRACT["name"],
                "change_cost": PENALTY_LAMBDA * ANCHOR_DEPARTURE_FACTOR,
                "magnitude_cost": PENALTY_LAMBDA,
                "target_anchor_weight": ANCHOR_WEIGHT,
                "objective": OBJECTIVE_CONTRACT["formula"],
                "d2_loss_weight": D2_LOSS_WEIGHT,
                "d1_loss_weight": D1_LOSS_WEIGHT,
                "selection_objective": CHECKPOINT_SELECTION["name"],
                "selection_change_penalty": 0.0,
                "selection_harm_penalty": 0.0,
            }
        )
        checkpoint["decision_config"].update(
            {"action_penalty": 0.0, "anchor_weight": ANCHOR_WEIGHT}
        )
        checkpoint["experiment_contract"] = {
            "schema": running_manifest["schema"],
            "stage": "q2",
            "navigation_command": "GT-route-derived command in Alpamayo prompt",
            "q_command_one_hot": "Go Straight/Turn Left/Turn Right",
            "forced_coc": "command-conditioned Alpamayo native CoC",
            "scene_feature": "raw perplexity from the same native CoC generation",
            "reward": reward_contract(),
            "target_contract": TARGET_CONTRACT,
            "objective_contract": OBJECTIVE_CONTRACT,
            "checkpoint_selection": CHECKPOINT_SELECTION,
            "member_split": expected_split,
            "normalization": "inherited unchanged from matching Q1 member",
            "inference_action_penalty": 0.0,
            "protocol_sha256": sha256(PROTOCOL_PATH),
            "d1_sha256": sha256(d1_path),
            "d2_sha256": sha256(d2_path),
            "q1_teacher_checkpoint_sha256": sha256(teacher_path),
            "q1_manifest_sha256": sha256(q1["manifest_path"]),
            "implementation_sha256": implementation_hashes,
            "data_firewall": preflight["data_firewall"],
        }
        temporary = path.with_suffix(".pt.tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(path)
        checkpoint_hash = sha256(path)
        checkpoint_hashes.append(checkpoint_hash)
        member_records.append(
            {
                "member_index": index,
                "seed": expected_split["seed"],
                "checkpoint": str(path.resolve()),
                "checkpoint_sha256": checkpoint_hash,
                "q1_teacher_checkpoint": str(teacher_path.resolve()),
                "q1_teacher_checkpoint_sha256": sha256(teacher_path),
                "best_epoch": summaries[index]["best_epoch"],
                "best_key": summaries[index]["best_key"],
                "train_command_counts": expected_split["train_command_counts"],
                "validation_command_counts": expected_split["validation_command_counts"],
                "normalization_inherited_exactly": True,
            }
        )

    completed_manifest = {
        **running_manifest,
        "status": "complete",
        "completed_at": utc_now(),
        "checkpoint_paths": [str(path.resolve()) for path in checkpoint_paths],
        "checkpoint_sha256": checkpoint_hashes,
        "member_results": member_records,
        "upstream_summaries": summaries,
        "d2_source_contract": {
            "manifest": d2_manifest,
            "validation_sha256": sha256(d2_path.with_suffix(".validation.json")),
            "validation_status": d2_validation["status"],
        },
    }
    atomic_json(output / "experiment_manifest.json", completed_manifest)
    print(
        json.dumps(
            {
                key: value
                for key, value in completed_manifest.items()
                if key not in {"upstream_summaries", "member_split", "d2_source_contract"}
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
