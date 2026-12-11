"""Train the command-conditioned NuRec Q1 ensemble on the validated D1 replay."""

from __future__ import annotations

from ..settings import CODE_ROOT

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from .common import (
    COMMANDS,
    EXPECTED_GPU_UUID,
    EXPERIMENT_ROOT,
    PROTOCOL_PATH,
    Q2B04_SRC,
    atomic_json,
    ensure_jm_path,
    load_protocol,
    protocol_rows,
    reward_contract,
    sha256,
    text_sha256,
    utc_now,
)

DEFAULT_D1 = EXPERIMENT_ROOT / "outputs" / "replay" / "d1.npz"
DEFAULT_OUTPUT = EXPERIMENT_ROOT / "outputs" / "checkpoints" / "q1_anchor0p5_lambda0p01"
DEFAULT_PREFLIGHT = EXPERIMENT_ROOT / "outputs" / "q1_training_preflight_anchor0p5_lambda0p01.json"

ENSEMBLE_SEEDS = (42, 1042, 2042, 3042)
TRAIN_QUOTA = {"Go Straight": 60, "Turn Left": 13, "Turn Right": 17}
VALIDATION_QUOTA = {"Go Straight": 20, "Turn Left": 4, "Turn Right": 6}

ANCHOR_WEIGHT = 0.5
PENALTY_LAMBDA = 0.01
ANCHOR_DEPARTURE_FACTOR = 0.5
TARGET_CLIP = (-4.0, 4.0)

TARGET_CONTRACT = {
    "name": "nurec_gt_regularized_advantage_anchor0p5_lambda0p01_v1",
    "source_target": "candidate_reward - same-state w=1 reward",
    "formula": (
        "clip(advantage - (C(w) - C(base_w)), -4, 4), where C(w)=0.01*(0.5*I[w!=0.5]+abs(w-0.5))"
    ),
    "baseline_weight": 1.0,
    "anchor_weight": ANCHOR_WEIGHT,
    "lambda": PENALTY_LAMBDA,
    "anchor_departure_factor": ANCHOR_DEPARTURE_FACTOR,
    "target_clip": list(TARGET_CLIP),
    "penalty_application": "training_target_once",
    "inference_action_penalty": 0.0,
}

CHECKPOINT_SELECTION = {
    "name": "raw_gt_reward_first_v1",
    "ordered_criteria": [
        "maximize validation chosen_mean_raw_advantage",
        "minimize validation harmful_fraction",
        "minimize validation target_RMSE",
        "minimize validation anchor0p5_departure_fraction",
    ],
    "numeric_change_penalty": 0.0,
    "numeric_harm_penalty": 0.0,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d1", type=Path, default=DEFAULT_D1)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def action_cost(weights: np.ndarray) -> np.ndarray:
    values = np.asarray(weights, dtype=np.float32)
    departure = (np.abs(values - ANCHOR_WEIGHT) > 1e-6).astype(np.float32)
    return PENALTY_LAMBDA * (ANCHOR_DEPARTURE_FACTOR * departure + np.abs(values - ANCHOR_WEIGHT))


def regularized_target(
    advantage: np.ndarray,
    actions: np.ndarray,
    base_weights: np.ndarray,
) -> np.ndarray:
    penalty_delta = action_cost(actions) - action_cost(base_weights)
    return np.clip(
        np.asarray(advantage, dtype=np.float32) - penalty_delta,
        TARGET_CLIP[0],
        TARGET_CLIP[1],
    ).astype(np.float32)


def command_counts(scene_ids: set[str], scene_commands: dict[str, str]) -> dict[str, int]:
    counts = Counter(scene_commands[scene_id] for scene_id in scene_ids)
    return {command: int(counts.get(command, 0)) for command in COMMANDS}


def load_scene_commands(d1_path: Path) -> tuple[set[str], dict[str, str]]:
    with np.load(d1_path, allow_pickle=False) as replay:
        scene_ids = replay["scene_ids"].astype(str)
        commands = replay["q_commands"].astype(str)
    values: dict[str, set[str]] = defaultdict(set)
    for scene_id, command in zip(scene_ids, commands, strict=True):
        values[scene_id].add(command)
    invalid = {scene_id: sorted(items) for scene_id, items in values.items() if len(items) != 1}
    if invalid:
        raise RuntimeError(f"Scene command is not invariant: {invalid}")
    mapping = {scene_id: next(iter(items)) for scene_id, items in values.items()}
    if set(mapping.values()) != set(COMMANDS):
        raise RuntimeError(f"unexpected command set: {sorted(set(mapping.values()))}")
    return set(mapping), mapping


def stratified_split(
    observed_scene_ids: np.ndarray,
    seed: int,
    all_scene_ids: set[str],
    scene_commands: dict[str, str],
) -> tuple[set[str], set[str]]:
    observed = set(np.unique(observed_scene_ids.astype(str)).tolist())
    if observed != all_scene_ids:
        raise RuntimeError("canonical trainer did not present the complete train120 replay")
    rng = np.random.default_rng(seed)
    train: set[str] = set()
    validation: set[str] = set()
    for command in COMMANDS:
        candidates = np.asarray(
            sorted(scene_id for scene_id in observed if scene_commands[scene_id] == command),
            dtype=str,
        )
        rng.shuffle(candidates)
        validation_count = VALIDATION_QUOTA[command]
        validation.update(candidates[:validation_count].tolist())
        train.update(candidates[validation_count:].tolist())
    if train & validation or train | validation != observed:
        raise RuntimeError("member split is not a disjoint partition of train120")
    if command_counts(train, scene_commands) != TRAIN_QUOTA:
        raise RuntimeError(f"member {seed} train quota mismatch")
    if command_counts(validation, scene_commands) != VALIDATION_QUOTA:
        raise RuntimeError(f"member {seed} validation quota mismatch")
    return train, validation


def build_split_manifest(all_scene_ids: set[str], scene_commands: dict[str, str]) -> dict[str, Any]:
    members: list[dict[str, Any]] = []
    for index, seed in enumerate(ENSEMBLE_SEEDS):
        train, validation = stratified_split(
            np.asarray(sorted(all_scene_ids)), seed, all_scene_ids, scene_commands
        )
        train_ids = sorted(train)
        validation_ids = sorted(validation)
        members.append(
            {
                "member_index": index,
                "seed": seed,
                "train_count": len(train_ids),
                "validation_count": len(validation_ids),
                "train_command_counts": command_counts(train, scene_commands),
                "validation_command_counts": command_counts(validation, scene_commands),
                "train_scene_ids": train_ids,
                "validation_scene_ids": validation_ids,
                "train_scene_ids_sha256": text_sha256("\n".join(train_ids) + "\n"),
                "validation_scene_ids_sha256": text_sha256("\n".join(validation_ids) + "\n"),
            }
        )
    return {
        "method": "independent command-stratified random 90/30 per ensemble member",
        "train_quota": TRAIN_QUOTA,
        "validation_quota": VALIDATION_QUOTA,
        "members": members,
    }


def penalty_table() -> list[dict[str, float]]:
    actions = np.asarray((0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0), dtype=np.float32)
    costs = action_cost(actions)
    base_cost = float(action_cost(np.asarray([1.0], dtype=np.float32))[0])
    return [
        {
            "w": float(weight),
            "cost": float(cost),
            "target_adjustment_vs_w1": float(-(cost - base_cost)),
        }
        for weight, cost in zip(actions, costs, strict=True)
    ]


def validate_inputs(d1_path: Path) -> tuple[set[str], dict[str, str]]:
    protocol = load_protocol()
    d1_manifest_path = d1_path.with_suffix(".manifest.json")
    d1_validation_path = d1_path.with_suffix(".validation.json")
    d1_manifest = json.loads(d1_manifest_path.read_text(encoding="utf-8"))
    d1_validation = json.loads(d1_validation_path.read_text(encoding="utf-8"))
    if not (
        d1_manifest.get("status") == "complete"
        and d1_manifest.get("stage") == "d1"
        and d1_manifest.get("sha256") == sha256(d1_path)
        and d1_manifest.get("protocol_sha256") == sha256(PROTOCOL_PATH)
        and d1_manifest.get("reward") == reward_contract()
        and d1_validation.get("status") == "valid"
        and d1_validation.get("replay_sha256") == sha256(d1_path)
        and int(d1_validation.get("scenes", -1)) == 120
        and int(d1_validation.get("groups", -1)) == 2400
        and int(d1_validation.get("rows", -1)) == 16800
    ):
        raise RuntimeError("validated D1 replay contract mismatch")
    all_scene_ids, scene_commands = load_scene_commands(d1_path)
    protocol_scene_ids = set(protocol_rows(protocol))
    if all_scene_ids != protocol_scene_ids:
        raise RuntimeError("D1 Scene membership differs from frozen train120")
    expected = {"Go Straight": 80, "Turn Left": 17, "Turn Right": 23}
    if command_counts(all_scene_ids, scene_commands) != expected:
        raise RuntimeError("D1 command distribution mismatch")
    return all_scene_ids, scene_commands


def preflight_payload(
    d1_path: Path,
    split_manifest: dict[str, Any],
) -> dict[str, Any]:
    with np.load(d1_path, allow_pickle=False) as replay:
        advantages = replay["advantage"].astype(np.float32)
        actions = replay["actions"][:, 0].astype(np.float32)
        base_weights = replay["base_w"].astype(np.float32)
        targets = regularized_target(advantages, actions, base_weights)
        base_mask = np.isclose(actions, 1.0)
        if not np.all(targets[base_mask] == 0.0):
            raise RuntimeError("w=1 target is not exactly zero")
    return {
        "schema": "nurec_gt_timed_command_q1_training_preflight_v1",
        "status": "valid",
        "validated_at": utc_now(),
        "d1_path": str(d1_path.resolve()),
        "d1_sha256": sha256(d1_path),
        "target_contract": TARGET_CONTRACT,
        "penalty_table": penalty_table(),
        "checkpoint_selection": CHECKPOINT_SELECTION,
        "member_split": split_manifest,
        "target_stats": {
            "count": len(targets),
            "min": float(targets.min()),
            "mean": float(targets.mean()),
            "max": float(targets.max()),
            "w1_exact_zero_count": int(base_mask.sum()),
        },
    }


def verify_training_device(device: str) -> None:
    if not device.startswith("cuda"):
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != EXPECTED_GPU_UUID:
        raise RuntimeError(
            "Q1 CUDA training requires physical GPU1 UUID as the only visible device"
        )
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one visible CUDA device")


def main() -> None:
    args = parse_args()
    if not args.validate_only:
        from .common import guard_new_training

        guard_new_training(args.output)
    d1_path = ensure_jm_path(args.d1)
    output = ensure_jm_path(args.output)
    all_scene_ids, scene_commands = validate_inputs(d1_path)
    split_manifest = build_split_manifest(all_scene_ids, scene_commands)
    preflight = preflight_payload(d1_path, split_manifest)
    atomic_json(DEFAULT_PREFLIGHT, preflight)
    if args.validate_only:
        print(json.dumps(preflight, indent=2), flush=True)
        return

    verify_training_device(args.device)
    output.mkdir(parents=True, exist_ok=True)
    implementation_hashes = {
        "runner": sha256(Path(__file__).resolve()),
        "common": sha256(CODE_ROOT / "common.py"),
        "canonical_train": sha256(Q2B04_SRC / "q2b04" / "train.py"),
        "canonical_q_policy": sha256(Q2B04_SRC / "q2b04" / "q_policy.py"),
    }
    running_manifest = {
        "schema": "nurec_gt_timed_command_q1_ensemble_v1",
        "status": "running",
        "started_at": utc_now(),
        "stage": "q1",
        "epochs": args.epochs,
        "training_device": args.device,
        "members": 4,
        "d1_path": str(d1_path.resolve()),
        "d1_sha256": sha256(d1_path),
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "reward": reward_contract(),
        "target_contract": TARGET_CONTRACT,
        "checkpoint_selection": CHECKPOINT_SELECTION,
        "member_split": split_manifest,
        "normalization": "independent train90-only mean/std per member",
        "inference": {"action_penalty": 0.0, "anchor_weight_metadata": 0.5},
        "implementation_sha256": implementation_hashes,
    }
    atomic_json(output / "experiment_manifest.json", running_manifest)

    import coc_cfg_alpasim._vendor.q2b04.train as training

    original_decision_eval = training._decision_eval

    def member_split(scene_ids: np.ndarray, seed: int) -> tuple[set[str], set[str]]:
        return stratified_split(scene_ids, seed, all_scene_ids, scene_commands)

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

    # Override only inside this experiment process. The canonical source stays untouched.
    training._split = member_split
    training.regularized_target = regularized_target
    training._decision_eval = decision_eval
    training._selection_key = selection_key
    summaries = training.train_ensemble(
        "q1",
        d1_path,
        output,
        epochs=args.epochs,
        device=args.device,
    )

    checkpoint_paths = sorted(output.glob("seed*.pt"))
    if len(checkpoint_paths) != 4:
        raise RuntimeError(f"expected four checkpoints, found {checkpoint_paths}")
    checkpoint_hashes: list[str] = []
    member_records: list[dict[str, Any]] = []
    expected_members = {row["member_index"]: row for row in split_manifest["members"]}
    for index, path in enumerate(checkpoint_paths):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        expected_split = expected_members[index]
        actual_train = checkpoint["split"]["train_scenes"]
        actual_validation = checkpoint["split"]["val_scenes"]
        if (
            actual_train != expected_split["train_scene_ids"]
            or actual_validation != expected_split["validation_scene_ids"]
        ):
            raise RuntimeError(f"checkpoint split mismatch: {path}")
        normalization = checkpoint["normalization"]
        normalization["scene_feature_mode"] = "raw_perplexity"
        normalization["target_name"] = TARGET_CONTRACT["name"]
        normalization["target_meta"] = TARGET_CONTRACT
        normalization["state_feature_groups"] = [
            "command(route-derived one-hot)",
            "step_time",
            "base_previous_weight",
            "velocity_geometry",
            "latent_velocity_statistics",
        ]
        checkpoint["target_meta"] = TARGET_CONTRACT
        checkpoint["train_config"].update(
            {
                "target": TARGET_CONTRACT["name"],
                "change_cost": PENALTY_LAMBDA * ANCHOR_DEPARTURE_FACTOR,
                "magnitude_cost": PENALTY_LAMBDA,
                "target_anchor_weight": ANCHOR_WEIGHT,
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
            "navigation_command": "GT-route-derived command in Alpamayo prompt",
            "q_command_one_hot": "Go Straight/Turn Left/Turn Right",
            "forced_coc": "command-conditioned Alpamayo native CoC",
            "scene_feature": "raw perplexity from the same native CoC generation",
            "reward": reward_contract(),
            "target_contract": TARGET_CONTRACT,
            "checkpoint_selection": CHECKPOINT_SELECTION,
            "member_split": expected_split,
            "normalization": "this member's train90 only",
            "inference_action_penalty": 0.0,
            "protocol_sha256": sha256(PROTOCOL_PATH),
            "d1_sha256": sha256(d1_path),
            "implementation_sha256": implementation_hashes,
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
                "best_epoch": summaries[index]["best_epoch"],
                "best_key": summaries[index]["best_key"],
                "train_command_counts": expected_split["train_command_counts"],
                "validation_command_counts": expected_split["validation_command_counts"],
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
    }
    atomic_json(output / "experiment_manifest.json", completed_manifest)
    print(
        json.dumps(
            {
                key: value
                for key, value in completed_manifest.items()
                if key not in {"upstream_summaries", "member_split"}
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
