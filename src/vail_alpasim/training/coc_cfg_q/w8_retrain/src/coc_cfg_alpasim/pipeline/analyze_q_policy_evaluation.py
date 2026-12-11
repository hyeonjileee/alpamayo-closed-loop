"""Strict paired Eval358 analysis for the frozen Q2/Q3 policy iterations."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from .common import (
    ACTION_VALUES,
    ATTENTION_IMPLEMENTATION,
    COC_ROOT,
    COMMANDS,
    DEVICE,
    DIFFUSION_SEEDS,
    EXPECTED_GPU_UUID,
    MODEL_ID,
    MODEL_REVISION,
    NUM_STEPS,
    PROTOCOL_PATH,
    REWARD_WEIGHTS,
    SCENE_ROOT,
    atomic_json,
    ensure_jm_path,
    load_protocol,
    load_reward_scales,
    raw_trajectory_metrics,
    read_ids,
    reward_contract,
    sha256,
    text_sha256,
)
from .evaluate_fixed_extremes import ANALYSIS_ROLE as FIXED_ANALYSIS_ROLE
from .evaluate_fixed_extremes import CONDITIONS as FIXED_EXTREME_CONDITIONS
from .evaluate_fixed_extremes import DEFAULT_OUTPUT as FIXED_EVAL_ROOT
from .evaluate_fixed_extremes import FIXED_WEIGHTS as FIXED_EXTREME_WEIGHTS
from .evaluate_fixed_extremes import MANIFEST_SCHEMA as FIXED_MANIFEST_SCHEMA
from .evaluate_fixed_extremes import ROW_SCHEMA as FIXED_ROW_SCHEMA
from .evaluate_q1 import CONDITIONS as Q1_CONDITIONS
from .evaluate_q1 import DEFAULT_OUTPUT as Q1_EVAL_ROOT
from .evaluate_q1 import FIXED_WEIGHTS as Q1_FIXED_WEIGHTS
from .evaluate_q1 import MANIFEST_SCHEMA as Q1_MANIFEST_SCHEMA
from .evaluate_q1 import ROW_SCHEMA as Q1_ROW_SCHEMA
from .evaluate_q_policy import (
    ANALYSIS_ROLE,
    DEFAULT_IDS,
    MANIFEST_SCHEMA_TEMPLATE,
    ROW_SCHEMA_TEMPLATE,
    STAGES,
)
from .train_q1 import TARGET_CONTRACT

BOOTSTRAP_SEED = 260904
BOOTSTRAP_SAMPLES = 5000
EXPECTED_SCENES = 358
EXPECTED_COMMAND_COUNTS = {
    "Go Straight": 328,
    "Turn Left": 12,
    "Turn Right": 18,
}
DEPLOYMENT_COUNTS = {"Go Straight": 846, "Turn Left": 29, "Turn Right": 41}
METRICS = ("reward", "ade3_m", "ade5_m", "fde3_m", "fde5_m")
FIXED_WEIGHTS = {**Q1_FIXED_WEIGHTS, **FIXED_EXTREME_WEIGHTS}
BASELINE_CONDITIONS = (
    "prompt_only_w0",
    "fixed_w0p25",
    "fixed_w0p5",
    "default_w1",
    "fixed_w2",
)
Q2_EVAL_ROOT = Path(STAGES["q2"]["output"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=tuple(STAGES))
    parser.add_argument("--scene-ids", type=Path, default=DEFAULT_IDS)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--q2-evaluation", type=Path, default=Q2_EVAL_ROOT)
    parser.add_argument("--q1-evaluation", type=Path, default=Q1_EVAL_ROOT)
    parser.add_argument("--fixed-evaluation", type=Path, default=FIXED_EVAL_ROOT)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected a JSON object: {path}")
    return value


def atomic_text(path: Path, value: str) -> None:
    target = ensure_jm_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.parent / f".{target.name}.tmp-{os.getpid()}"
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, target)


def finite_array(value: Any, shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"expected finite array {shape}, got {array.shape}")
    return array


def validate_model_placement(manifest: dict[str, Any], label: str) -> None:
    placement = manifest.get("model_placement", {})
    parameter_count = int(placement.get("parameter_count", -1))
    if not (
        placement.get("requested_physical_gpu") == 1
        and placement.get("cuda_visible_devices") == EXPECTED_GPU_UUID
        and placement.get("torch_device_count") == 1
        and int(placement.get("total_memory_bytes", -1)) >= 80 * 1024**3
        and placement.get("model_device") == DEVICE
        and placement.get("model_id") == MODEL_ID
        and placement.get("model_revision") == MODEL_REVISION
        and placement.get("dtype") == "bfloat16"
        and placement.get("quantization") == "none"
        and placement.get("attention") == ATTENTION_IMPLEMENTATION
        and parameter_count > 0
        and placement.get("parameter_devices") == {DEVICE: parameter_count}
        and placement.get("parameter_dtypes") == {"bfloat16": parameter_count}
    ):
        raise RuntimeError(f"{label} GPU1/model placement contract mismatch")


def validate_inventory(root: Path, ids: list[str]) -> str:
    scene_root = root / "scenes"
    errors = sorted(scene_root.glob("*.error.json"))
    paths = sorted(
        path for path in scene_root.glob("*.json") if not path.name.endswith(".error.json")
    )
    if errors or len(paths) != len(ids) or {path.stem for path in paths} != set(ids):
        raise RuntimeError(
            f"incomplete Scene inventory: {root} rows={len(paths)} errors={len(errors)}"
        )
    return text_sha256(
        "".join(f"{scene_id} {sha256(scene_root / f'{scene_id}.json')}\n" for scene_id in ids)
    )


def validate_q1_manifest(root: Path, ids: list[str]) -> tuple[dict[str, Any], str]:
    path = root / "manifest.json"
    manifest = read_json(path)
    if not (
        manifest.get("schema") == Q1_MANIFEST_SCHEMA
        and manifest.get("status") == "complete"
        and int(manifest.get("requested", -1)) == len(ids) == EXPECTED_SCENES
        and int(manifest.get("complete", -1)) == len(ids)
        and int(manifest.get("errors", -1)) == 0
        and manifest.get("error_rows") == []
        and tuple(manifest.get("conditions", [])) == Q1_CONDITIONS
        and tuple(manifest.get("seeds", [])) == DIFFUSION_SEEDS
        and manifest.get("eval_ids_sha256") == sha256(DEFAULT_IDS)
        and manifest.get("protocol_sha256") == sha256(PROTOCOL_PATH)
        and manifest.get("q1_target_contract") == TARGET_CONTRACT
        and manifest.get("inference_action_penalty") == 0.0
        and manifest.get("reward") == reward_contract()
        and set(manifest.get("source_contract", {})) == set(ids)
    ):
        raise RuntimeError("Q1 Eval358 manifest contract mismatch")
    validate_model_placement(manifest, "Q1 Eval358")
    return manifest, sha256(path)


def validate_fixed_manifest(
    root: Path,
    ids: list[str],
    q1_manifest: dict[str, Any],
    q1_manifest_hash: str,
) -> tuple[dict[str, Any], str]:
    path = root / "manifest.json"
    manifest = read_json(path)
    if not (
        manifest.get("schema") == FIXED_MANIFEST_SCHEMA
        and manifest.get("status") == "complete"
        and int(manifest.get("requested", -1)) == len(ids)
        and int(manifest.get("complete", -1)) == len(ids)
        and int(manifest.get("errors", -1)) == 0
        and manifest.get("error_rows") == []
        and tuple(manifest.get("conditions", [])) == FIXED_EXTREME_CONDITIONS
        and manifest.get("fixed_weights") == FIXED_EXTREME_WEIGHTS
        and manifest.get("analysis_role") == FIXED_ANALYSIS_ROLE
        and tuple(manifest.get("seeds", [])) == DIFFUSION_SEEDS
        and manifest.get("eval_ids_sha256") == sha256(DEFAULT_IDS)
        and manifest.get("protocol_sha256") == q1_manifest.get("protocol_sha256")
        and manifest.get("reward_scales_sha256") == q1_manifest.get("reward_scales_sha256")
        and manifest.get("reference_q1_eval_manifest_sha256") == q1_manifest_hash
        and manifest.get("reference_q1_checkpoint_sha256") == q1_manifest.get("checkpoint_sha256")
        and manifest.get("reward") == reward_contract()
        and set(manifest.get("source_contract", {})) == set(ids)
    ):
        raise RuntimeError("fixed-extremes Eval358 manifest contract mismatch")
    validate_model_placement(manifest, "fixed-extremes Eval358")
    return manifest, sha256(path)


def validate_policy_training(stage: str) -> tuple[dict[str, Any], dict[str, Any]]:
    config = STAGES[stage]
    checkpoint_root = Path(config["checkpoint_root"])
    manifest_path = checkpoint_root / "experiment_manifest.json"
    validation_path = checkpoint_root / "validation.json"
    manifest = read_json(manifest_path)
    validation = read_json(validation_path)
    checkpoints = [checkpoint_root / f"seed{index}.pt" for index in range(4)]
    actual_checkpoints = set(checkpoint_root.glob("seed*.pt"))
    hashes = [sha256(path) for path in checkpoints]
    firewall = manifest.get("data_firewall", {})
    required_false = {
        "eval358_used",
        "reserve438_used",
        "post_hoc_fixed_weight_results_used",
    }
    if stage == "q3":
        required_false.add("eval288_post_selection_untouched_used")
    if not (
        manifest.get("schema") == config["checkpoint_schema"]
        and manifest.get("status") == "complete"
        and manifest.get("stage") == stage
        and manifest.get("target_contract") == TARGET_CONTRACT
        and manifest.get("inference", {}).get("action_penalty") == 0.0
        and actual_checkpoints == set(checkpoints)
        and manifest.get("checkpoint_sha256") == hashes
        and manifest.get("checkpoint_paths") == [str(path.resolve()) for path in checkpoints]
        and len(checkpoints) == 4
        and validation.get("schema") == config["validation_schema"]
        and validation.get("status") == "valid"
        and validation.get("errors") == []
        and validation.get("manifest_sha256") == sha256(manifest_path)
        and validation.get("target_contract") == TARGET_CONTRACT
        and validation.get("inference_action_penalty") == 0.0
        and int(validation.get("members", -1)) == 4
        and firewall.get("training_scene_source") == "frozen train120 only"
        and all(firewall.get(key) is False for key in required_false)
    ):
        raise RuntimeError(f"{stage.upper()} training/validation contract mismatch")
    return manifest, validation


def validate_policy_eval_manifest(
    stage: str,
    root: Path,
    ids: list[str],
    q1_manifest: dict[str, Any],
    q1_manifest_hash: str,
) -> tuple[dict[str, Any], str]:
    training, training_validation = validate_policy_training(stage)
    path = root / "manifest.json"
    manifest = read_json(path)
    checkpoint_root = Path(STAGES[stage]["checkpoint_root"])
    checkpoint_hashes = [sha256(item) for item in sorted(checkpoint_root.glob("seed*.pt"))]
    training_manifest_path = checkpoint_root / "experiment_manifest.json"
    training_validation_path = checkpoint_root / "validation.json"
    expected_schema = MANIFEST_SCHEMA_TEMPLATE.format(stage=stage)
    if not (
        manifest.get("schema") == expected_schema
        and manifest.get("status") == "complete"
        and manifest.get("stage") == stage
        and manifest.get("analysis_role") == ANALYSIS_ROLE
        and int(manifest.get("requested", -1)) == len(ids)
        and int(manifest.get("complete", -1)) == len(ids)
        and int(manifest.get("errors", -1)) == 0
        and manifest.get("error_rows") == []
        and manifest.get("conditions") == [stage]
        and tuple(manifest.get("seeds", [])) == DIFFUSION_SEEDS
        and int(manifest.get("diffusion_steps", -1)) == NUM_STEPS
        and manifest.get("checkpoint_sha256") == checkpoint_hashes
        and manifest.get("policy_manifest_sha256") == sha256(training_manifest_path)
        and manifest.get("policy_validation_sha256") == sha256(training_validation_path)
        and manifest.get("target_contract") == TARGET_CONTRACT
        and manifest.get("inference_action_penalty") == 0.0
        and manifest.get("reward") == reward_contract()
        and manifest.get("reference_q1_eval_manifest_sha256") == q1_manifest_hash
        and manifest.get("reward_scales_sha256") == q1_manifest.get("reward_scales_sha256")
        and manifest.get("protocol_sha256") == q1_manifest.get("protocol_sha256")
        and manifest.get("eval_ids_sha256") == sha256(DEFAULT_IDS)
        and manifest.get("training_manifest") == training
        and manifest.get("training_validation_sha256") == sha256(training_validation_path)
        and manifest.get("training_validation_status") == training_validation.get("status")
        and set(manifest.get("source_contract", {})) == set(ids)
    ):
        raise RuntimeError(f"{stage.upper()} Eval358 manifest contract mismatch")
    validate_model_placement(manifest, f"{stage.upper()} Eval358")
    return manifest, sha256(path)


def validate_guidance(
    scene_id: str,
    condition: str,
    weights: np.ndarray,
    guidance: Any,
) -> None:
    if not isinstance(guidance, list) or len(guidance) != NUM_STEPS:
        raise RuntimeError(f"missing guidance: {scene_id}/{condition}")
    actions = np.asarray(ACTION_VALUES, dtype=np.float64)
    for step, item in enumerate(guidance):
        q_mean = finite_array(item.get("q_mean"), (len(ACTION_VALUES),))
        q_std = finite_array(item.get("q_std"), (len(ACTION_VALUES),))
        score = finite_array(item.get("score"), (len(ACTION_VALUES),))
        selected = float(weights[step])
        expected = float(actions[int(np.argmax(score))])
        if not (
            int(item.get("step", -1)) == step
            and np.all(q_std >= 0.0)
            and np.allclose(score, q_mean, atol=1e-7, rtol=0.0)
            and float(item.get("weight", math.nan)) == selected
            and float(item.get("selected_weight", math.nan)) == selected
            and expected == selected
        ):
            raise RuntimeError(f"invalid Q guidance: {scene_id}/{condition}/step{step}")


def validate_rollouts(
    scene_id: str,
    condition: str,
    rollouts: Any,
    gt: np.ndarray,
    scales: dict[str, float],
    discrepancy: dict[str, float | int],
) -> None:
    if not isinstance(rollouts, list) or len(rollouts) != len(DIFFUSION_SEEDS):
        raise RuntimeError(f"rollout count mismatch: {scene_id}/{condition}")
    if [int(item.get("seed", -1)) for item in rollouts] != list(DIFFUSION_SEEDS):
        raise RuntimeError(f"seed order mismatch: {scene_id}/{condition}")
    for rollout in rollouts:
        trajectory = finite_array(rollout.get("trajectory_4hz_xy_m"), (20, 2))
        weights = finite_array(rollout.get("selected_weights"), (NUM_STEPS,))
        if condition in FIXED_WEIGHTS:
            if not np.allclose(weights, FIXED_WEIGHTS[condition], atol=0.0, rtol=0.0):
                raise RuntimeError(f"fixed action mismatch: {scene_id}/{condition}")
        else:
            if not np.isin(weights, np.asarray(ACTION_VALUES, dtype=np.float64)).all():
                raise RuntimeError(f"action support mismatch: {scene_id}/{condition}")
            validate_guidance(scene_id, condition, weights, rollout.get("guidance"))

        recomputed = raw_trajectory_metrics(trajectory, gt)
        cost = sum(
            REWARD_WEIGHTS[key] * recomputed[f"{key}_m"] / scales[key] for key in REWARD_WEIGHTS
        )
        expected = {
            **recomputed,
            "normalized_cost": float(cost),
            "reward": float(-cost),
        }
        stored_metrics = rollout.get("metrics", {})
        stored_reward = float(rollout.get("reward", math.nan))
        if not math.isfinite(stored_reward):
            raise RuntimeError(f"non-finite reward: {scene_id}/{condition}")
        for key, value in expected.items():
            stored = float(stored_metrics.get(key, math.nan))
            difference = abs(stored - value)
            discrepancy["max_abs"] = max(float(discrepancy["max_abs"]), difference)
            if not math.isclose(stored, value, abs_tol=1e-7, rel_tol=1e-7):
                raise RuntimeError(
                    f"recomputed {key} mismatch: {scene_id}/{condition} "
                    f"stored={stored} expected={value}"
                )
        reward_difference = abs(stored_reward - expected["reward"])
        discrepancy["max_abs"] = max(float(discrepancy["max_abs"]), reward_difference)
        if not math.isclose(stored_reward, expected["reward"], abs_tol=1e-7, rel_tol=1e-7):
            raise RuntimeError(f"recomputed reward mismatch: {scene_id}/{condition}")
        discrepancy["rollouts_checked"] = int(discrepancy["rollouts_checked"]) + 1


def summarize_rollouts(rollouts: list[dict[str, Any]]) -> dict[str, float]:
    return {
        metric: float(
            np.mean(
                [
                    float(row["reward"]) if metric == "reward" else float(row["metrics"][metric])
                    for row in rollouts
                ]
            )
        )
        for metric in METRICS
    }


def validate_scene_fields(scene_id: str, rows: list[dict[str, Any]]) -> None:
    for key in ("scene_id", "command", "nav_text", "coc_text", "raw_perplexity"):
        values = [row.get(key) for row in rows]
        if any(value != values[0] for value in values[1:]):
            raise RuntimeError(f"paired field mismatch: {scene_id}/{key}")


def validate_adaptive_row(
    stage: str,
    row: dict[str, Any],
    manifest: dict[str, Any],
    q1_contract: dict[str, Any],
    q1_manifest_hash: str,
) -> None:
    scene_id = str(row.get("scene_id"))
    contract = manifest["source_contract"].get(scene_id, {}).get("contract")
    if not (
        row.get("schema") == ROW_SCHEMA_TEMPLATE.format(stage=stage)
        and row.get("status") == "complete"
        and row.get("contract") == contract
        and set(row.get("conditions", {})) == {stage}
        and contract.get("scene_id") == scene_id
        and contract.get("reference_q1_source_contract") == q1_contract
        and contract.get("reference_q1_eval_manifest_sha256") == q1_manifest_hash
        and contract.get("checkpoint_sha256") == manifest.get("checkpoint_sha256")
        and contract.get("policy_manifest_sha256") == manifest.get("policy_manifest_sha256")
        and contract.get("policy_validation_sha256") == manifest.get("policy_validation_sha256")
        and contract.get("reward_scales_sha256") == manifest.get("reward_scales_sha256")
        and contract.get("protocol_sha256") == manifest.get("protocol_sha256")
        and contract.get("eval_ids_sha256") == manifest.get("eval_ids_sha256")
        and contract.get("analysis_role") == ANALYSIS_ROLE
        and contract.get("condition") == stage
        and contract.get("seeds") == list(DIFFUSION_SEEDS)
        and int(contract.get("diffusion_steps", -1)) == NUM_STEPS
        and contract.get("inference_action_penalty") == 0.0
    ):
        raise RuntimeError(f"adaptive Scene contract mismatch: {scene_id}/{stage}")


def load_joined_rows(
    ids: list[str],
    q1_root: Path,
    fixed_root: Path,
    adaptive_roots: dict[str, Path],
    q1_manifest: dict[str, Any],
    q1_manifest_hash: str,
    fixed_manifest: dict[str, Any],
    adaptive_manifests: dict[str, dict[str, Any]],
    conditions: tuple[str, ...],
    scales: dict[str, float],
) -> tuple[list[dict[str, Any]], dict[str, float | int]]:
    protocol_rows = {str(row["scene_id"]): row for row in load_protocol()["eval_scenes"]}
    discrepancy: dict[str, float | int] = {"rollouts_checked": 0, "max_abs": 0.0}
    joined: list[dict[str, Any]] = []
    for scene_id in ids:
        q1_row = read_json(q1_root / "scenes" / f"{scene_id}.json")
        fixed_row = read_json(fixed_root / "scenes" / f"{scene_id}.json")
        adaptive_rows = {
            stage: read_json(root / "scenes" / f"{scene_id}.json")
            for stage, root in adaptive_roots.items()
        }
        q1_contract = q1_manifest["source_contract"][scene_id]["contract"]
        fixed_contract = fixed_manifest["source_contract"][scene_id]["contract"]
        if not (
            q1_row.get("schema") == Q1_ROW_SCHEMA
            and q1_row.get("scene_id") == scene_id
            and q1_row.get("contract") == q1_contract
            and set(q1_row.get("conditions", {})) == set(Q1_CONDITIONS)
            and fixed_row.get("schema") == FIXED_ROW_SCHEMA
            and fixed_row.get("status") == "complete"
            and fixed_row.get("scene_id") == scene_id
            and fixed_row.get("contract") == fixed_contract
            and set(fixed_row.get("conditions", {})) == set(FIXED_EXTREME_CONDITIONS)
            and fixed_contract.get("reference_q1_source_contract") == q1_contract
            and fixed_contract.get("reference_q1_eval_manifest_sha256") == q1_manifest_hash
            and q1_row.get("model_placement") == q1_manifest.get("model_placement")
            and fixed_row.get("model_placement") == fixed_manifest.get("model_placement")
        ):
            raise RuntimeError(f"reference Scene contract mismatch: {scene_id}")
        for stage, row in adaptive_rows.items():
            validate_adaptive_row(
                stage,
                row,
                adaptive_manifests[stage],
                q1_contract,
                q1_manifest_hash,
            )
            if row.get("model_placement") != adaptive_manifests[stage].get("model_placement"):
                raise RuntimeError(f"adaptive Scene model placement mismatch: {scene_id}/{stage}")
        all_rows = [q1_row, fixed_row, *adaptive_rows.values()]
        validate_scene_fields(scene_id, all_rows)
        protocol_row = protocol_rows[scene_id]
        if not (
            q1_row["command"] == protocol_row["command"]
            and q1_row["nav_text"] == protocol_row["nav_text"]
            and q1_contract["scene_sha256"] == protocol_row["npz_sha256"]
        ):
            raise RuntimeError(f"protocol/Scene mismatch: {scene_id}")
        scene_path = SCENE_ROOT / f"{scene_id}.npz"
        coc_path = COC_ROOT / f"{scene_id}.json"
        if not (
            sha256(scene_path) == q1_contract["scene_sha256"]
            and sha256(coc_path) == q1_contract["coc_sha256"]
            and q1_contract["reward_scales_sha256"] == q1_manifest["reward_scales_sha256"]
            and q1_contract["protocol_sha256"] == q1_manifest["protocol_sha256"]
            and q1_contract["eval_ids_sha256"] == q1_manifest["eval_ids_sha256"]
            and q1_contract["seeds"] == list(DIFFUSION_SEEDS)
            and q1_contract["inference_action_penalty"] == 0.0
            and q1_contract["command"] == q1_row["command"]
            and q1_contract["nav_text"] == q1_row["nav_text"]
            and float(q1_contract["raw_perplexity"]) == float(q1_row["raw_perplexity"])
        ):
            raise RuntimeError(f"source file/hash contract mismatch: {scene_id}")
        with np.load(scene_path, allow_pickle=False) as archive:
            if str(archive["scene_id"]) != scene_id:
                raise RuntimeError(f"source Scene ID mismatch: {scene_id}")
            gt = archive["gt_trajectory_20"].astype(np.float32)
        if gt.shape != (20, 2) or not np.isfinite(gt).all():
            raise RuntimeError(f"invalid GT trajectory: {scene_id}")

        combined = {**q1_row["conditions"], **fixed_row["conditions"]}
        for stage, row in adaptive_rows.items():
            combined.update(row["conditions"])
        if set(combined) != set(conditions):
            raise RuntimeError(f"joined condition mismatch: {scene_id}")
        for condition in conditions:
            validate_rollouts(
                scene_id,
                condition,
                combined[condition],
                gt,
                scales,
                discrepancy,
            )
        joined.append(
            {
                "scene_id": scene_id,
                "command": str(q1_row["command"]),
                "raw_perplexity": float(q1_row["raw_perplexity"]),
                "rollouts": combined,
                "summary": {
                    condition: summarize_rollouts(combined[condition]) for condition in conditions
                },
            }
        )
    counts = Counter(row["command"] for row in joined)
    if {command: int(counts[command]) for command in COMMANDS} != EXPECTED_COMMAND_COUNTS:
        raise RuntimeError(f"Eval358 command distribution changed: {counts}")
    return joined, discrepancy


def aggregate(rows: list[dict[str, Any]], condition: str) -> dict[str, float]:
    return {
        metric: float(np.mean([row["summary"][condition][metric] for row in rows]))
        for metric in METRICS
    }


def performance_scope(rows: list[dict[str, Any]], conditions: tuple[str, ...]) -> dict[str, Any]:
    by_command: dict[str, dict[str, dict[str, float]]] = {}
    for command in COMMANDS:
        selected = [row for row in rows if row["command"] == command]
        if not selected:
            raise RuntimeError(f"no evaluation Scene for {command}")
        by_command[command] = {
            condition: aggregate(selected, condition) for condition in conditions
        }
    overall = {condition: aggregate(rows, condition) for condition in conditions}
    macro = {
        condition: {
            metric: float(np.mean([by_command[command][condition][metric] for command in COMMANDS]))
            for metric in METRICS
        }
        for condition in conditions
    }
    deployment_total = sum(DEPLOYMENT_COUNTS.values())
    deployment = {
        condition: {
            metric: float(
                sum(
                    DEPLOYMENT_COUNTS[command] * by_command[command][condition][metric]
                    for command in COMMANDS
                )
                / deployment_total
            )
            for metric in METRICS
        }
        for condition in conditions
    }
    return {
        "scenes": len(rows),
        "command_distribution": dict(Counter(row["command"] for row in rows)),
        "overall_micro": overall,
        "by_command": by_command,
        "command_macro": macro,
        "deployment_weighted_846_29_41": deployment,
    }


def build_bootstrap_draws(labels: np.ndarray) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws: dict[str, np.ndarray] = {}
    for command in COMMANDS:
        indices = np.flatnonzero(labels == command)
        if len(indices) == 0:
            raise RuntimeError(f"bootstrap stratum is empty: {command}")
        selected = np.empty((BOOTSTRAP_SAMPLES, len(indices)), dtype=np.int64)
        for sample in range(BOOTSTRAP_SAMPLES):
            selected[sample] = rng.choice(indices, size=len(indices), replace=True)
        draws[command] = selected
    return draws


def bootstrap_statistics(
    values: np.ndarray,
    labels: np.ndarray,
    draws: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    command_samples = {command: values[draws[command]].mean(axis=1) for command in COMMANDS}
    overall = sum(
        int(np.sum(labels == command)) * command_samples[command] for command in COMMANDS
    ) / len(values)
    macro = np.mean(np.stack(list(command_samples.values())), axis=0)
    deployment_total = sum(DEPLOYMENT_COUNTS.values())
    deployment = (
        sum(DEPLOYMENT_COUNTS[command] * command_samples[command] for command in COMMANDS)
        / deployment_total
    )
    return {
        "overall_micro": overall,
        "command_macro": macro,
        "deployment_weighted_846_29_41": deployment,
        **{f"command:{command}": value for command, value in command_samples.items()},
    }


def delta_point_summary(values: np.ndarray, bootstrap: np.ndarray, metric: str) -> dict[str, Any]:
    return {
        "mean_delta": float(np.mean(values)),
        "median_delta": float(np.median(values)),
        "ci95": [
            float(np.quantile(bootstrap, 0.025)),
            float(np.quantile(bootstrap, 0.975)),
        ],
        "improved_fraction": float(
            np.mean(values > 0.0) if metric == "reward" else np.mean(values < 0.0)
        ),
    }


def contrast_summary(
    rows: list[dict[str, Any]],
    left: str,
    right: str,
    draws: dict[str, np.ndarray],
) -> dict[str, Any]:
    labels = np.asarray([row["command"] for row in rows])
    result: dict[str, Any] = {
        "left": left,
        "right": right,
        "delta_semantics": "left-minus-right; reward positive and error negative are improvements",
        "overall_micro": {},
        "by_command": {command: {} for command in COMMANDS},
        "command_macro": {},
        "deployment_weighted_846_29_41": {},
    }
    for metric in METRICS:
        values = np.asarray(
            [row["summary"][left][metric] - row["summary"][right][metric] for row in rows],
            dtype=np.float64,
        )
        bootstrap = bootstrap_statistics(values, labels, draws)
        result["overall_micro"][metric] = delta_point_summary(
            values, bootstrap["overall_micro"], metric
        )
        for command in COMMANDS:
            mask = labels == command
            result["by_command"][command][metric] = delta_point_summary(
                values[mask], bootstrap[f"command:{command}"], metric
            )
        command_means = np.asarray(
            [float(np.mean(values[labels == command])) for command in COMMANDS]
        )
        result["command_macro"][metric] = delta_point_summary(
            command_means,
            bootstrap["command_macro"],
            metric,
        )
        deployment_values = np.concatenate(
            [
                np.repeat(
                    float(np.mean(values[labels == command])),
                    DEPLOYMENT_COUNTS[command],
                )
                for command in COMMANDS
            ]
        )
        result["deployment_weighted_846_29_41"][metric] = delta_point_summary(
            deployment_values,
            bootstrap["deployment_weighted_846_29_41"],
            metric,
        )
    return result


def distribution(values: list[float]) -> dict[str, Any]:
    counts = Counter(float(value) for value in values)
    total = len(values)
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": total,
        "counts": {str(float(value)): int(counts[value]) for value in ACTION_VALUES},
        "fractions": {str(float(value)): float(counts[value] / total) for value in ACTION_VALUES},
        "mean_weight": float(array.mean()),
        "anchor0p5_fraction": float(np.mean(np.isclose(array, 0.5))),
        "endpoint_fraction": float(np.mean(np.isclose(array, 0.25) | np.isclose(array, 2.0))),
    }


def temporal_summary(sequences: list[tuple[float, ...]]) -> dict[str, Any]:
    switches = np.asarray(
        [sum(left != right for left, right in pairwise(sequence)) for sequence in sequences],
        dtype=np.float64,
    )
    counts = Counter(",".join(format(value, "g") for value in row) for row in sequences)
    return {
        "rollouts": len(sequences),
        "constant_weight_fraction": float(np.mean(switches == 0)),
        "mean_switches": float(switches.mean()),
        "median_switches": float(np.median(switches)),
        "unique_sequences": len(counts),
        "top_sequences": dict(counts.most_common(15)),
    }


def seed_agreement(rows: list[dict[str, Any]], condition: str) -> dict[str, Any]:
    first: list[np.ndarray] = []
    second: list[np.ndarray] = []
    for row in rows:
        rollouts = row["rollouts"][condition]
        first.append(np.asarray(rollouts[0]["selected_weights"], dtype=np.float64))
        second.append(np.asarray(rollouts[1]["selected_weights"], dtype=np.float64))
    lhs = np.stack(first)
    rhs = np.stack(second)
    equality = lhs == rhs
    return {
        "scenes": len(rows),
        "exact_sequence_agreement_fraction": float(np.mean(np.all(equality, axis=1))),
        "mean_per_step_agreement": float(np.mean(equality)),
        "mean_hamming_steps": float(np.mean(np.sum(~equality, axis=1))),
        "per_step_agreement": [float(value) for value in np.mean(equality, axis=0)],
    }


def policy_action_diagnostics(rows: list[dict[str, Any]], condition: str) -> dict[str, Any]:
    decisions = [
        float(weight)
        for row in rows
        for rollout in row["rollouts"][condition]
        for weight in rollout["selected_weights"]
    ]
    sequences = [
        tuple(float(weight) for weight in rollout["selected_weights"])
        for row in rows
        for rollout in row["rollouts"][condition]
    ]
    return {
        "decisions": len(decisions),
        "overall": distribution(decisions),
        "by_command": {
            command: distribution(
                [
                    float(weight)
                    for row in rows
                    if row["command"] == command
                    for rollout in row["rollouts"][condition]
                    for weight in rollout["selected_weights"]
                ]
            )
            for command in COMMANDS
        },
        "by_diffusion_step": {
            str(step): distribution(
                [
                    float(rollout["selected_weights"][step])
                    for row in rows
                    for rollout in row["rollouts"][condition]
                ]
            )
            for step in range(NUM_STEPS)
        },
        "by_command_and_diffusion_step": {
            command: {
                str(step): distribution(
                    [
                        float(rollout["selected_weights"][step])
                        for row in rows
                        if row["command"] == command
                        for rollout in row["rollouts"][condition]
                    ]
                )
                for step in range(NUM_STEPS)
            }
            for command in COMMANDS
        },
        "temporal": temporal_summary(sequences),
        "seed_agreement": {
            "overall": seed_agreement(rows, condition),
            "by_command": {
                command: seed_agreement(
                    [row for row in rows if row["command"] == command], condition
                )
                for command in COMMANDS
            },
        },
    }


def action_agreement_scope(rows: list[dict[str, Any]], left: str, right: str) -> dict[str, Any]:
    lhs: list[np.ndarray] = []
    rhs: list[np.ndarray] = []
    for row in rows:
        left_rollouts = row["rollouts"][left]
        right_rollouts = row["rollouts"][right]
        for left_row, right_row in zip(left_rollouts, right_rollouts, strict=True):
            lhs.append(np.asarray(left_row["selected_weights"], dtype=np.float64))
            rhs.append(np.asarray(right_row["selected_weights"], dtype=np.float64))
    left_array = np.stack(lhs)
    right_array = np.stack(rhs)
    equality = left_array == right_array
    return {
        "rollouts": len(lhs),
        "decisions": int(equality.size),
        "per_step_action_agreement": [float(value) for value in equality.mean(axis=0)],
        "overall_action_agreement": float(equality.mean()),
        "exact_sequence_agreement": float(np.mean(np.all(equality, axis=1))),
        "mean_absolute_weight_delta": float(np.mean(np.abs(left_array - right_array))),
    }


def cross_policy_action_diagnostics(
    rows: list[dict[str, Any]], pairs: list[tuple[str, str]]
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for left, right in pairs:
        name = f"{left}_vs_{right}"
        result[name] = {
            "overall": action_agreement_scope(rows, left, right),
            "by_command": {
                command: action_agreement_scope(
                    [row for row in rows if row["command"] == command], left, right
                )
                for command in COMMANDS
            },
        }
    return result


def contrast_pairs(stage: str) -> list[tuple[str, str]]:
    pairs = [("q2", "q1"), *(("q2", baseline) for baseline in BASELINE_CONDITIONS)]
    if stage == "q3":
        pairs.extend(
            [
                ("q3", "q2"),
                ("q3", "q1"),
                *(("q3", baseline) for baseline in BASELINE_CONDITIONS),
            ]
        )
    return pairs


def render_markdown(payload: dict[str, Any]) -> str:
    stage = str(payload["stage"])
    performance = payload["performance"]
    contrasts = payload["paired_contrasts"]
    actions = payload["action_diagnostics"]
    conditions = payload["conditions"]
    lines = [
        f"# {stage.upper()} paired Eval358 development analysis",
        "",
        "> Eval358 was already observed in the Q1 analysis. This result is a paired development evaluation ",
        "> on the same scenes and seeds, not an untouched confirmatory test. `w=0.25/2` are also ",
        "> post-hoc baselines chosen after seeing the Q1 actions.",
        "",
        "## Validation",
        "",
        f"- Scenes: `{payload['scenes']}`",
        f"- Commands: `{payload['command_distribution']}`",
        f"- Recomputed rollouts: `{payload['trajectory_recalculation']['rollouts_checked']}`",
        (
            "- Maximum stored-vs-recomputed metric discrepancy: "
            f"`{payload['trajectory_recalculation']['max_abs']:.3e}`"
        ),
        "",
        "## Overall micro mean",
        "",
        "| condition | reward ↑ | ADE3 ↓ | ADE5 ↓ | FDE3 ↓ | FDE5 ↓ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for condition in conditions:
        value = performance["overall_micro"][condition]
        lines.append(
            f"| {condition} | {value['reward']:.6f} | {value['ade3_m']:.4f} | "
            f"{value['ade5_m']:.4f} | {value['fde3_m']:.4f} | "
            f"{value['fde5_m']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Reward contrasts",
            "",
            "A positive Δreward means the left policy in the table is better.",
            "",
            "| contrast | micro Δ [95% CI] | macro Δ [95% CI] | deployment Δ [95% CI] |",
            "|---|---:|---:|---:|",
        ]
    )
    for name, value in contrasts.items():
        cells = []
        for scope in (
            "overall_micro",
            "command_macro",
            "deployment_weighted_846_29_41",
        ):
            reward = value[scope]["reward"]
            cells.append(
                f"{reward['mean_delta']:+.6f} [{reward['ci95'][0]:+.6f}, {reward['ci95'][1]:+.6f}]"
            )
        lines.append(f"| {name} | {' | '.join(cells)} |")
    lines.extend(
        [
            "",
            "## Command-wise reward",
            "",
            "| command | condition | reward ↑ | ADE3 ↓ | ADE5 ↓ | FDE3 ↓ | FDE5 ↓ |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for command in COMMANDS:
        for condition in conditions:
            value = performance["by_command"][command][condition]
            lines.append(
                f"| {command} | {condition} | {value['reward']:.6f} | "
                f"{value['ade3_m']:.4f} | {value['ade5_m']:.4f} | "
                f"{value['fde3_m']:.4f} | {value['fde5_m']:.4f} |"
            )
    lines.extend(
        [
            "",
            "## Adaptive action diagnostics",
            "",
            "| policy | decisions | mean w | w=0.25 | w=0.5 | w=2 | endpoints | constant rollout | mean switches | seed sequence agreement |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for condition, value in actions.items():
        overall = value["overall"]
        fractions = overall["fractions"]
        temporal = value["temporal"]
        seed = value["seed_agreement"]["overall"]
        lines.append(
            f"| {condition} | {overall['count']} | {overall['mean_weight']:.4f} | "
            f"{fractions['0.25']:.3f} | {fractions['0.5']:.3f} | "
            f"{fractions['2.0']:.3f} | {overall['endpoint_fraction']:.3f} | "
            f"{temporal['constant_weight_fraction']:.3f} | "
            f"{temporal['mean_switches']:.3f} | "
            f"{seed['exact_sequence_agreement_fraction']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    ids = read_ids(args.scene_ids)
    if args.scene_ids.resolve() != DEFAULT_IDS.resolve() or ids != read_ids(DEFAULT_IDS):
        raise RuntimeError("analysis requires the exact frozen Eval358 ID order")
    if len(ids) != EXPECTED_SCENES or len(ids) != len(set(ids)):
        raise RuntimeError("invalid Eval358 inventory")

    q1_root = ensure_jm_path(args.q1_evaluation)
    fixed_root = ensure_jm_path(args.fixed_evaluation)
    evaluation = ensure_jm_path(args.evaluation or STAGES[args.stage]["output"])
    q2_root = ensure_jm_path(args.q2_evaluation)
    q1_manifest, q1_manifest_hash = validate_q1_manifest(q1_root, ids)
    fixed_manifest, fixed_manifest_hash = validate_fixed_manifest(
        fixed_root, ids, q1_manifest, q1_manifest_hash
    )
    adaptive_roots = {"q2": q2_root}
    if args.stage == "q3":
        adaptive_roots["q3"] = evaluation
    elif evaluation != q2_root:
        adaptive_roots["q2"] = evaluation
    adaptive_manifests: dict[str, dict[str, Any]] = {}
    adaptive_manifest_hashes: dict[str, str] = {}
    for stage, root in adaptive_roots.items():
        manifest, manifest_hash = validate_policy_eval_manifest(
            stage, root, ids, q1_manifest, q1_manifest_hash
        )
        adaptive_manifests[stage] = manifest
        adaptive_manifest_hashes[stage] = manifest_hash

    inventories = {
        "q1": validate_inventory(q1_root, ids),
        "fixed_extremes": validate_inventory(fixed_root, ids),
        **{stage: validate_inventory(root, ids) for stage, root in adaptive_roots.items()},
    }
    conditions = (
        *BASELINE_CONDITIONS,
        "q1",
        "q2",
        *(("q3",) if args.stage == "q3" else ()),
    )
    scales = load_reward_scales()
    rows, discrepancy = load_joined_rows(
        ids,
        q1_root,
        fixed_root,
        adaptive_roots,
        q1_manifest,
        q1_manifest_hash,
        fixed_manifest,
        adaptive_manifests,
        conditions,
        scales,
    )
    performance = performance_scope(rows, conditions)
    labels = np.asarray([row["command"] for row in rows])
    draws = build_bootstrap_draws(labels)
    pairs = contrast_pairs(args.stage)
    contrasts = {
        f"{left}_vs_{right}": contrast_summary(rows, left, right, draws) for left, right in pairs
    }
    adaptive_conditions = tuple(
        condition for condition in conditions if condition in {"q1", "q2", "q3"}
    )
    actions = {
        condition: policy_action_diagnostics(rows, condition) for condition in adaptive_conditions
    }
    action_pairs = [("q2", "q1")]
    if args.stage == "q3":
        action_pairs.extend([("q3", "q2"), ("q3", "q1")])
    policy_firewalls = {
        stage: manifest.get("training_manifest", {}).get("data_firewall")
        for stage, manifest in adaptive_manifests.items()
    }
    payload = {
        "schema": f"nurec_gt_timed_command_{args.stage}_paired_eval358_analysis_v1",
        "status": "complete",
        "stage": args.stage,
        "analysis_role": ANALYSIS_ROLE,
        "confirmatory_status": "post_hoc_repeated_development_evaluation_not_untouched_test",
        "interpretation_boundary": {
            "scene_overlap_with_train120": False,
            "eval358_previously_observed_for_q1": True,
            "fixed_w0p25_w2_selected_after_q1_action_review": True,
            "claim": (
                "Paired development comparison only. Do not describe Q2/Q3 or the "
                "post-hoc fixed endpoints as an untouched confirmatory test."
            ),
            "q3_additional_warning": (
                "If Q2 Eval358 influenced D3/Q3 design, Q3 is adaptively selected on this "
                "evaluation set even though Eval358 rows never enter replay training."
                if args.stage == "q3"
                else None
            ),
        },
        "scenes": len(rows),
        "seeds_per_scene": len(DIFFUSION_SEEDS),
        "inferential_unit": "Scene; the two paired diffusion seeds are averaged within Scene",
        "command_distribution": EXPECTED_COMMAND_COUNTS,
        "conditions": list(conditions),
        "performance": performance,
        "paired_contrasts": contrasts,
        "action_diagnostics": actions,
        "cross_policy_action_diagnostics": cross_policy_action_diagnostics(rows, action_pairs),
        "trajectory_recalculation": {
            "status": "valid",
            "source": "saved raw 4 Hz prediction versus Scene.gt_trajectory_20",
            "stop_clamp": False,
            **discrepancy,
        },
        "bootstrap": {
            "samples": BOOTSTRAP_SAMPLES,
            "seed": BOOTSTRAP_SEED,
            "method": (
                "Scene bootstrap within command strata; micro retains 328/12/18, "
                "macro equally weights command means, deployment uses 846/29/41"
            ),
        },
        "lineage": {
            "eval_ids_sha256": sha256(DEFAULT_IDS),
            "protocol_sha256": sha256(PROTOCOL_PATH),
            "reward_scales_sha256": q1_manifest["reward_scales_sha256"],
            "q1_eval_manifest_sha256": q1_manifest_hash,
            "fixed_eval_manifest_sha256": fixed_manifest_hash,
            "adaptive_eval_manifest_sha256": adaptive_manifest_hashes,
            "scene_json_inventory_sha256": inventories,
            "policy_training_firewalls": policy_firewalls,
            "analysis_implementation_sha256": sha256(Path(__file__).resolve()),
        },
    }
    atomic_json(evaluation / "analysis.json", payload)
    atomic_text(evaluation / "analysis.md", render_markdown(payload))
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
