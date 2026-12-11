#!/usr/bin/env python3
"""Evaluate a frozen Q2 or Q3 ensemble on the paired NuRec Eval358 set."""

from __future__ import annotations

from ..settings import CODE_ROOT

import argparse
import fcntl
import gc
import json
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from .common import (
    ACTION_VALUES,
    ATTENTION_IMPLEMENTATION,
    COC_ROOT,
    DEVICE,
    DIFFUSION_SEEDS,
    EXPERIMENT_ROOT,
    NUM_STEPS,
    PROTOCOL_PATH,
    Q2B04_SRC,
    SCENE_ROOT,
    atomic_json,
    build_command_model_input,
    ensure_jm_path,
    load_coc_record,
    load_model,
    load_protocol,
    load_reward_scales,
    read_ids,
    reward_contract,
    sha256,
    trajectory_reward,
    utc_now,
    validate_runtime_prompt,
)
from .evaluate_q1 import CONDITIONS as Q1_CONDITIONS
from .evaluate_q1 import MANIFEST_SCHEMA as Q1_MANIFEST_SCHEMA
from .state_adapter import make_command_state
from .train_q1 import TARGET_CONTRACT

DEFAULT_IDS = EXPERIMENT_ROOT / "splits" / "eval358.txt"
Q1_EVAL_ROOT = EXPERIMENT_ROOT / "outputs" / "evaluation_q1_anchor0p5_lambda0p01"
STAGES = {
    "q2": {
        "checkpoint_root": EXPERIMENT_ROOT / "outputs" / "checkpoints" / "q2_anchor0p5_lambda0p01",
        "output": EXPERIMENT_ROOT / "outputs" / "evaluation_q2_anchor0p5_lambda0p01",
        "checkpoint_schema": "nurec_gt_timed_command_q2_ensemble_v1",
        "validation_schema": "nurec_gt_timed_command_q2_validation_v1",
    },
    "q3": {
        "checkpoint_root": EXPERIMENT_ROOT / "outputs" / "checkpoints" / "q3_anchor0p5_lambda0p01",
        "output": EXPERIMENT_ROOT / "outputs" / "evaluation_q3_anchor0p5_lambda0p01",
        "checkpoint_schema": "nurec_gt_timed_command_q3_ensemble_v1",
        "validation_schema": "nurec_gt_timed_command_q3_validation_v1",
    },
}
ROW_SCHEMA_TEMPLATE = "nurec_gt_timed_command_{stage}_eval_scene_v1"
MANIFEST_SCHEMA_TEMPLATE = "nurec_gt_timed_command_{stage}_eval_manifest_v1"
ANALYSIS_ROLE = "post_hoc_development_eval358_reused_after_q1_selection"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=tuple(STAGES), required=True)
    parser.add_argument("--scene-ids", type=Path, default=DEFAULT_IDS)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reference-q1-eval", type=Path, default=Q1_EVAL_ROOT)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--attention", default=ATTENTION_IMPLEMENTATION)
    parser.add_argument("--max-scenes", type=int)
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def protocol_eval_rows(protocol: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row["scene_id"]): row for row in protocol["eval_scenes"]}


def validate_q1_reference(root: Path) -> tuple[dict[str, Any], str]:
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not (
        manifest.get("schema") == Q1_MANIFEST_SCHEMA
        and manifest.get("status") == "complete"
        and int(manifest.get("requested", -1)) == 358
        and int(manifest.get("complete", -1)) == 358
        and int(manifest.get("errors", -1)) == 0
        and tuple(manifest.get("conditions", [])) == Q1_CONDITIONS
        and tuple(manifest.get("seeds", [])) == DIFFUSION_SEEDS
        and manifest.get("eval_ids_sha256") == sha256(DEFAULT_IDS)
        and manifest.get("protocol_sha256") == sha256(PROTOCOL_PATH)
        and manifest.get("reward_scales_sha256")
        == sha256(EXPERIMENT_ROOT / "outputs" / "reward_scales.json")
        and manifest.get("reward") == reward_contract()
        and manifest.get("q1_target_contract") == TARGET_CONTRACT
        and manifest.get("inference_action_penalty") == 0.0
    ):
        raise RuntimeError("completed Q1 Eval358 reference contract mismatch")
    return manifest, sha256(manifest_path)


def validate_policy(
    stage: str, checkpoint_root: Path
) -> tuple[list[Path], dict[str, Any], dict[str, Any]]:
    config = STAGES[stage]
    manifest_path = checkpoint_root / "experiment_manifest.json"
    validation_path = checkpoint_root / "validation.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    checkpoints = [checkpoint_root / f"seed{index}.pt" for index in range(4)]
    stray = sorted(path for path in checkpoint_root.glob("seed*.pt") if path not in checkpoints)
    hashes = [sha256(path) for path in checkpoints]
    if not (
        manifest.get("schema") == config["checkpoint_schema"]
        and manifest.get("status") == "complete"
        and manifest.get("stage") == stage
        and manifest.get("target_contract") == TARGET_CONTRACT
        and manifest.get("inference", {}).get("action_penalty") == 0.0
        and manifest.get("checkpoint_sha256") == hashes
        and manifest.get("checkpoint_paths") == [str(path.resolve()) for path in checkpoints]
        and not stray
        and validation.get("schema") == config["validation_schema"]
        and validation.get("status") == "valid"
        and validation.get("manifest_sha256") == sha256(manifest_path)
        and validation.get("target_contract") == TARGET_CONTRACT
        and validation.get("inference_action_penalty") == 0.0
        and int(validation.get("members", -1)) == 4
    ):
        raise RuntimeError(f"validated {stage.upper()} checkpoint contract mismatch")
    for index, path in enumerate(checkpoints):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if not (
            checkpoint.get("target_meta") == TARGET_CONTRACT
            and checkpoint.get("decision_config", {}).get("action_penalty") == 0.0
            and checkpoint.get("normalization", {}).get("scene_feature_mode") == "raw_perplexity"
            and checkpoint.get("experiment_contract", {}).get("stage") == stage
            and checkpoint.get("experiment_contract", {}).get("target_contract") == TARGET_CONTRACT
        ):
            raise RuntimeError(f"{stage.upper()} checkpoint metadata mismatch: member {index}")
    return checkpoints, manifest, validation


def valid_rollout(rollout: dict[str, Any]) -> bool:
    try:
        trajectory = np.asarray(rollout["trajectory_4hz_xy_m"], dtype=np.float64)
        weights = np.asarray(rollout["selected_weights"], dtype=np.float64)
        guidance = rollout["guidance"]
        metrics = rollout["metrics"]
        numeric = np.asarray(
            [
                rollout["reward"],
                metrics["reward"],
                metrics["normalized_cost"],
                metrics["ade3_m"],
                metrics["ade5_m"],
                metrics["fde3_m"],
                metrics["fde5_m"],
            ],
            dtype=np.float64,
        )
        return bool(
            trajectory.shape == (20, 2)
            and weights.shape == (NUM_STEPS,)
            and np.isin(weights, np.asarray(ACTION_VALUES)).all()
            and np.isfinite(trajectory).all()
            and np.isfinite(numeric).all()
            and np.isclose(numeric[0], numeric[1], atol=1e-12, rtol=0.0)
            and np.isclose(numeric[0], -numeric[2], atol=1e-12, rtol=0.0)
            and valid_guidance(guidance, weights)
        )
    except (KeyError, TypeError, ValueError):
        return False


def valid_guidance(guidance: Any, weights: np.ndarray) -> bool:
    if not isinstance(guidance, list) or len(guidance) != NUM_STEPS:
        return False
    actions = np.asarray(ACTION_VALUES, dtype=np.float64)
    for step, item in enumerate(guidance):
        if not isinstance(item, dict):
            return False
        q_mean = np.asarray(item.get("q_mean"), dtype=np.float64)
        q_std = np.asarray(item.get("q_std"), dtype=np.float64)
        score = np.asarray(item.get("score"), dtype=np.float64)
        selected = float(weights[step])
        if not (
            q_mean.shape == actions.shape
            and q_std.shape == actions.shape
            and score.shape == actions.shape
            and np.isfinite(q_mean).all()
            and np.isfinite(q_std).all()
            and np.isfinite(score).all()
            and np.all(q_std >= 0.0)
            and np.allclose(score, q_mean, atol=1e-7, rtol=0.0)
            and int(item.get("step", -1)) == step
            and float(item.get("weight", np.nan)) == selected
            and float(item.get("selected_weight", np.nan)) == selected
            and float(actions[int(np.argmax(score))]) == selected
        ):
            return False
    return True


def cached_valid(path: Path, schema: str, stage: str, contract: dict[str, Any]) -> bool:
    if not path.is_file():
        return False
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
        rollouts = row.get("conditions", {}).get(stage, [])
        return bool(
            row.get("schema") == schema
            and row.get("status") == "complete"
            and row.get("scene_id") == contract["scene_id"]
            and row.get("contract") == contract
            and set(row.get("conditions", {})) == {stage}
            and [int(item["seed"]) for item in rollouts] == list(DIFFUSION_SEEDS)
            and all(valid_rollout(item) for item in rollouts)
        )
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return False


def main() -> None:
    args = parse_args()
    config = STAGES[args.stage]
    checkpoint_root = ensure_jm_path(args.checkpoints or config["checkpoint_root"])
    output = ensure_jm_path(args.output or config["output"])
    reference_root = ensure_jm_path(args.reference_q1_eval)
    row_schema = ROW_SCHEMA_TEMPLATE.format(stage=args.stage)
    manifest_schema = MANIFEST_SCHEMA_TEMPLATE.format(stage=args.stage)
    if args.device != DEVICE or args.attention != ATTENTION_IMPLEMENTATION:
        raise ValueError("evaluation is locked to cuda:0 with SDPA")
    if args.max_scenes is not None and args.max_scenes < 1:
        raise ValueError("--max-scenes must be positive")
    if output == Path(config["output"]).resolve() and not (
        args.scene_ids.resolve() == DEFAULT_IDS.resolve()
        and checkpoint_root == Path(config["checkpoint_root"]).resolve()
        and reference_root == Q1_EVAL_ROOT.resolve()
        and args.max_scenes is None
    ):
        raise RuntimeError(
            "canonical stage output requires the default Eval358 IDs, checkpoint "
            "directory, Q1 reference, and no --max-scenes"
        )

    output.mkdir(parents=True, exist_ok=True)
    scene_output = output / "scenes"
    scene_output.mkdir(parents=True, exist_ok=True)
    lock = (output / ".evaluation.lock").open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError(f"another {args.stage.upper()} evaluation owns the lock") from error

    protocol = load_protocol()
    rows = protocol_eval_rows(protocol)
    all_ids = read_ids(args.scene_ids)
    if not all_ids or len(all_ids) != len(set(all_ids)) or not set(all_ids).issubset(rows):
        raise RuntimeError("evaluation IDs are not a unique subset of frozen Eval358")
    if (
        output == Path(config["output"]).resolve()
        and args.max_scenes is None
        and all_ids != read_ids(DEFAULT_IDS)
    ):
        raise RuntimeError("default stage output requires the exact frozen Eval358 order")
    ids = all_ids[: args.max_scenes] if args.max_scenes is not None else all_ids
    checkpoints, policy_manifest, policy_validation = validate_policy(args.stage, checkpoint_root)
    checkpoint_hashes = [sha256(path) for path in checkpoints]
    q1_manifest, q1_manifest_hash = validate_q1_reference(reference_root)
    scales_path = EXPERIMENT_ROOT / "outputs" / "reward_scales.json"
    scales = load_reward_scales(scales_path)
    implementation = {
        "runner": sha256(Path(__file__).resolve()),
        "common": sha256(CODE_ROOT / "common.py"),
        "state_adapter": sha256(CODE_ROOT / "state_adapter.py"),
        "modeling": sha256(Q2B04_SRC / "q2b04" / "modeling.py"),
        "q_policy": sha256(Q2B04_SRC / "q2b04" / "q_policy.py"),
        "evaluate": sha256(Q2B04_SRC / "q2b04" / "evaluate.py"),
        "data": sha256(Q2B04_SRC / "q2b04" / "data.py"),
    }
    provenance: dict[str, dict[str, Any]] = {}
    pending: list[str] = []
    for scene_id in ids:
        row = rows[scene_id]
        scene_path = SCENE_ROOT / f"{scene_id}.npz"
        coc_path = COC_ROOT / f"{scene_id}.json"
        record = load_coc_record(scene_id, row)
        q1_source = q1_manifest["source_contract"][scene_id]["contract"]
        if not (
            sha256(scene_path) == row["npz_sha256"] == q1_source["scene_sha256"]
            and sha256(coc_path) == q1_source["coc_sha256"]
            and row["command"] == q1_source["command"]
            and row["nav_text"] == q1_source["nav_text"]
            and float(record["perplexity"]) == float(q1_source["raw_perplexity"])
        ):
            raise RuntimeError(f"paired source contract mismatch: {scene_id}")
        contract = {
            "scene_id": scene_id,
            "scene_sha256": sha256(scene_path),
            "coc_sha256": sha256(coc_path),
            "checkpoint_sha256": checkpoint_hashes,
            "policy_manifest_sha256": sha256(checkpoint_root / "experiment_manifest.json"),
            "policy_validation_sha256": sha256(checkpoint_root / "validation.json"),
            "reference_q1_eval_manifest_sha256": q1_manifest_hash,
            "reference_q1_source_contract": q1_source,
            "reward_scales_sha256": sha256(scales_path),
            "protocol_sha256": sha256(PROTOCOL_PATH),
            "eval_ids_sha256": sha256(args.scene_ids),
            "implementation_sha256": implementation,
            "analysis_role": ANALYSIS_ROLE,
            "condition": args.stage,
            "seeds": list(DIFFUSION_SEEDS),
            "diffusion_steps": NUM_STEPS,
            "command": row["command"],
            "nav_text": row["nav_text"],
            "raw_perplexity": float(record["perplexity"]),
            "inference_action_penalty": 0.0,
        }
        provenance[scene_id] = {"row": row, "record": record, "contract": contract}
        if not cached_valid(scene_output / f"{scene_id}.json", row_schema, args.stage, contract):
            pending.append(scene_id)

    preflight = {
        "schema": f"nurec_gt_timed_command_{args.stage}_eval_preflight_v1",
        "status": "valid",
        "validated_at": utc_now(),
        "stage": args.stage,
        "analysis_role": ANALYSIS_ROLE,
        "scenes": len(ids),
        "command_distribution": dict(Counter(rows[value]["command"] for value in ids)),
        "seeds": list(DIFFUSION_SEEDS),
        "diffusion_steps": NUM_STEPS,
        "cached_scenes": len(ids) - len(pending),
        "pending_scenes": len(pending),
        "checkpoint_sha256": checkpoint_hashes,
        "policy_manifest_sha256": sha256(checkpoint_root / "experiment_manifest.json"),
        "policy_validation_sha256": sha256(checkpoint_root / "validation.json"),
        "reference_q1_eval_manifest_sha256": q1_manifest_hash,
        "reward_scales_sha256": sha256(scales_path),
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "eval_ids_sha256": sha256(args.scene_ids),
        "implementation_sha256": implementation,
        "data_firewall": policy_manifest.get("data_firewall"),
    }
    atomic_json(output / "preflight.json", preflight)
    if args.validate_only:
        print(json.dumps(preflight, indent=2), flush=True)
        return

    previous_manifest_path = output / "manifest.json"
    previous_manifest = (
        json.loads(previous_manifest_path.read_text(encoding="utf-8"))
        if previous_manifest_path.is_file()
        else {}
    )
    started = time.monotonic()
    errors: list[dict[str, Any]] = []
    completed = len(ids) - len(pending)
    placement = previous_manifest.get("model_placement")
    if pending:
        model, processor, helper, placement = load_model(args.device, args.attention)
        from coc_cfg_alpasim._vendor.q2b04 import modeling
        from coc_cfg_alpasim._vendor.q2b04.data import load_scene
        from coc_cfg_alpasim._vendor.q2b04.q_policy import QEnsemblePolicy

        modeling.make_state = make_command_state
        policy = QEnsemblePolicy(
            checkpoints,
            device=args.device,
            actions=ACTION_VALUES,
            action_penalty=0.0,
        )
        for index, scene_id in enumerate(ids, start=1):
            info = provenance[scene_id]
            target = scene_output / f"{scene_id}.json"
            if scene_id not in pending:
                print(f"{args.stage}-eval {index}/{len(ids)} skip {scene_id}", flush=True)
                continue
            scene_started = time.monotonic()
            try:
                row = info["row"]
                record = info["record"]
                scene = load_scene(SCENE_ROOT / f"{scene_id}.npz")
                if scene.command != row["command"]:
                    raise RuntimeError("Scene coarse command differs from protocol")
                model_input, prompt_audit = build_command_model_input(
                    scene,
                    str(row["nav_text"]),
                    processor,
                    helper,
                    model.tokenizer,
                    args.device,
                )
                validate_runtime_prompt(record, prompt_audit)
                context = modeling.prepare_forced_coc(
                    model, model_input, str(record["coc_text"]).strip(), args.device
                )
                rollouts: list[dict[str, Any]] = []
                for seed in DIFFUSION_SEEDS:
                    with torch.inference_mode():
                        action, guidance = modeling.sample_with_policy(
                            context,
                            str(row["command"]),
                            float(record["perplexity"]),
                            policy=policy,
                            seed=seed,
                            steps=NUM_STEPS,
                        )
                    reward, trajectory, metrics = trajectory_reward(
                        context, action, scene.gt_trajectory_20, scales
                    )
                    rollout = {
                        "seed": int(seed),
                        "reward": reward,
                        "metrics": metrics,
                        "selected_weights": [float(item["weight"]) for item in guidance],
                        "guidance": guidance,
                        "trajectory_4hz_xy_m": trajectory.astype(float).tolist(),
                    }
                    if not valid_rollout(rollout):
                        raise RuntimeError(f"invalid generated rollout: {scene_id}/seed{seed}")
                    rollouts.append(rollout)
                payload = {
                    "schema": row_schema,
                    "status": "complete",
                    "created_at": utc_now(),
                    "scene_id": scene_id,
                    "command": row["command"],
                    "nav_text": row["nav_text"],
                    "coc_text": str(record["coc_text"]),
                    "raw_perplexity": float(record["perplexity"]),
                    "condition_semantics": {
                        args.stage: (
                            f"four-member {args.stage.upper()} ensemble selects one of seven "
                            "CoC-CFG weights at each of 10 steps; inference penalty 0"
                        )
                    },
                    "conditions": {args.stage: rollouts},
                    "prompt_audit": prompt_audit,
                    "model_placement": placement,
                    "contract": info["contract"],
                    "elapsed_s": time.monotonic() - scene_started,
                }
                atomic_json(target, payload)
                error_path = scene_output / f"{scene_id}.error.json"
                if error_path.exists():
                    error_path.unlink()
                completed += 1
                print(
                    f"{args.stage}-eval {index}/{len(ids)} complete {scene_id} "
                    f"command={row['command']} elapsed={payload['elapsed_s']:.1f}s",
                    flush=True,
                )
                del context, model_input, scene, action
            except Exception as error:  # noqa: BLE001
                failure = {
                    "scene_id": scene_id,
                    "error": repr(error),
                    "traceback": traceback.format_exc(),
                }
                errors.append(failure)
                atomic_json(scene_output / f"{scene_id}.error.json", failure)
                print(f"ERROR {args.stage}-eval {scene_id}: {error!r}", flush=True)
            finally:
                gc.collect()
                torch.cuda.empty_cache()
            finished = completed + len(errors)
            elapsed = time.monotonic() - started
            atomic_json(
                output / "progress.json",
                {
                    "schema": manifest_schema,
                    "status": "running",
                    "requested": len(ids),
                    "complete": completed,
                    "errors": len(errors),
                    "remaining": len(ids) - finished,
                    "elapsed_s": elapsed,
                    "eta_s": elapsed / max(finished, 1) * (len(ids) - finished),
                },
            )

    manifest = {
        "schema": manifest_schema,
        "status": "complete" if completed == len(ids) and not errors else "partial",
        "completed_at": utc_now(),
        "stage": args.stage,
        "analysis_role": ANALYSIS_ROLE,
        "requested": len(ids),
        "complete": completed,
        "errors": len(errors),
        "error_rows": errors,
        "conditions": [args.stage],
        "seeds": list(DIFFUSION_SEEDS),
        "diffusion_steps": NUM_STEPS,
        "checkpoint_sha256": checkpoint_hashes,
        "policy_manifest_sha256": sha256(checkpoint_root / "experiment_manifest.json"),
        "policy_validation_sha256": sha256(checkpoint_root / "validation.json"),
        "target_contract": TARGET_CONTRACT,
        "inference_action_penalty": 0.0,
        "reference_q1_eval": str(reference_root),
        "reference_q1_eval_manifest_sha256": q1_manifest_hash,
        "reward_scales_sha256": sha256(scales_path),
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "eval_ids_sha256": sha256(args.scene_ids),
        "implementation_sha256": implementation,
        "source_contract": {
            scene_id: {"contract": info["contract"]} for scene_id, info in provenance.items()
        },
        "reward": reward_contract(),
        "model_placement": placement,
        "elapsed_s": time.monotonic() - started,
        "training_manifest": policy_manifest,
        "training_validation_sha256": sha256(checkpoint_root / "validation.json"),
        "training_validation_status": policy_validation["status"],
    }
    atomic_json(output / "manifest.json", manifest)
    atomic_json(output / "progress.json", manifest)
    print(
        json.dumps(
            {
                key: value
                for key, value in manifest.items()
                if key not in {"source_contract", "training_manifest"}
            },
            indent=2,
        ),
        flush=True,
    )
    if manifest["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
