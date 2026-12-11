"""Run paired Q1 and fixed-weight evaluation on held-out NuRec Eval358."""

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
    ATTENTION_IMPLEMENTATION,
    COC_ROOT,
    DEVICE,
    DIFFUSION_SEEDS,
    EXPERIMENT_ROOT,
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
from .state_adapter import make_command_state
from .train_q1 import DEFAULT_OUTPUT as Q1_ROOT
from .train_q1 import TARGET_CONTRACT

DEFAULT_IDS = EXPERIMENT_ROOT / "splits" / "eval358.txt"
DEFAULT_OUTPUT = EXPERIMENT_ROOT / "outputs" / "evaluation_q1_anchor0p5_lambda0p01"
ROW_SCHEMA = "nurec_gt_timed_command_q1_eval_scene_v1"
MANIFEST_SCHEMA = "nurec_gt_timed_command_q1_eval_manifest_v1"
CONDITIONS = ("prompt_only_w0", "fixed_w0p5", "default_w1", "q1")
FIXED_WEIGHTS = {"prompt_only_w0": 0.0, "fixed_w0p5": 0.5, "default_w1": 1.0}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-ids", type=Path, default=DEFAULT_IDS)
    parser.add_argument("--checkpoints", type=Path, default=Q1_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--attention", default=ATTENTION_IMPLEMENTATION)
    parser.add_argument("--max-scenes", type=int)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate the full evaluation contract without loading the model.",
    )
    return parser.parse_args()


def protocol_eval_rows(protocol: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row["scene_id"]): row for row in protocol["eval_scenes"]}


def cached_valid(path: Path, contract: dict[str, Any]) -> bool:
    if not path.is_file():
        return False
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
        if (
            row.get("schema") != ROW_SCHEMA
            or row.get("contract") != contract
            or set(row.get("conditions", {})) != set(CONDITIONS)
        ):
            return False
        for rollouts in row["conditions"].values():
            if len(rollouts) != len(DIFFUSION_SEEDS):
                return False
            for rollout in rollouts:
                if len(rollout["selected_weights"]) != 10:
                    return False
                trajectory = np.asarray(rollout["trajectory_4hz_xy_m"], dtype=float)
                numeric = [float(rollout["reward"]), *map(float, rollout["metrics"].values())]
                if trajectory.shape != (20, 2) or not np.isfinite(trajectory).all():
                    return False
                if not np.isfinite(numeric).all():
                    return False
        return True
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError):
        return False


def validate_q1(checkpoint_root: Path) -> tuple[list[Path], dict[str, Any]]:
    manifest_path = checkpoint_root / "experiment_manifest.json"
    validation_path = checkpoint_root / "validation.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    checkpoints = sorted(checkpoint_root.glob("seed*.pt"))
    hashes = [sha256(path) for path in checkpoints]
    manifest_hash = sha256(manifest_path)
    if not (
        manifest.get("status") == "complete"
        and validation.get("status") == "valid"
        and validation.get("manifest_sha256") == manifest_hash
        and validation.get("members") == 4
        and validation.get("target_contract") == TARGET_CONTRACT
        and validation.get("inference_action_penalty") == 0.0
        and len(checkpoints) == 4
        and manifest.get("checkpoint_sha256") == hashes
        and manifest.get("target_contract") == TARGET_CONTRACT
        and manifest.get("inference", {}).get("action_penalty") == 0.0
    ):
        raise RuntimeError("Q1 checkpoint contract mismatch")
    for path in checkpoints:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if not (
            checkpoint.get("target_meta") == TARGET_CONTRACT
            and checkpoint.get("decision_config", {}).get("action_penalty") == 0.0
            and checkpoint.get("normalization", {}).get("scene_feature_mode") == "raw_perplexity"
        ):
            raise RuntimeError(f"Q1 checkpoint metadata mismatch: {path}")
    return checkpoints, manifest


def main() -> None:
    args = parse_args()
    if args.device != DEVICE or args.attention != ATTENTION_IMPLEMENTATION:
        raise ValueError("evaluation is locked to cuda:0 with SDPA")
    output = ensure_jm_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    scene_output = output / "scenes"
    scene_output.mkdir(parents=True, exist_ok=True)
    lock = (output / ".evaluation.lock").open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError("another Q1 evaluation owns the output lock") from error

    protocol = load_protocol()
    rows = protocol_eval_rows(protocol)
    all_ids = read_ids(args.scene_ids)
    if not all_ids or len(all_ids) != len(set(all_ids)) or not set(all_ids).issubset(rows):
        raise RuntimeError("evaluation IDs are not a unique subset of frozen Eval358")
    if args.output.resolve() == DEFAULT_OUTPUT.resolve() and args.max_scenes is None:
        frozen = read_ids(DEFAULT_IDS)
        if all_ids != frozen:
            raise RuntimeError("default Eval358 output requires the exact frozen ID order")
    ids = all_ids[: args.max_scenes] if args.max_scenes is not None else all_ids
    if not ids:
        raise RuntimeError("evaluation Scene set is empty")
    checkpoint_root = ensure_jm_path(args.checkpoints)
    checkpoints, q1_manifest = validate_q1(checkpoint_root)
    checkpoint_hashes = [sha256(path) for path in checkpoints]
    scales_path = EXPERIMENT_ROOT / "outputs" / "reward_scales.json"
    scales = load_reward_scales(scales_path)
    implementation = {
        "runner": sha256(Path(__file__).resolve()),
        "common": sha256(CODE_ROOT / "common.py"),
        "state_adapter": sha256(CODE_ROOT / "state_adapter.py"),
        "modeling": sha256(Q2B04_SRC / "q2b04" / "modeling.py"),
        "q_policy": sha256(Q2B04_SRC / "q2b04" / "q_policy.py"),
    }
    provenance: dict[str, dict[str, Any]] = {}
    pending: list[str] = []
    for scene_id in ids:
        row = rows[scene_id]
        scene_path = SCENE_ROOT / f"{scene_id}.npz"
        coc_path = COC_ROOT / f"{scene_id}.json"
        if sha256(scene_path) != row["npz_sha256"]:
            raise RuntimeError(f"Scene changed after protocol freeze: {scene_id}")
        record = load_coc_record(scene_id, row)
        contract = {
            "scene_sha256": sha256(scene_path),
            "coc_sha256": sha256(coc_path),
            "checkpoint_sha256": checkpoint_hashes,
            "q1_manifest_sha256": sha256(checkpoint_root / "experiment_manifest.json"),
            "reward_scales_sha256": sha256(scales_path),
            "protocol_sha256": sha256(PROTOCOL_PATH),
            "eval_ids_sha256": sha256(args.scene_ids),
            "implementation_sha256": implementation,
            "conditions": list(CONDITIONS),
            "seeds": list(DIFFUSION_SEEDS),
            "command": row["command"],
            "nav_text": row["nav_text"],
            "raw_perplexity": float(record["perplexity"]),
            "inference_action_penalty": 0.0,
        }
        provenance[scene_id] = {"row": row, "record": record, "contract": contract}
        if not cached_valid(scene_output / f"{scene_id}.json", contract):
            pending.append(scene_id)

    if args.validate_only:
        preflight = {
            "schema": "nurec_gt_timed_command_q1_eval_preflight_v1",
            "status": "valid",
            "validated_at": utc_now(),
            "scenes": len(ids),
            "command_distribution": dict(Counter(rows[scene_id]["command"] for scene_id in ids)),
            "conditions": list(CONDITIONS),
            "seeds": list(DIFFUSION_SEEDS),
            "cached_scenes": len(ids) - len(pending),
            "pending_scenes": len(pending),
            "checkpoint_sha256": checkpoint_hashes,
            "q1_manifest_sha256": sha256(checkpoint_root / "experiment_manifest.json"),
            "reward_scales_sha256": sha256(scales_path),
            "protocol_sha256": sha256(PROTOCOL_PATH),
            "eval_ids_sha256": sha256(args.scene_ids),
            "implementation_sha256": implementation,
        }
        atomic_json(output / "preflight.json", preflight)
        print(json.dumps(preflight, indent=2), flush=True)
        return

    started = time.monotonic()
    errors: list[dict[str, Any]] = []
    completed = len(ids) - len(pending)
    placement = None
    if pending:
        model, processor, helper, placement = load_model(args.device, args.attention)
        from coc_cfg_alpasim._vendor.q2b04 import modeling
        from coc_cfg_alpasim._vendor.q2b04.data import load_scene
        from coc_cfg_alpasim._vendor.q2b04.q_policy import QEnsemblePolicy

        modeling.make_state = make_command_state
        policy = QEnsemblePolicy(checkpoints, device=args.device, action_penalty=0.0)
        for index, scene_id in enumerate(ids, start=1):
            info = provenance[scene_id]
            target = scene_output / f"{scene_id}.json"
            if scene_id not in pending:
                print(f"eval {index}/{len(ids)} skip {scene_id}", flush=True)
                continue
            scene_started = time.monotonic()
            try:
                row = info["row"]
                record = info["record"]
                scene = load_scene(SCENE_ROOT / f"{scene_id}.npz")
                if scene.command != row["command"]:
                    raise RuntimeError("Scene coarse command differs from frozen protocol")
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
                conditions: dict[str, list[dict[str, Any]]] = {name: [] for name in CONDITIONS}
                for seed in DIFFUSION_SEEDS:
                    for name in CONDITIONS:
                        with torch.inference_mode():
                            if name == "q1":
                                action, guidance = modeling.sample_with_policy(
                                    context,
                                    str(row["command"]),
                                    float(record["perplexity"]),
                                    policy=policy,
                                    seed=seed,
                                )
                            else:
                                action, guidance = modeling.sample_with_policy(
                                    context,
                                    str(row["command"]),
                                    float(record["perplexity"]),
                                    policy=None,
                                    seed=seed,
                                    fixed_weight=FIXED_WEIGHTS[name],
                                )
                        reward, trajectory, metrics = trajectory_reward(
                            context, action, scene.gt_trajectory_20, scales
                        )
                        result = {
                            "seed": int(seed),
                            "reward": reward,
                            "metrics": metrics,
                            "selected_weights": [float(item["weight"]) for item in guidance],
                            "trajectory_4hz_xy_m": trajectory.astype(float).tolist(),
                        }
                        if name == "q1":
                            result["guidance"] = guidance
                        conditions[name].append(result)
                payload = {
                    "schema": ROW_SCHEMA,
                    "created_at": utc_now(),
                    "scene_id": scene_id,
                    "command": row["command"],
                    "nav_text": row["nav_text"],
                    "coc_text": str(record["coc_text"]),
                    "raw_perplexity": float(record["perplexity"]),
                    "condition_semantics": {
                        "prompt_only_w0": (
                            "v=v_prompt at all 10 steps; route command remains in the prompt; "
                            "forced-CoC velocity contribution is exactly zero"
                        ),
                        "fixed_w0p5": "v=v_prompt+0.5*(v_coc-v_prompt) at all 10 steps",
                        "default_w1": "v=v_coc at all 10 steps",
                        "q1": "Q1 selects one of the seven weights at every diffusion step",
                    },
                    "conditions": conditions,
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
                    f"eval {index}/{len(ids)} complete {scene_id} "
                    f"command={row['command']} elapsed={payload['elapsed_s']:.1f}s",
                    flush=True,
                )
                del context, model_input, scene, action
            except Exception as error:  # noqa: BLE001 - preserve all Scene failures
                failure = {
                    "scene_id": scene_id,
                    "error": repr(error),
                    "traceback": traceback.format_exc(),
                }
                errors.append(failure)
                atomic_json(scene_output / f"{scene_id}.error.json", failure)
                print(f"ERROR eval {scene_id}: {error!r}", flush=True)
            finally:
                gc.collect()
                torch.cuda.empty_cache()
            elapsed = time.monotonic() - started
            finished = completed + len(errors)
            atomic_json(
                output / "progress.json",
                {
                    "schema": MANIFEST_SCHEMA,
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
        "schema": MANIFEST_SCHEMA,
        "status": "complete" if completed == len(ids) and not errors else "partial",
        "completed_at": utc_now(),
        "requested": len(ids),
        "complete": completed,
        "errors": len(errors),
        "error_rows": errors,
        "conditions": list(CONDITIONS),
        "condition_semantics": {
            "prompt_only_w0": "command-conditioned prompt-only velocity; forced CoC contribution disabled",
            "fixed_w0p5": "fixed CoC-CFG w=0.5",
            "default_w1": "default CoC-CFG w=1",
            "q1": "adaptive Q1 with raw PPL and inference action penalty 0",
        },
        "seeds": list(DIFFUSION_SEEDS),
        "checkpoint_sha256": checkpoint_hashes,
        "q1_manifest_sha256": sha256(checkpoint_root / "experiment_manifest.json"),
        "q1_target_contract": TARGET_CONTRACT,
        "inference_action_penalty": 0.0,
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
        "q1_training_device": q1_manifest["training_device"],
    }
    atomic_json(output / "manifest.json", manifest)
    atomic_json(output / "progress.json", manifest)
    print(
        json.dumps(
            {key: value for key, value in manifest.items() if key != "source_contract"}, indent=2
        ),
        flush=True,
    )
    if manifest["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
