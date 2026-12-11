"""Incrementally evaluate fixed CoC-CFG w=0.25 and w=2 on Eval358.

This intentionally uses a separate output tree.  Adding conditions to the
completed Q1 evaluator would change its cache contract and force all four
existing conditions to be recomputed.
"""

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
from .evaluate_q1 import (
    CONDITIONS as Q1_CONDITIONS,
)
from .evaluate_q1 import (
    MANIFEST_SCHEMA as Q1_MANIFEST_SCHEMA,
)
from .train_q1 import TARGET_CONTRACT

DEFAULT_IDS = EXPERIMENT_ROOT / "splits" / "eval358.txt"
DEFAULT_OUTPUT = EXPERIMENT_ROOT / "outputs" / "evaluation_fixed_w0p25_w2"
Q1_EVAL_ROOT = EXPERIMENT_ROOT / "outputs" / "evaluation_q1_anchor0p5_lambda0p01"
ROW_SCHEMA = "nurec_gt_timed_command_fixed_extremes_eval_scene_v1"
MANIFEST_SCHEMA = "nurec_gt_timed_command_fixed_extremes_eval_manifest_v1"
CONDITIONS = ("fixed_w0p25", "fixed_w2")
FIXED_WEIGHTS = {"fixed_w0p25": 0.25, "fixed_w2": 2.0}
ANALYSIS_ROLE = "post_hoc_exploratory_selected_after_q1_eval358_action_distribution_review"
METRIC_KEYS = ("ade3_m", "ade5_m", "fde3_m", "fde5_m")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-ids", type=Path, default=DEFAULT_IDS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--reference-q1-eval", type=Path, default=Q1_EVAL_ROOT)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--attention", default=ATTENTION_IMPLEMENTATION)
    parser.add_argument("--max-scenes", type=int)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate inputs/cache contracts without loading Alpamayo.",
    )
    return parser.parse_args()


def protocol_eval_rows(protocol: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row["scene_id"]): row for row in protocol["eval_scenes"]}


def validate_q1_reference(root: Path, ids_path: Path) -> tuple[dict[str, Any], str]:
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
        and manifest.get("eval_ids_sha256") == sha256(ids_path)
        and manifest.get("protocol_sha256") == sha256(PROTOCOL_PATH)
        and manifest.get("q1_target_contract") == TARGET_CONTRACT
        and manifest.get("inference_action_penalty") == 0.0
    ):
        raise RuntimeError("completed lambda=0.01 Q1 Eval358 contract mismatch")
    return manifest, sha256(manifest_path)


def validate_rollout(rollout: dict[str, Any], expected_seed: int, expected_weight: float) -> bool:
    try:
        metrics = rollout["metrics"]
        weights = np.asarray(rollout["selected_weights"], dtype=np.float64)
        trajectory = np.asarray(rollout["trajectory_4hz_xy_m"], dtype=np.float64)
        numeric = np.asarray(
            [
                float(rollout["reward"]),
                float(metrics["reward"]),
                float(metrics["normalized_cost"]),
                *[float(metrics[key]) for key in METRIC_KEYS],
            ],
            dtype=np.float64,
        )
        return bool(
            int(rollout["seed"]) == expected_seed
            and weights.shape == (10,)
            and np.allclose(weights, expected_weight, atol=0.0, rtol=0.0)
            and trajectory.shape == (20, 2)
            and np.isfinite(trajectory).all()
            and np.isfinite(numeric).all()
            and np.isclose(numeric[0], numeric[1], atol=1e-12, rtol=0.0)
            and np.isclose(numeric[0], -numeric[2], atol=1e-12, rtol=0.0)
        )
    except (KeyError, TypeError, ValueError):
        return False


def cached_valid(path: Path, contract: dict[str, Any]) -> bool:
    if not path.is_file():
        return False
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
        if not (
            row.get("schema") == ROW_SCHEMA
            and row.get("status") == "complete"
            and row.get("scene_id") == contract["scene_id"]
            and row.get("contract") == contract
            and set(row.get("conditions", {})) == set(CONDITIONS)
        ):
            return False
        for condition in CONDITIONS:
            rollouts = row["conditions"][condition]
            if len(rollouts) != len(DIFFUSION_SEEDS):
                return False
            if not all(
                validate_rollout(rollout, seed, FIXED_WEIGHTS[condition])
                for rollout, seed in zip(rollouts, DIFFUSION_SEEDS, strict=True)
            ):
                return False
        return True
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return False


def main() -> None:
    args = parse_args()
    if args.device != DEVICE or args.attention != ATTENTION_IMPLEMENTATION:
        raise ValueError("evaluation is locked to cuda:0 with SDPA")
    if args.max_scenes is not None and args.max_scenes < 1:
        raise ValueError("--max-scenes must be positive")

    output = ensure_jm_path(args.output)
    reference_root = ensure_jm_path(args.reference_q1_eval)
    output.mkdir(parents=True, exist_ok=True)
    scene_output = output / "scenes"
    scene_output.mkdir(parents=True, exist_ok=True)
    lock = (output / ".evaluation.lock").open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError("another fixed-extremes evaluation owns the output lock") from error

    protocol = load_protocol()
    rows = protocol_eval_rows(protocol)
    all_ids = read_ids(args.scene_ids)
    if not all_ids or len(all_ids) != len(set(all_ids)) or not set(all_ids).issubset(rows):
        raise RuntimeError("evaluation IDs are not a unique subset of frozen Eval358")
    if (
        args.output.resolve() == DEFAULT_OUTPUT.resolve()
        and args.max_scenes is None
        and all_ids != read_ids(DEFAULT_IDS)
    ):
        raise RuntimeError("default output requires the exact frozen Eval358 order")
    ids = all_ids[: args.max_scenes] if args.max_scenes is not None else all_ids
    q1_manifest, q1_manifest_hash = validate_q1_reference(reference_root, DEFAULT_IDS)

    scales_path = EXPERIMENT_ROOT / "outputs" / "reward_scales.json"
    scales = load_reward_scales(scales_path)
    implementation = {
        "runner": sha256(Path(__file__).resolve()),
        "common": sha256(CODE_ROOT / "common.py"),
        "modeling": sha256(Q2B04_SRC / "q2b04" / "modeling.py"),
        "evaluate": sha256(Q2B04_SRC / "q2b04" / "evaluate.py"),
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
        reference_contract = q1_manifest["source_contract"][scene_id]["contract"]
        if not (
            reference_contract.get("scene_sha256") == sha256(scene_path)
            and reference_contract.get("coc_sha256") == sha256(coc_path)
            and reference_contract.get("reward_scales_sha256") == sha256(scales_path)
            and reference_contract.get("protocol_sha256") == sha256(PROTOCOL_PATH)
            and reference_contract.get("eval_ids_sha256") == sha256(DEFAULT_IDS)
            and reference_contract.get("command") == row["command"]
            and reference_contract.get("nav_text") == row["nav_text"]
            and float(reference_contract.get("raw_perplexity")) == float(record["perplexity"])
        ):
            raise RuntimeError(f"Q1 paired source contract mismatch: {scene_id}")
        contract = {
            "scene_id": scene_id,
            "scene_sha256": sha256(scene_path),
            "coc_sha256": sha256(coc_path),
            "reward_scales_sha256": sha256(scales_path),
            "protocol_sha256": sha256(PROTOCOL_PATH),
            "eval_ids_sha256": sha256(args.scene_ids),
            "implementation_sha256": implementation,
            "conditions": list(CONDITIONS),
            "fixed_weights": FIXED_WEIGHTS,
            "analysis_role": ANALYSIS_ROLE,
            "seeds": list(DIFFUSION_SEEDS),
            "command": row["command"],
            "nav_text": row["nav_text"],
            "raw_perplexity": float(record["perplexity"]),
            "reference_q1_eval_manifest_sha256": q1_manifest_hash,
            "reference_q1_source_contract": reference_contract,
        }
        provenance[scene_id] = {"row": row, "record": record, "contract": contract}
        if not cached_valid(scene_output / f"{scene_id}.json", contract):
            pending.append(scene_id)

    preflight = {
        "schema": "nurec_gt_timed_command_fixed_extremes_eval_preflight_v1",
        "status": "valid",
        "validated_at": utc_now(),
        "scenes": len(ids),
        "command_distribution": dict(Counter(rows[scene_id]["command"] for scene_id in ids)),
        "conditions": list(CONDITIONS),
        "fixed_weights": FIXED_WEIGHTS,
        "analysis_role": ANALYSIS_ROLE,
        "seeds": list(DIFFUSION_SEEDS),
        "cached_scenes": len(ids) - len(pending),
        "pending_scenes": len(pending),
        "reference_q1_eval_manifest_sha256": q1_manifest_hash,
        "reward_scales_sha256": sha256(scales_path),
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "eval_ids_sha256": sha256(args.scene_ids),
        "implementation_sha256": implementation,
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

        for index, scene_id in enumerate(ids, start=1):
            info = provenance[scene_id]
            target = scene_output / f"{scene_id}.json"
            if scene_id not in pending:
                print(f"fixed-extremes {index}/{len(ids)} skip {scene_id}", flush=True)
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
                conditions: dict[str, list[dict[str, Any]]] = {
                    condition: [] for condition in CONDITIONS
                }
                for seed in DIFFUSION_SEEDS:
                    for condition in CONDITIONS:
                        with torch.inference_mode():
                            action, guidance = modeling.sample_with_policy(
                                context,
                                str(row["command"]),
                                float(record["perplexity"]),
                                policy=None,
                                seed=seed,
                                fixed_weight=FIXED_WEIGHTS[condition],
                            )
                        reward, trajectory, metrics = trajectory_reward(
                            context, action, scene.gt_trajectory_20, scales
                        )
                        conditions[condition].append(
                            {
                                "seed": int(seed),
                                "reward": reward,
                                "metrics": metrics,
                                "selected_weights": [float(item["weight"]) for item in guidance],
                                "trajectory_4hz_xy_m": trajectory.astype(float).tolist(),
                            }
                        )
                payload = {
                    "schema": ROW_SCHEMA,
                    "status": "complete",
                    "created_at": utc_now(),
                    "scene_id": scene_id,
                    "command": row["command"],
                    "nav_text": row["nav_text"],
                    "coc_text": str(record["coc_text"]),
                    "raw_perplexity": float(record["perplexity"]),
                    "condition_semantics": {
                        "fixed_w0p25": "fixed CoC-CFG w=0.25 at all 10 steps",
                        "fixed_w2": "fixed CoC-CFG w=2.0 at all 10 steps",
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
                    f"fixed-extremes {index}/{len(ids)} complete {scene_id} "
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
                print(f"ERROR fixed-extremes {scene_id}: {error!r}", flush=True)
            finally:
                gc.collect()
                torch.cuda.empty_cache()
            finished = completed + len(errors)
            elapsed = time.monotonic() - started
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
        "fixed_weights": FIXED_WEIGHTS,
        "analysis_role": ANALYSIS_ROLE,
        "condition_semantics": {
            "fixed_w0p25": "fixed CoC-CFG w=0.25 at all 10 steps",
            "fixed_w2": "fixed CoC-CFG w=2.0 at all 10 steps",
        },
        "seeds": list(DIFFUSION_SEEDS),
        "reference_q1_eval": str(reference_root.resolve()),
        "reference_q1_eval_manifest_sha256": q1_manifest_hash,
        "reference_q1_checkpoint_sha256": q1_manifest["checkpoint_sha256"],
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
    }
    atomic_json(output / "manifest.json", manifest)
    atomic_json(output / "progress.json", manifest)
    print(
        json.dumps(
            {key: value for key, value in manifest.items() if key != "source_contract"},
            indent=2,
        ),
        flush=True,
    )
    if manifest["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
