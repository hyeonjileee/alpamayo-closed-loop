#!/usr/bin/env python3
"""Calibrate fixed NuRec GT-error reward scales on Q-train90."""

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
    REWARD_SCALE_FLOORS_M,
    REWARD_WEIGHTS,
    SCENE_ROOT,
    atomic_json,
    build_command_model_input,
    ensure_jm_path,
    load_coc_record,
    load_model,
    load_protocol,
    protocol_rows,
    raw_trajectory_metrics,
    read_ids,
    reward_contract,
    sha256,
    utc_now,
    validate_runtime_prompt,
)

DEFAULT_IDS = EXPERIMENT_ROOT / "splits" / "q_train90.txt"
DEFAULT_OUTPUT = EXPERIMENT_ROOT / "outputs" / "calibration"
DEFAULT_SCALES = EXPERIMENT_ROOT / "outputs" / "reward_scales.json"
SCHEMA = "nurec_gt_timed_command_reward_calibration_scene_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-ids", type=Path, default=DEFAULT_IDS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-scenes", type=int)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--attention", default=ATTENTION_IMPLEMENTATION)
    return parser.parse_args()


def cache_valid(path: Path, contract: dict) -> bool:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return bool(
            payload.get("schema") == SCHEMA
            and payload.get("status") == "complete"
            and payload.get("contract") == contract
            and len(payload.get("rollouts", [])) == len(DIFFUSION_SEEDS)
            and {int(row["seed"]) for row in payload["rollouts"]} == set(DIFFUSION_SEEDS)
            and all(
                np.isfinite(float(value))
                for rollout in payload["rollouts"]
                for value in rollout["metrics"].values()
            )
        )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


def main() -> None:
    args = parse_args()
    if args.device != DEVICE or args.attention != ATTENTION_IMPLEMENTATION:
        raise ValueError("runtime is locked to cuda:0 with SDPA")
    protocol = load_protocol()
    rows = protocol_rows(protocol)
    ids = read_ids(args.scene_ids)
    frozen_q_train = read_ids(DEFAULT_IDS)
    if ids != frozen_q_train and args.max_scenes is None:
        raise RuntimeError("full calibration requires the exact frozen Q-train90 order")
    if not ids or len(ids) != len(set(ids)) or not set(ids).issubset(rows):
        raise RuntimeError("invalid calibration Scene IDs")
    if args.max_scenes is not None:
        if args.max_scenes < 1:
            raise ValueError("--max-scenes must be positive")
        ids = ids[: args.max_scenes]

    output = ensure_jm_path(args.output)
    scene_output = output / "scenes"
    scene_output.mkdir(parents=True, exist_ok=True)
    lock_path = output / ".calibration.lock"
    lock = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError("another reward calibration is active") from error

    implementation = {
        "runner": sha256(Path(__file__).resolve()),
        "common": sha256(CODE_ROOT / "common.py"),
        "modeling": sha256(Q2B04_SRC / "q2b04" / "modeling.py"),
        "evaluate": sha256(Q2B04_SRC / "q2b04" / "evaluate.py"),
    }
    protocol_hash = sha256(PROTOCOL_PATH)
    provenance: dict[str, dict] = {}
    pending: list[str] = []
    for scene_id in ids:
        row = rows[scene_id]
        scene_path = Path(row["npz"])
        coc_path = COC_ROOT / f"{scene_id}.json"
        if scene_path != SCENE_ROOT / f"{scene_id}.npz":
            raise RuntimeError(f"unexpected Scene location: {scene_path}")
        if sha256(scene_path) != row["npz_sha256"]:
            raise RuntimeError(f"Scene hash changed: {scene_id}")
        record = load_coc_record(scene_id, row)
        contract = {
            "scene_id": scene_id,
            "scene_sha256": row["npz_sha256"],
            "coc_sha256": sha256(coc_path),
            "protocol_sha256": protocol_hash,
            "q_train90_sha256": sha256(DEFAULT_IDS),
            "implementation_sha256": implementation,
            "seeds": list(DIFFUSION_SEEDS),
            "weight": 1.0,
            "scene_feature": "raw_perplexity",
            "raw_perplexity": float(record["perplexity"]),
            "nav_text": row["nav_text"],
            "q_command": row["command"],
        }
        target = scene_output / f"{scene_id}.json"
        provenance[scene_id] = {
            "row": row,
            "record": record,
            "contract": contract,
            "target": target,
        }
        if not cache_valid(target, contract):
            pending.append(scene_id)

    started = time.monotonic()
    placement = None
    errors: list[dict] = []
    if pending:
        model, processor, helper, placement = load_model(args.device, args.attention)
        from coc_cfg_alpasim._vendor.q2b04.data import load_scene
        from coc_cfg_alpasim._vendor.q2b04.evaluate import trajectory_to_waymo_4hz
        from coc_cfg_alpasim._vendor.q2b04.modeling import prepare_forced_coc, sample_with_policy

        for index, scene_id in enumerate(ids, start=1):
            info = provenance[scene_id]
            if scene_id not in pending:
                print(f"calibration {index}/{len(ids)} skip {scene_id}", flush=True)
                continue
            scene_started = time.monotonic()
            target = info["target"]
            try:
                row = info["row"]
                record = info["record"]
                scene = load_scene(Path(row["npz"]))
                if scene.scene_id != scene_id or scene.command != row["command"]:
                    raise RuntimeError("Scene ID/coarse command mismatch")
                model_input, prompt_audit = build_command_model_input(
                    scene,
                    str(row["nav_text"]),
                    processor,
                    helper,
                    model.tokenizer,
                    args.device,
                )
                validate_runtime_prompt(record, prompt_audit)
                context = prepare_forced_coc(
                    model, model_input, str(record["coc_text"]).strip(), args.device
                )
                rollouts = []
                for seed in DIFFUSION_SEEDS:
                    with torch.inference_mode():
                        action, guidance = sample_with_policy(
                            context,
                            str(row["command"]),
                            float(record["perplexity"]),
                            policy=None,
                            seed=seed,
                            fixed_weight=1.0,
                        )
                    prediction = trajectory_to_waymo_4hz(context.trajectory(action)[:, :2])
                    rollouts.append(
                        {
                            "seed": seed,
                            "weight": 1.0,
                            "metrics": raw_trajectory_metrics(prediction, scene.gt_trajectory_20),
                            "trajectory_4hz_xy_m": prediction.astype(float).tolist(),
                            "selected_weights": [float(item["weight"]) for item in guidance],
                        }
                    )
                payload = {
                    "schema": SCHEMA,
                    "status": "complete",
                    "created_at": utc_now(),
                    "scene_id": scene_id,
                    "nav_text": row["nav_text"],
                    "q_command": row["command"],
                    "coc_text": record["coc_text"],
                    "raw_perplexity": float(record["perplexity"]),
                    "scene_feature": "raw_perplexity",
                    "prompt_audit": prompt_audit,
                    "model_placement": placement,
                    "contract": info["contract"],
                    "rollouts": rollouts,
                    "elapsed_s": time.monotonic() - scene_started,
                }
                atomic_json(target, payload)
                error_path = scene_output / f"{scene_id}.error.json"
                if error_path.exists():
                    error_path.unlink()
                print(
                    f"calibration {index}/{len(ids)} complete {scene_id} "
                    f"elapsed={payload['elapsed_s']:.1f}s",
                    flush=True,
                )
                del context, model_input, scene, action
            except Exception as error:  # noqa: BLE001 - persist all failures
                failure = {
                    "scene_id": scene_id,
                    "error": repr(error),
                    "traceback": traceback.format_exc(),
                }
                errors.append(failure)
                atomic_json(scene_output / f"{scene_id}.error.json", failure)
                print(f"ERROR calibration {scene_id}: {error!r}", flush=True)
            finally:
                gc.collect()
                torch.cuda.empty_cache()
            complete = sum(
                cache_valid(provenance[value]["target"], provenance[value]["contract"])
                for value in ids
            )
            elapsed = time.monotonic() - started
            atomic_json(
                output / "progress.json",
                {
                    "status": "running" if complete < len(ids) else "complete",
                    "complete": complete,
                    "requested": len(ids),
                    "remaining": len(ids) - complete,
                    "elapsed_s": elapsed,
                    "eta_s": elapsed / max(complete, 1) * (len(ids) - complete),
                    "errors_this_run": errors,
                },
            )

    invalid = [
        scene_id
        for scene_id in ids
        if not cache_valid(provenance[scene_id]["target"], provenance[scene_id]["contract"])
    ]
    if invalid or errors:
        raise RuntimeError(
            f"reward calibration incomplete: invalid={len(invalid)} errors={len(errors)}"
        )
    if args.max_scenes is not None or ids != frozen_q_train:
        print(f"partial calibration validation complete: {len(ids)} scenes", flush=True)
        return

    records = [
        json.loads(provenance[scene_id]["target"].read_text(encoding="utf-8")) for scene_id in ids
    ]
    seed_mean_by_scene: dict[str, dict[str, float]] = {}
    for record in records:
        seed_mean_by_scene[record["scene_id"]] = {
            key: float(np.mean([run["metrics"][f"{key}_m"] for run in record["rollouts"]]))
            for key in REWARD_WEIGHTS
        }
    raw_medians = {
        key: float(np.median([values[key] for values in seed_mean_by_scene.values()]))
        for key in REWARD_WEIGHTS
    }
    scales = {key: max(raw_medians[key], REWARD_SCALE_FLOORS_M[key]) for key in REWARD_WEIGHTS}
    command_counts = Counter(rows[scene_id]["command"] for scene_id in ids)
    payload = {
        "schema": "nurec_gt_ade_reward_scales_v1",
        "status": "complete",
        "created_at": utc_now(),
        "scene_feature": "raw_perplexity",
        "protocol_sha256": protocol_hash,
        "q_train90_sha256": sha256(DEFAULT_IDS),
        "q_train90_count": len(ids),
        "q_train90_command_counts": dict(command_counts),
        "seeds": list(DIFFUSION_SEEDS),
        "baseline_weight": 1.0,
        "aggregation": "median across 90 per-scene means of seeds 42 and 123",
        "raw_medians_m": raw_medians,
        "scale_floors_m": REWARD_SCALE_FLOORS_M,
        "floor_applied": {
            key: bool(raw_medians[key] < REWARD_SCALE_FLOORS_M[key]) for key in REWARD_WEIGHTS
        },
        "scales_m": scales,
        "reward": reward_contract(),
        "implementation_sha256": implementation,
        "calibration_records": {
            "root": str(scene_output.resolve()),
            "count": len(records),
        },
        "elapsed_s_this_run": time.monotonic() - started,
    }
    atomic_json(DEFAULT_SCALES, payload)
    atomic_json(
        output / "summary.json",
        {**payload, "reward_scales_sha256": sha256(DEFAULT_SCALES)},
    )
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
