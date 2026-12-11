#!/usr/bin/env python3
"""Capture resumable command-conditioned NuRec D1 replay with raw PPL."""

from __future__ import annotations

from ..settings import CODE_ROOT

import argparse
import fcntl
import gc
import hashlib
import json
import time
import traceback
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
    atomic_npz,
    build_command_model_input,
    ensure_jm_path,
    load_coc_record,
    load_model,
    load_protocol,
    load_reward_scales,
    protocol_rows,
    read_ids,
    reward_contract,
    sha256,
    trajectory_reward,
    utc_now,
    validate_runtime_prompt,
)
from .state_adapter import make_command_state

DEFAULT_IDS = EXPERIMENT_ROOT / "splits" / "train120.txt"
DEFAULT_OUTPUT = EXPERIMENT_ROOT / "outputs" / "replay" / "d1.npz"
PIECE_SCHEMA = "nurec_gt_timed_command_coc_cfg_d1_piece_v1"
REPLAY_SCHEMA = "nurec_gt_timed_command_coc_cfg_d1_v1"

ARRAY_KEYS = (
    "scene_features",
    "state_features",
    "actions",
    "q_rfs",
    "advantage",
    "base_rfs",
    "candidate_trajectory_20",
    "base_trajectory_20",
    "candidate_ade3",
    "candidate_ade5",
    "candidate_fde3",
    "candidate_fde5",
    "candidate_cost",
    "base_ade3",
    "base_ade5",
    "base_fde3",
    "base_fde5",
    "base_cost",
    "step_idx",
    "seed",
    "base_w",
    "behavior_w",
    "scene_ids",
    "q_commands",
    "nav_texts",
    "episode_id",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-ids", type=Path, default=DEFAULT_IDS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-scenes", type=int)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--attention", default=ATTENTION_IMPLEMENTATION)
    return parser.parse_args()


def choose_behavior(scene_id: str, command: str, seed: int, step: int) -> float:
    material = f"d1:260903:{scene_id}:{command}:{seed}:{step}".encode()
    rng_seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "little") % (2**32)
    rng = np.random.default_rng(rng_seed)
    if float(rng.random()) >= 0.2:
        return 1.0
    nonbase = np.asarray([value for value in ACTION_VALUES if value != 1.0])
    probabilities = np.asarray((0.12, 0.18, 0.20, 0.20, 0.18, 0.12))
    return float(rng.choice(nonbase, p=probabilities))


def rollout_w1(
    context: Any,
    x: torch.Tensor,
    start: int,
    time_grid: torch.Tensor,
) -> torch.Tensor:
    from coc_cfg_alpasim._vendor.q2b04.modeling import guided_velocity

    output = x.detach()
    shape = (1,) + (1,) * len(context.model.diffusion.x_dims)
    for index in range(start, NUM_STEPS):
        t = time_grid[index].view(shape)
        dt = (time_grid[index + 1] - time_grid[index]).view(shape)
        v_coc, v_prompt = context.velocities(output, t)
        output = (output + dt.to(v_prompt.dtype) * guided_velocity(v_coc, v_prompt, 1.0)).detach()
    return output


def append_metrics(result: dict[str, list], prefix: str, metrics: dict[str, float]) -> None:
    result[f"{prefix}_ade3"].append(metrics["ade3_m"])
    result[f"{prefix}_ade5"].append(metrics["ade5_m"])
    result[f"{prefix}_fde3"].append(metrics["fde3_m"])
    result[f"{prefix}_fde5"].append(metrics["fde5_m"])
    result[f"{prefix}_cost"].append(metrics["normalized_cost"])


def capture_scene(
    scene: Any,
    context: Any,
    raw_perplexity: float,
    nav_text: str,
    q_command: str,
    scales: dict[str, float],
) -> dict[str, np.ndarray]:
    from coc_cfg_alpasim._vendor.q2b04.modeling import guided_velocity

    result: dict[str, list[Any]] = {key: [] for key in ARRAY_KEYS}
    time_grid = torch.linspace(0.0, 1.0, NUM_STEPS + 1, device=context.device)
    shape = (1,) + (1,) * len(context.model.diffusion.x_dims)
    for seed in DIFFUSION_SEEDS:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        x = torch.randn(1, *context.model.diffusion.x_dims, device=context.device)
        previous = 1.0
        for step in range(NUM_STEPS):
            t = time_grid[step].view(shape)
            dt_scalar = time_grid[step + 1] - time_grid[step]
            dt = dt_scalar.view(shape)
            v_coc, v_prompt = context.velocities(x, t)
            state = make_command_state(
                q_command,
                step,
                NUM_STEPS,
                float(time_grid[step]),
                float(dt_scalar),
                1.0,
                previous,
                x,
                v_coc,
                v_prompt,
            )

            base_next = (x + dt.to(v_prompt.dtype) * guided_velocity(v_coc, v_prompt, 1.0)).detach()
            base_terminal = rollout_w1(context, base_next, step + 1, time_grid)
            base_reward, _base_prediction, base_metrics = trajectory_reward(
                context, base_terminal, scene.gt_trajectory_20, scales
            )
            for action in ACTION_VALUES:
                if action == 1.0:
                    score = base_reward
                    metrics = base_metrics
                    _prediction = _base_prediction
                else:
                    next_x = (
                        x + dt.to(v_prompt.dtype) * guided_velocity(v_coc, v_prompt, float(action))
                    ).detach()
                    terminal = rollout_w1(context, next_x, step + 1, time_grid)
                    score, _prediction, metrics = trajectory_reward(
                        context, terminal, scene.gt_trajectory_20, scales
                    )
                result["candidate_trajectory_20"].append(_prediction.copy())
                result["base_trajectory_20"].append(_base_prediction.copy())
                result["scene_features"].append([raw_perplexity])
                result["state_features"].append(state)
                result["actions"].append([action])
                result["q_rfs"].append(score)
                result["advantage"].append(score - base_reward)
                result["base_rfs"].append(base_reward)
                append_metrics(result, "candidate", metrics)
                append_metrics(result, "base", base_metrics)
                result["step_idx"].append(step)
                result["seed"].append(seed)
                result["base_w"].append(1.0)
                result["behavior_w"].append(previous)
                result["scene_ids"].append(scene.scene_id)
                result["q_commands"].append(q_command)
                result["nav_texts"].append(nav_text)
                result["episode_id"].append(0)

            behavior = choose_behavior(scene.scene_id, q_command, seed, step)
            x = (x + dt.to(v_prompt.dtype) * guided_velocity(v_coc, v_prompt, behavior)).detach()
            previous = behavior

    dtypes = {
        "scene_features": np.float32,
        "state_features": np.float32,
        "actions": np.float32,
        "q_rfs": np.float32,
        "advantage": np.float32,
        "base_rfs": np.float32,
        "candidate_trajectory_20": np.float32,
        "base_trajectory_20": np.float32,
        "candidate_ade3": np.float32,
        "candidate_ade5": np.float32,
        "candidate_fde3": np.float32,
        "candidate_fde5": np.float32,
        "candidate_cost": np.float32,
        "base_ade3": np.float32,
        "base_ade5": np.float32,
        "base_fde3": np.float32,
        "base_fde5": np.float32,
        "base_cost": np.float32,
        "step_idx": np.int32,
        "seed": np.int32,
        "base_w": np.float32,
        "behavior_w": np.float32,
        "scene_ids": str,
        "q_commands": str,
        "nav_texts": str,
        "episode_id": np.int32,
    }
    arrays = {key: np.asarray(values, dtype=dtypes[key]) for key, values in result.items()}
    if arrays["state_features"].shape != (140, 293):
        raise RuntimeError(f"unexpected state shape: {arrays['state_features'].shape}")
    if arrays["scene_features"].shape != (140, 1):
        raise RuntimeError(f"unexpected scene feature shape: {arrays['scene_features'].shape}")
    if not np.all(arrays["scene_features"][:, 0] == np.float32(raw_perplexity)):
        raise RuntimeError("raw PPL was transformed or changed in replay rows")
    base_rows = np.isclose(arrays["actions"][:, 0], 1.0)
    if not np.array_equal(arrays["advantage"][base_rows], np.zeros(20, dtype=np.float32)):
        raise RuntimeError("w=1 replay rows must have exactly zero advantage")
    return arrays


def piece_metadata(path: Path) -> dict[str, Any] | None:
    try:
        with np.load(path, allow_pickle=False) as archive:
            if not (set(ARRAY_KEYS) | {"metadata_json"}).issubset(archive.files):
                return None
            if archive["state_features"].shape != (140, 293):
                return None
            if archive["scene_features"].shape != (140, 1):
                return None
            if archive["actions"].shape != (140, 1):
                return None
            if any(len(archive[key]) != 140 for key in ARRAY_KEYS):
                return None
            numeric = set(ARRAY_KEYS) - {"scene_ids", "q_commands", "nav_texts"}
            if any(not np.isfinite(archive[key]).all() for key in numeric):
                return None
            if set(archive["seed"].astype(int)) != set(DIFFUSION_SEEDS):
                return None
            if set(archive["step_idx"].astype(int)) != set(range(NUM_STEPS)):
                return None
            if not np.allclose(
                sorted(np.unique(archive["actions"][:, 0]).astype(float)),
                ACTION_VALUES,
            ):
                return None
            base_rows = np.isclose(archive["actions"][:, 0], 1.0)
            if not np.array_equal(archive["advantage"][base_rows], np.zeros(20, dtype=np.float32)):
                return None
            return json.loads(str(archive["metadata_json"].item()))
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def piece_valid(path: Path, contract: dict[str, Any]) -> bool:
    metadata = piece_metadata(path)
    return bool(
        metadata
        and metadata.get("schema") == PIECE_SCHEMA
        and metadata.get("status") == "complete"
        and metadata.get("contract") == contract
    )


def aggregate(ids: list[str], pieces: Path, output: Path) -> dict[str, Any]:
    collected: dict[str, list[np.ndarray]] = {key: [] for key in ARRAY_KEYS}
    for scene_id in ids:
        with np.load(pieces / f"{scene_id}.npz", allow_pickle=False) as archive:
            for key in ARRAY_KEYS:
                collected[key].append(archive[key])
    merged = {key: np.concatenate(values, axis=0) for key, values in collected.items()}
    expected_rows = len(ids) * 140
    if len(merged["actions"]) != expected_rows:
        raise RuntimeError("aggregate row count mismatch")
    atomic_npz(output, **merged)
    return {
        "schema": REPLAY_SCHEMA,
        "status": "complete",
        "stage": "d1",
        "scenes": len(ids),
        "groups": len(ids) * len(DIFFUSION_SEEDS) * NUM_STEPS,
        "rows": expected_rows,
        "output": str(output.resolve()),
        "sha256": sha256(output),
        "scene_feature": "raw_perplexity",
        "state": "canonical 293-D command-aware state; training selects canonical 37 dims",
        "continuation": "current candidate w, then w=1 through terminal",
        "behavior": "80% w=1, 20% deterministic random non-base",
        "reward": reward_contract(),
    }


def main() -> None:
    args = parse_args()
    if args.device != DEVICE or args.attention != ATTENTION_IMPLEMENTATION:
        raise ValueError("runtime is locked to cuda:0 with SDPA")
    protocol = load_protocol()
    rows = protocol_rows(protocol)
    ids = read_ids(args.scene_ids)
    frozen_train_order = read_ids(DEFAULT_IDS)
    frozen_train = set(frozen_train_order)
    if not ids or len(ids) != len(set(ids)) or not set(ids).issubset(frozen_train):
        raise RuntimeError("D1 may use only unique frozen train120 Scene IDs")
    if args.output.resolve() == DEFAULT_OUTPUT.resolve() and ids != frozen_train_order:
        raise RuntimeError("the canonical full D1 output requires the exact frozen train120 order")
    if args.max_scenes is not None:
        if args.max_scenes < 1:
            raise ValueError("--max-scenes must be positive")
        ids = ids[: args.max_scenes]
    output = ensure_jm_path(args.output)
    pieces = output.parent / f"{output.stem}_pieces"
    pieces.mkdir(parents=True, exist_ok=True)
    lock = (output.parent / f".{output.stem}.lock").open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError(f"another capture owns {lock.name}") from error

    scales_path = EXPERIMENT_ROOT / "outputs" / "reward_scales.json"
    scales = load_reward_scales(scales_path)
    scales_hash = sha256(scales_path)
    protocol_hash = sha256(PROTOCOL_PATH)
    implementation = {
        "runner": sha256(Path(__file__).resolve()),
        "common": sha256(CODE_ROOT / "common.py"),
        "state_adapter": sha256(CODE_ROOT / "state_adapter.py"),
        "modeling": sha256(Q2B04_SRC / "q2b04" / "modeling.py"),
        "q_policy": sha256(Q2B04_SRC / "q2b04" / "q_policy.py"),
        "evaluate": sha256(Q2B04_SRC / "q2b04" / "evaluate.py"),
    }
    provenance: dict[str, dict[str, Any]] = {}
    pending: list[str] = []
    for scene_id in ids:
        row = rows[scene_id]
        scene_path = SCENE_ROOT / f"{scene_id}.npz"
        coc_path = COC_ROOT / f"{scene_id}.json"
        if Path(row["npz"]) != scene_path or sha256(scene_path) != row["npz_sha256"]:
            raise RuntimeError(f"Scene path/hash changed: {scene_id}")
        record = load_coc_record(scene_id, row)
        contract = {
            "scene_id": scene_id,
            "scene_sha256": row["npz_sha256"],
            "coc_sha256": sha256(coc_path),
            "reward_scales_sha256": scales_hash,
            "protocol_sha256": protocol_hash,
            "implementation_sha256": implementation,
            "raw_perplexity": float(record["perplexity"]),
            "scene_feature": "raw_perplexity",
            "nav_text": row["nav_text"],
            "q_command": row["command"],
            "actions": list(ACTION_VALUES),
            "seeds": list(DIFFUSION_SEEDS),
            "steps": NUM_STEPS,
        }
        provenance[scene_id] = {"row": row, "record": record, "contract": contract}
        if not piece_valid(pieces / f"{scene_id}.npz", contract):
            pending.append(scene_id)

    started = time.monotonic()
    errors: list[dict[str, str]] = []
    placement = None
    if pending:
        model, processor, helper, placement = load_model(args.device, args.attention)
        from coc_cfg_alpasim._vendor.q2b04.data import load_scene
        from coc_cfg_alpasim._vendor.q2b04.modeling import prepare_forced_coc

        for index, scene_id in enumerate(ids, start=1):
            info = provenance[scene_id]
            target = pieces / f"{scene_id}.npz"
            if scene_id not in pending:
                print(f"d1 {index}/{len(ids)} skip {scene_id}", flush=True)
                continue
            scene_started = time.monotonic()
            try:
                row = info["row"]
                record = info["record"]
                scene = load_scene(SCENE_ROOT / f"{scene_id}.npz")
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
                with torch.inference_mode():
                    arrays = capture_scene(
                        scene,
                        context,
                        float(record["perplexity"]),
                        str(row["nav_text"]),
                        str(row["command"]),
                        scales,
                    )
                metadata = {
                    "schema": PIECE_SCHEMA,
                    "status": "complete",
                    "created_at": utc_now(),
                    "scene_id": scene_id,
                    "scene_feature": "raw_perplexity",
                    "raw_perplexity": float(record["perplexity"]),
                    "nav_text": row["nav_text"],
                    "q_command": row["command"],
                    "prompt_audit": prompt_audit,
                    "model_placement": placement,
                    "contract": info["contract"],
                    "elapsed_s": time.monotonic() - scene_started,
                }
                atomic_npz(
                    target, **arrays, metadata_json=np.asarray(json.dumps(metadata, sort_keys=True))
                )
                error_path = pieces / f"{scene_id}.error.json"
                if error_path.exists():
                    error_path.unlink()
                print(
                    f"d1 {index}/{len(ids)} complete {scene_id} "
                    f"command={row['command']} ppl={record['perplexity']:.6f} "
                    f"elapsed={metadata['elapsed_s']:.1f}s",
                    flush=True,
                )
                del context, model_input, scene, arrays
            except Exception as error:  # noqa: BLE001 - persist all failures
                failure = {
                    "scene_id": scene_id,
                    "error": repr(error),
                    "traceback": traceback.format_exc(),
                }
                errors.append(failure)
                atomic_json(pieces / f"{scene_id}.error.json", failure)
                print(f"ERROR d1 {scene_id}: {error!r}", flush=True)
            finally:
                gc.collect()
                torch.cuda.empty_cache()
            complete = sum(
                piece_valid(pieces / f"{value}.npz", provenance[value]["contract"]) for value in ids
            )
            elapsed = time.monotonic() - started
            atomic_json(
                output.with_suffix(".progress.json"),
                {
                    "status": "running" if complete < len(ids) else "complete",
                    "stage": "d1",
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
        if not piece_valid(pieces / f"{scene_id}.npz", provenance[scene_id]["contract"])
    ]
    if invalid or errors:
        atomic_json(
            output.with_suffix(".manifest.json"),
            {"status": "partial", "stage": "d1", "invalid": invalid, "errors": errors},
        )
        raise RuntimeError(f"D1 incomplete: invalid={len(invalid)} errors={len(errors)}")

    manifest = aggregate(ids, pieces, output)
    manifest.update(
        {
            "completed_at": utc_now(),
            "elapsed_s_this_run": time.monotonic() - started,
            "protocol_sha256": protocol_hash,
            "scene_ids_sha256": sha256(args.scene_ids),
            "reward_scales_sha256": scales_hash,
            "implementation_sha256": implementation,
            "model_placement": placement,
        }
    )
    atomic_json(output.with_suffix(".manifest.json"), manifest)
    atomic_json(output.with_suffix(".progress.json"), manifest)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
