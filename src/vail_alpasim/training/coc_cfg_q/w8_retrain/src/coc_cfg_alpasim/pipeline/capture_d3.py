"""Capture resumable NuRec D3 replay under the frozen validated Q2 policy."""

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
from .capture_d1 import ARRAY_KEYS, append_metrics
from .capture_d2 import (
    DEFAULT_D1,
    DEFAULT_IDS,
    RANDOM_NONBASE_PROBABILITIES,
    load_q1_lineage,
    validate_d1_lineage,
)
from .capture_d2 import DEFAULT_OUTPUT as DEFAULT_D2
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
from .train_q1 import TARGET_CONTRACT
from .train_q2 import CHECKPOINT_SELECTION as Q2_CHECKPOINT_SELECTION
from .train_q2 import (
    D2_VALIDATION_SCHEMA,
    Q2_SCHEMA,
    normalization_equal,
)
from .train_q2 import DEFAULT_OUTPUT as DEFAULT_Q2
from .train_q2 import OBJECTIVE_CONTRACT as Q2_OBJECTIVE_CONTRACT

DEFAULT_OUTPUT = EXPERIMENT_ROOT / "outputs" / "replay" / "d3_q2_anchor0p5_lambda0p01.npz"
FROZEN_PROTOCOL_PATH = EXPERIMENT_ROOT / "outputs" / "d3_q3_protocol_frozen.json"
FROZEN_PROTOCOL_SCHEMA = "nurec_gt_timed_command_d3_q3_protocol_frozen_v1"
FROZEN_IMPLEMENTATION_FILES = (
    "common.py",
    "state_adapter.py",
    "evaluate_q_policy.py",
    "analyze_q_policy_evaluation.py",
    "capture_d3.py",
    "validate_d3.py",
    "train_q3.py",
    "validate_q3.py",
    "analyze_q3_validation.py",
    "freeze_d3_q3_protocol.py",
)
PIECE_SCHEMA = "nurec_gt_timed_command_coc_cfg_d3_q2_lambda0p01_piece_v1"
REPLAY_SCHEMA = "nurec_gt_timed_command_coc_cfg_d3_q2_lambda0p01_v1"
PREFLIGHT_SCHEMA = "nurec_gt_timed_command_coc_cfg_d3_preflight_v1"
Q2_VALIDATION_SCHEMA = "nurec_gt_timed_command_q2_validation_v1"
BEHAVIOR_RANDOM_SEED = 260716
BEHAVIOR_EPSILON = 0.2
REWARD_SCALES = EXPERIMENT_ROOT / "outputs" / "reward_scales.json"

BASELINE_DESCRIPTION = (
    "same encountered state: current w=1, then raw unpenalized Q2 through terminal"
)
CANDIDATE_DESCRIPTION = (
    "same encountered state: current candidate w, then raw unpenalized Q2 through terminal"
)
BEHAVIOR_DESCRIPTION = "80% raw unpenalized Q2 ensemble argmax, 20% deterministic random non-base"
DATA_FIREWALL = {
    "training_scene_source": "frozen train120 only",
    "eval358_used": False,
    "eval288_post_selection_untouched_used": False,
    "reserve438_used": False,
    "post_hoc_fixed_weight_results_used": False,
}
D3_CONTRACT = {
    "stage": "d3",
    "scene_source": "frozen train120 exact order",
    "actions": list(ACTION_VALUES),
    "diffusion_seeds": list(DIFFUSION_SEEDS),
    "diffusion_steps": NUM_STEPS,
    "scene_feature": "raw_perplexity",
    "behavior": {
        "policy": "raw unpenalized four-member Q2 ensemble argmax",
        "action_penalty": 0.0,
        "epsilon": BEHAVIOR_EPSILON,
        "random_seed": BEHAVIOR_RANDOM_SEED,
        "random_actions": [value for value in ACTION_VALUES if value != 1.0],
        "random_nonbase_probabilities": list(RANDOM_NONBASE_PROBABILITIES),
    },
    "baseline": BASELINE_DESCRIPTION,
    "candidate": CANDIDATE_DESCRIPTION,
    "advantage": "candidate terminal reward - same-state w=1 terminal reward",
    "reward": reward_contract(),
    "data_firewall": DATA_FIREWALL,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-ids", type=Path, default=DEFAULT_IDS)
    parser.add_argument("--q2-dir", type=Path, default=DEFAULT_Q2)
    parser.add_argument("--d2", type=Path, default=DEFAULT_D2)
    parser.add_argument("--d1", type=Path, default=DEFAULT_D1)
    parser.add_argument("--frozen-protocol", type=Path, default=FROZEN_PROTOCOL_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-scenes", type=int)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--attention", default=ATTENTION_IMPLEMENTATION)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="validate all frozen inputs and write a CPU-only D3 preflight",
    )
    return parser.parse_args()


def choose_behavior(
    scene_id: str,
    command: str,
    seed: int,
    step: int,
    greedy: float,
) -> float:
    """Choose deterministic epsilon=0.2 behavior around raw Q2 argmax."""

    material = f"{BEHAVIOR_RANDOM_SEED}:{seed}:{scene_id}:{command}:{step}".encode()
    rng_seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "little") % (2**32)
    rng = np.random.default_rng(rng_seed)
    if float(rng.random()) >= BEHAVIOR_EPSILON:
        return float(greedy)
    nonbase = np.asarray([value for value in ACTION_VALUES if value != 1.0], dtype=np.float32)
    return float(
        rng.choice(
            nonbase,
            p=np.asarray(RANDOM_NONBASE_PROBABILITIES, dtype=np.float64),
        )
    )


def _load_json(path: Path, description: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"missing {description}: {path}") from error
    except json.JSONDecodeError as error:
        raise RuntimeError(f"invalid JSON for {description}: {path}") from error
    if not isinstance(value, dict):
        raise TypeError(f"{description} must be a JSON object: {path}")
    return value


def load_d2_lineage(
    d2_path: Path,
    d1_path: Path,
    q1_dir: Path,
) -> dict[str, Any]:
    """Validate and bind D2 plus its exact Q1-to-D1 ancestry."""

    d2_path = d2_path.resolve()
    d1_path = d1_path.resolve()
    manifest_path = d2_path.with_suffix(".manifest.json")
    validation_path = d2_path.with_suffix(".validation.json")
    manifest = _load_json(manifest_path, "D2 manifest")
    validation = _load_json(validation_path, "D2 validation")
    d1_lineage = validate_d1_lineage(d1_path)
    q1_lineage = load_q1_lineage(q1_dir, d1_path)
    replay_hash = sha256(d2_path)
    errors: list[str] = []
    if not (
        manifest.get("schema") == "nurec_gt_timed_command_coc_cfg_d2_q1_lambda0p01_v1"
        and manifest.get("status") == "complete"
        and manifest.get("stage") == "d2"
        and int(manifest.get("scenes", -1)) == 120
        and int(manifest.get("groups", -1)) == 2400
        and int(manifest.get("rows", -1)) == 16800
        and manifest.get("sha256") == replay_hash
        and manifest.get("scene_ids_sha256") == sha256(DEFAULT_IDS)
        and manifest.get("protocol_sha256") == sha256(PROTOCOL_PATH)
        and manifest.get("reward_scales_sha256") == sha256(REWARD_SCALES)
        and manifest.get("reward") == reward_contract()
        and manifest.get("q1_lineage") == q1_lineage
        and manifest.get("d1_lineage") == d1_lineage
        and manifest.get("baseline") == "current w=1, then raw unpenalized Q1 through terminal"
        and manifest.get("continuation")
        == "current candidate w, then raw unpenalized Q1 through terminal"
        and manifest.get("behavior")
        == ("80% raw unpenalized Q1 ensemble argmax, 20% deterministic random non-base")
    ):
        errors.append("D2 manifest contract mismatch")
    if not (
        validation.get("schema") == D2_VALIDATION_SCHEMA
        and validation.get("status") == "valid"
        and validation.get("errors") == []
        and validation.get("replay_sha256") == replay_hash
        and validation.get("manifest_sha256") == sha256(manifest_path)
        and validation.get("scene_ids_sha256") == sha256(DEFAULT_IDS)
        and validation.get("q1_lineage") == q1_lineage
        and validation.get("d1_lineage") == d1_lineage
        and int(validation.get("scenes", -1)) == 120
        and int(validation.get("groups", -1)) == 2400
        and int(validation.get("rows", -1)) == 16800
        and validation.get("deterministic_behavior_chain_verified") is True
    ):
        errors.append("D2 validation contract mismatch")
    if errors:
        raise RuntimeError("; ".join(errors))
    return {
        "path": str(d2_path),
        "sha256": replay_hash,
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha256(manifest_path),
        "validation": str(validation_path.resolve()),
        "validation_sha256": sha256(validation_path),
        "q1_lineage": q1_lineage,
        "d1_lineage": d1_lineage,
    }


def load_q2_lineage(
    q2_dir: Path,
    d2_path: Path,
    d1_path: Path,
) -> dict[str, Any]:
    """Validate and content-bind Q2, D2, Q1, and D1 before D3 capture."""

    q2_dir = q2_dir.resolve()
    manifest_path = q2_dir / "experiment_manifest.json"
    validation_path = q2_dir / "validation.json"
    manifest = _load_json(manifest_path, "Q2 manifest")
    validation = _load_json(validation_path, "Q2 validation")
    q1_dir = Path(str(manifest.get("q1_dir", ""))).resolve()
    d2_lineage = load_d2_lineage(d2_path, d1_path, q1_dir)
    q1_lineage = d2_lineage["q1_lineage"]
    d1_lineage = d2_lineage["d1_lineage"]
    checkpoints = [q2_dir / f"seed{index}.pt" for index in range(4)]
    stray_checkpoints = sorted(path for path in q2_dir.glob("seed*.pt") if path not in checkpoints)
    checkpoint_hashes = [sha256(path) for path in checkpoints]
    q2_firewall = {
        "training_scene_source": "frozen train120 only",
        "eval358_used": False,
        "reserve438_used": False,
        "post_hoc_fixed_weight_results_used": False,
    }
    errors: list[str] = []
    if not (
        manifest.get("schema") == Q2_SCHEMA
        and manifest.get("status") == "complete"
        and manifest.get("stage") == "q2"
        and int(manifest.get("members", -1)) == 4
        and manifest.get("d1_sha256") == d1_lineage["sha256"]
        and manifest.get("d2_sha256") == d2_lineage["sha256"]
        and manifest.get("d2_manifest_sha256") == d2_lineage["manifest_sha256"]
        and manifest.get("d2_validation_sha256") == d2_lineage["validation_sha256"]
        and manifest.get("q1_manifest_sha256") == q1_lineage["experiment_manifest_sha256"]
        and manifest.get("q1_validation_sha256") == q1_lineage["validation_sha256"]
        and manifest.get("q1_checkpoint_sha256") == q1_lineage["checkpoint_sha256"]
        and manifest.get("protocol_sha256") == sha256(PROTOCOL_PATH)
        and manifest.get("reward") == reward_contract()
        and manifest.get("target_contract") == TARGET_CONTRACT
        and manifest.get("objective_contract") == Q2_OBJECTIVE_CONTRACT
        and manifest.get("checkpoint_selection") == Q2_CHECKPOINT_SELECTION
        and manifest.get("inference", {}).get("action_penalty") == 0.0
        and manifest.get("normalization") == "inherited unchanged from matching Q1 member"
        and manifest.get("data_firewall") == q2_firewall
        and all(path.is_file() for path in checkpoints)
        and not stray_checkpoints
        and manifest.get("checkpoint_sha256") == checkpoint_hashes
    ):
        errors.append("Q2 manifest contract mismatch")
    if not (
        validation.get("schema") == Q2_VALIDATION_SCHEMA
        and validation.get("status") == "valid"
        and validation.get("errors") == []
        and validation.get("manifest_sha256") == sha256(manifest_path)
        and validation.get("d1_sha256") == d1_lineage["sha256"]
        and validation.get("d2_sha256") == d2_lineage["sha256"]
        and validation.get("q1_manifest_sha256") == q1_lineage["experiment_manifest_sha256"]
        and validation.get("q1_validation_sha256") == q1_lineage["validation_sha256"]
        and validation.get("q1_checkpoint_sha256") == q1_lineage["checkpoint_sha256"]
        and validation.get("target_contract") == TARGET_CONTRACT
        and validation.get("objective_contract") == Q2_OBJECTIVE_CONTRACT
        and validation.get("checkpoint_selection") == Q2_CHECKPOINT_SELECTION
        and validation.get("normalization_inheritance") == "exact matching-member Q1 normalization"
        and validation.get("inference_action_penalty") == 0.0
        and validation.get("data_firewall") == q2_firewall
        and int(validation.get("members", -1)) == 4
    ):
        errors.append("Q2 validation contract mismatch")

    member_results = manifest.get("member_results", [])
    members = manifest.get("member_split", {}).get("members", [])
    if len(member_results) != 4 or len(members) != 4:
        errors.append("Q2 member lineage is incomplete")
    if len(q1_lineage["checkpoint_paths"]) != len(checkpoints):
        errors.append("Q1/Q2 member count mismatch")
    if not errors:
        for index, path in enumerate(checkpoints):
            teacher_path = Path(q1_lineage["checkpoint_paths"][index])
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            teacher = torch.load(teacher_path, map_location="cpu", weights_only=False)
            result = member_results[index]
            member = members[index]
            contract = checkpoint.get("experiment_contract", {})
            checks = {
                "member index": int(result.get("member_index", -1)) == index,
                "member checkpoint hash": result.get("checkpoint_sha256")
                == checkpoint_hashes[index],
                "member teacher hash": result.get("q1_teacher_checkpoint_sha256")
                == q1_lineage["checkpoint_sha256"][index],
                "split": checkpoint.get("split", {}).get("train_scenes")
                == member.get("train_scene_ids")
                and checkpoint.get("split", {}).get("val_scenes")
                == member.get("validation_scene_ids"),
                "normalization": normalization_equal(
                    checkpoint.get("normalization"), teacher.get("normalization")
                ),
                "teacher lineage": checkpoint.get("lineage", {}).get("teacher_sha256")
                == q1_lineage["checkpoint_sha256"][index],
                "D1 lineage": checkpoint.get("lineage", {}).get("d1_sha256")
                == d1_lineage["sha256"],
                "D2 lineage": checkpoint.get("lineage", {}).get("d2_sha256")
                == d2_lineage["sha256"],
                "target": checkpoint.get("target_meta") == TARGET_CONTRACT,
                "inference penalty": checkpoint.get("decision_config", {}).get("action_penalty")
                == 0.0,
                "experiment stage": contract.get("stage") == "q2",
                "experiment target": contract.get("target_contract") == TARGET_CONTRACT,
                "experiment objective": contract.get("objective_contract") == Q2_OBJECTIVE_CONTRACT,
                "experiment selection": contract.get("checkpoint_selection")
                == Q2_CHECKPOINT_SELECTION,
                "experiment firewall": contract.get("data_firewall") == q2_firewall,
            }
            errors.extend(
                f"Q2 seed{index}: {name} mismatch" for name, passed in checks.items() if not passed
            )
    if errors:
        raise RuntimeError("; ".join(errors))
    return {
        "q2_dir": str(q2_dir),
        "experiment_manifest": str(manifest_path.resolve()),
        "experiment_manifest_sha256": sha256(manifest_path),
        "validation": str(validation_path.resolve()),
        "validation_sha256": sha256(validation_path),
        "checkpoint_paths": [str(path.resolve()) for path in checkpoints],
        "checkpoint_sha256": checkpoint_hashes,
        "target_contract": TARGET_CONTRACT,
        "objective_contract": Q2_OBJECTIVE_CONTRACT,
        "checkpoint_selection": Q2_CHECKPOINT_SELECTION,
        "inference_action_penalty": 0.0,
        "d2_lineage": d2_lineage,
        "q1_lineage": q1_lineage,
        "d1_lineage": d1_lineage,
    }


def frozen_protocol_bindings(q2_lineage: dict[str, Any]) -> dict[str, Any]:
    d2_lineage = q2_lineage["d2_lineage"]
    d1_lineage = q2_lineage["d1_lineage"]
    return {
        "scene_ids_sha256": sha256(DEFAULT_IDS),
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "reward_scales_sha256": sha256(REWARD_SCALES),
        "d1_sha256": d1_lineage["sha256"],
        "d2_sha256": d2_lineage["sha256"],
        "q2_manifest_sha256": q2_lineage["experiment_manifest_sha256"],
        "q2_validation_sha256": q2_lineage["validation_sha256"],
        "q2_checkpoint_sha256": q2_lineage["checkpoint_sha256"],
    }


def frozen_implementation_hashes() -> dict[str, str]:
    """Return every implementation hash bound before Q2 Eval358 is read."""

    hashes = {name: sha256(CODE_ROOT / name) for name in FROZEN_IMPLEMENTATION_FILES}
    hashes.update(
        {
            "portable_settings.py": sha256(CODE_ROOT.parent / "settings.py"),
            "portable_navigation.py": sha256(CODE_ROOT.parent / "navigation.py"),
            "portable_cli.py": sha256(CODE_ROOT.parent / "cli.py"),
            "canonical_modeling.py": sha256(Q2B04_SRC / "q2b04" / "modeling.py"),
            "canonical_q_policy.py": sha256(Q2B04_SRC / "q2b04" / "q_policy.py"),
            "canonical_train.py": sha256(Q2B04_SRC / "q2b04" / "train.py"),
        }
    )
    return hashes


def load_frozen_protocol(
    path: Path,
    q2_lineage: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """Require the pre-collection D3/Q3 frozen protocol and exact bindings."""

    path = path.resolve()
    payload = _load_json(path, "frozen D3/Q3 protocol")
    expected_bindings = frozen_protocol_bindings(q2_lineage)
    errors: list[str] = []
    if payload.get("schema") != FROZEN_PROTOCOL_SCHEMA:
        errors.append(f"schema must be {FROZEN_PROTOCOL_SCHEMA}")
    if payload.get("status") != "frozen":
        errors.append("status must be frozen")
    if payload.get("d3_contract") != D3_CONTRACT:
        errors.append("d3_contract does not exactly match capture_d3.D3_CONTRACT")
    if payload.get("implementation_sha256") != frozen_implementation_hashes():
        errors.append("implementation_sha256 differs from the pre-evaluation code freeze")
    for key, expected in expected_bindings.items():
        if payload.get(key) != expected:
            errors.append(f"{key} does not match the frozen input")
    if errors:
        raise RuntimeError(f"invalid frozen D3/Q3 protocol {path}: {'; '.join(errors)}")
    return payload, sha256(path)


def implementation_hashes() -> dict[str, str]:
    return {
        "runner": sha256(Path(__file__).resolve()),
        "common": sha256(CODE_ROOT / "common.py"),
        "capture_d1_helpers": sha256(CODE_ROOT / "capture_d1.py"),
        "capture_d2_lineage": sha256(CODE_ROOT / "capture_d2.py"),
        "train_q1_contract": sha256(CODE_ROOT / "train_q1.py"),
        "train_q2_contract": sha256(CODE_ROOT / "train_q2.py"),
        "state_adapter": sha256(CODE_ROOT / "state_adapter.py"),
        "modeling": sha256(Q2B04_SRC / "q2b04" / "modeling.py"),
        "q_policy": sha256(Q2B04_SRC / "q2b04" / "q_policy.py"),
        "evaluate": sha256(Q2B04_SRC / "q2b04" / "evaluate.py"),
    }


def rollout_q2(
    context: Any,
    x: torch.Tensor,
    start: int,
    time_grid: torch.Tensor,
    q2_policy: Any,
    raw_perplexity: float,
    q_command: str,
    previous: float,
) -> torch.Tensor:
    """Finish a counterfactual branch with deterministic raw Q2 argmax."""

    from coc_cfg_alpasim._vendor.q2b04.modeling import guided_velocity

    output = x.detach()
    shape = (1,) + (1,) * len(context.model.diffusion.x_dims)
    previous_weight = float(previous)
    for index in range(start, NUM_STEPS):
        t = time_grid[index].view(shape)
        dt_scalar = time_grid[index + 1] - time_grid[index]
        dt = dt_scalar.view(shape)
        v_coc, v_prompt = context.velocities(output, t)
        state = make_command_state(
            q_command,
            index,
            NUM_STEPS,
            float(time_grid[index]),
            float(dt_scalar),
            1.0,
            previous_weight,
            output,
            v_coc,
            v_prompt,
        )
        weight = q2_policy.select(raw_perplexity, state)[0]
        output = (
            output + dt.to(v_prompt.dtype) * guided_velocity(v_coc, v_prompt, float(weight))
        ).detach()
        previous_weight = float(weight)
    return output


def capture_scene(
    scene: Any,
    context: Any,
    raw_perplexity: float,
    nav_text: str,
    q_command: str,
    scales: dict[str, float],
    q2_policy: Any,
) -> dict[str, np.ndarray]:
    """Capture all seven same-state terminal counterfactuals for one Scene."""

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
            base_terminal = rollout_q2(
                context,
                base_next,
                step + 1,
                time_grid,
                q2_policy,
                raw_perplexity,
                q_command,
                1.0,
            )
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
                    terminal = rollout_q2(
                        context,
                        next_x,
                        step + 1,
                        time_grid,
                        q2_policy,
                        raw_perplexity,
                        q_command,
                        float(action),
                    )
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

            greedy = q2_policy.select(raw_perplexity, state)[0]
            behavior = choose_behavior(scene.scene_id, q_command, seed, step, greedy)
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
        raise RuntimeError("raw PPL was transformed or changed in D3 replay rows")
    base_rows = np.isclose(arrays["actions"][:, 0], 1.0)
    if not np.array_equal(arrays["advantage"][base_rows], np.zeros(20, dtype=np.float32)):
        raise RuntimeError("D3 w=1 replay rows must have exactly zero advantage")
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


def aggregate(
    ids: list[str],
    pieces: Path,
    output: Path,
    q2_lineage: dict[str, Any],
    frozen_protocol: Path,
    frozen_protocol_sha256: str,
) -> dict[str, Any]:
    collected: dict[str, list[np.ndarray]] = {key: [] for key in ARRAY_KEYS}
    for scene_id in ids:
        with np.load(pieces / f"{scene_id}.npz", allow_pickle=False) as archive:
            for key in ARRAY_KEYS:
                collected[key].append(archive[key])
    merged = {key: np.concatenate(values, axis=0) for key, values in collected.items()}
    expected_rows = len(ids) * len(DIFFUSION_SEEDS) * NUM_STEPS * len(ACTION_VALUES)
    if len(merged["actions"]) != expected_rows:
        raise RuntimeError("D3 aggregate row count mismatch")
    atomic_npz(output, **merged)
    return {
        "schema": REPLAY_SCHEMA,
        "status": "complete",
        "stage": "d3",
        "scenes": len(ids),
        "groups": len(ids) * len(DIFFUSION_SEEDS) * NUM_STEPS,
        "rows": expected_rows,
        "output": str(output.resolve()),
        "pieces_dir": str(pieces.resolve()),
        "sha256": sha256(output),
        "scene_feature": "raw_perplexity",
        "state": "canonical 293-D command-aware state; training selects canonical 37 dims",
        "baseline": BASELINE_DESCRIPTION,
        "continuation": CANDIDATE_DESCRIPTION,
        "behavior": BEHAVIOR_DESCRIPTION,
        "behavior_epsilon": BEHAVIOR_EPSILON,
        "behavior_random_seed": BEHAVIOR_RANDOM_SEED,
        "random_nonbase_probabilities": list(RANDOM_NONBASE_PROBABILITIES),
        "reward": reward_contract(),
        "d3_contract": D3_CONTRACT,
        "data_firewall": DATA_FIREWALL,
        "q2_lineage": q2_lineage,
        "d2_lineage": q2_lineage["d2_lineage"],
        "q1_lineage": q2_lineage["q1_lineage"],
        "d1_lineage": q2_lineage["d1_lineage"],
        "frozen_protocol": str(frozen_protocol.resolve()),
        "frozen_protocol_sha256": frozen_protocol_sha256,
    }


def build_provenance(
    ids: list[str],
    rows: dict[str, dict[str, Any]],
    scales_hash: str,
    protocol_hash: str,
    implementation: dict[str, str],
    q2_lineage: dict[str, Any],
    frozen_protocol_sha256: str,
) -> dict[str, dict[str, Any]]:
    provenance: dict[str, dict[str, Any]] = {}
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
            "frozen_protocol_sha256": frozen_protocol_sha256,
            "implementation_sha256": implementation,
            "q2_manifest_sha256": q2_lineage["experiment_manifest_sha256"],
            "q2_validation_sha256": q2_lineage["validation_sha256"],
            "q2_checkpoint_sha256": q2_lineage["checkpoint_sha256"],
            "q2_target_contract": TARGET_CONTRACT,
            "q2_inference_action_penalty": 0.0,
            "d2_sha256": q2_lineage["d2_lineage"]["sha256"],
            "d1_sha256": q2_lineage["d1_lineage"]["sha256"],
            "raw_perplexity": float(record["perplexity"]),
            "scene_feature": "raw_perplexity",
            "nav_text": row["nav_text"],
            "q_command": row["command"],
            "actions": list(ACTION_VALUES),
            "seeds": list(DIFFUSION_SEEDS),
            "steps": NUM_STEPS,
            "base_weight": 1.0,
            "behavior_epsilon": BEHAVIOR_EPSILON,
            "behavior_random_seed": BEHAVIOR_RANDOM_SEED,
            "random_nonbase_probabilities": list(RANDOM_NONBASE_PROBABILITIES),
            "d3_contract": D3_CONTRACT,
            "data_firewall": DATA_FIREWALL,
        }
        provenance[scene_id] = {"row": row, "record": record, "contract": contract}
    return provenance


def main() -> None:
    args = parse_args()
    protocol = load_protocol()
    rows = protocol_rows(protocol)
    ids = read_ids(args.scene_ids)
    frozen_train_order = read_ids(DEFAULT_IDS)
    frozen_train = set(frozen_train_order)
    if not ids or len(ids) != len(set(ids)) or not set(ids).issubset(frozen_train):
        raise RuntimeError("D3 may use only unique frozen train120 Scene IDs")
    if args.max_scenes is not None:
        if args.max_scenes < 1:
            raise ValueError("--max-scenes must be positive")
        ids = ids[: args.max_scenes]

    output = ensure_jm_path(args.output)
    d1_path = ensure_jm_path(args.d1)
    d2_path = ensure_jm_path(args.d2)
    q2_dir = ensure_jm_path(args.q2_dir)
    frozen_protocol_path = ensure_jm_path(args.frozen_protocol)
    if output.resolve() == DEFAULT_OUTPUT.resolve():
        expected_inputs = (
            ids == frozen_train_order
            and d1_path == DEFAULT_D1.resolve()
            and d2_path == DEFAULT_D2.resolve()
            and q2_dir == DEFAULT_Q2.resolve()
            and frozen_protocol_path == FROZEN_PROTOCOL_PATH.resolve()
        )
        if not expected_inputs:
            raise RuntimeError(
                "the canonical full D3 output requires exact frozen train120 order, "
                "D1/D2/Q2 inputs, and frozen protocol path"
            )

    q2_lineage = load_q2_lineage(q2_dir, d2_path, d1_path)
    _frozen_protocol, frozen_protocol_hash = load_frozen_protocol(frozen_protocol_path, q2_lineage)
    scales = load_reward_scales(REWARD_SCALES)
    scales_hash = sha256(REWARD_SCALES)
    protocol_hash = sha256(PROTOCOL_PATH)
    implementation = implementation_hashes()
    provenance = build_provenance(
        ids,
        rows,
        scales_hash,
        protocol_hash,
        implementation,
        q2_lineage,
        frozen_protocol_hash,
    )

    if args.validate_only:
        payload = {
            "schema": PREFLIGHT_SCHEMA,
            "status": "valid",
            "validated_at": utc_now(),
            "scene_ids": str(args.scene_ids.resolve()),
            "scene_ids_sha256": sha256(args.scene_ids),
            "scenes": len(ids),
            "groups": len(ids) * len(DIFFUSION_SEEDS) * NUM_STEPS,
            "rows": len(ids) * len(DIFFUSION_SEEDS) * NUM_STEPS * len(ACTION_VALUES),
            "output": str(output.resolve()),
            "q2_lineage": q2_lineage,
            "d2_lineage": q2_lineage["d2_lineage"],
            "q1_lineage": q2_lineage["q1_lineage"],
            "d1_lineage": q2_lineage["d1_lineage"],
            "reward_scales_sha256": scales_hash,
            "protocol_sha256": protocol_hash,
            "frozen_protocol": str(frozen_protocol_path),
            "frozen_protocol_sha256": frozen_protocol_hash,
            "implementation_sha256": implementation,
            "d3_contract": D3_CONTRACT,
            "data_firewall": DATA_FIREWALL,
        }
        atomic_json(output.with_suffix(".preflight.json"), payload)
        print(json.dumps(payload, indent=2), flush=True)
        return

    if args.device != DEVICE or args.attention != ATTENTION_IMPLEMENTATION:
        raise ValueError("runtime is locked to cuda:0 with SDPA")
    pieces = output.parent / f"{output.stem}_pieces"
    pieces.mkdir(parents=True, exist_ok=True)
    lock = (output.parent / f".{output.stem}.lock").open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError(f"another D3 capture owns {lock.name}") from error

    pending = [
        scene_id
        for scene_id in ids
        if not piece_valid(pieces / f"{scene_id}.npz", provenance[scene_id]["contract"])
    ]
    started = time.monotonic()
    errors: list[dict[str, str]] = []
    placement = None
    if pending:
        model, processor, helper, placement = load_model(args.device, args.attention)
        from coc_cfg_alpasim._vendor.q2b04.data import load_scene
        from coc_cfg_alpasim._vendor.q2b04.modeling import prepare_forced_coc
        from coc_cfg_alpasim._vendor.q2b04.q_policy import QEnsemblePolicy

        q2_policy = QEnsemblePolicy(
            [Path(path) for path in q2_lineage["checkpoint_paths"]],
            device=args.device,
            action_penalty=0.0,
        )
        for index, scene_id in enumerate(ids, start=1):
            info = provenance[scene_id]
            target = pieces / f"{scene_id}.npz"
            if scene_id not in pending:
                print(f"d3 {index}/{len(ids)} skip {scene_id}", flush=True)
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
                    model,
                    model_input,
                    str(record["coc_text"]).strip(),
                    args.device,
                )
                with torch.inference_mode():
                    arrays = capture_scene(
                        scene,
                        context,
                        float(record["perplexity"]),
                        str(row["nav_text"]),
                        str(row["command"]),
                        scales,
                        q2_policy,
                    )
                metadata = {
                    "schema": PIECE_SCHEMA,
                    "status": "complete",
                    "created_at": utc_now(),
                    "scene_id": scene_id,
                    "stage": "d3",
                    "scene_feature": "raw_perplexity",
                    "raw_perplexity": float(record["perplexity"]),
                    "nav_text": row["nav_text"],
                    "q_command": row["command"],
                    "prompt_audit": prompt_audit,
                    "model_placement": placement,
                    "q2_lineage": q2_lineage,
                    "frozen_protocol": str(frozen_protocol_path),
                    "frozen_protocol_sha256": frozen_protocol_hash,
                    "data_firewall": DATA_FIREWALL,
                    "contract": info["contract"],
                    "elapsed_s": time.monotonic() - scene_started,
                }
                atomic_npz(
                    target,
                    **arrays,
                    metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
                )
                error_path = pieces / f"{scene_id}.error.json"
                if error_path.exists():
                    error_path.unlink()
                print(
                    f"d3 {index}/{len(ids)} complete {scene_id} "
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
                print(f"ERROR d3 {scene_id}: {error!r}", flush=True)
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
                    "stage": "d3",
                    "complete": complete,
                    "requested": len(ids),
                    "remaining": len(ids) - complete,
                    "elapsed_s": elapsed,
                    "eta_s": elapsed / max(complete, 1) * (len(ids) - complete),
                    "frozen_protocol_sha256": frozen_protocol_hash,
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
            {
                "status": "partial",
                "stage": "d3",
                "invalid": invalid,
                "errors": errors,
                "frozen_protocol_sha256": frozen_protocol_hash,
            },
        )
        raise RuntimeError(f"D3 incomplete: invalid={len(invalid)} errors={len(errors)}")

    if placement is None and ids:
        placement = piece_metadata(pieces / f"{ids[0]}.npz")["model_placement"]
    manifest = aggregate(
        ids,
        pieces,
        output,
        q2_lineage,
        frozen_protocol_path,
        frozen_protocol_hash,
    )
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
