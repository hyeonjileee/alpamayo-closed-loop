"""Train Q4 on four separately weighted replay losses, warm-started from Q3."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from .capture_d4 import (
    D4_CONTRACT,
    DEFAULT_D1,
    DEFAULT_D2,
    DEFAULT_Q3,
    FROZEN_PROTOCOL_PATH,
    load_frozen_protocol,
    load_q3_lineage,
)
from .capture_d4 import DATA_FIREWALL as D4_DATA_FIREWALL
from .capture_d4 import DEFAULT_OUTPUT as DEFAULT_D4
from .capture_d4 import REPLAY_SCHEMA as D4_REPLAY_SCHEMA
from .common import (
    EXPERIMENT_ROOT,
    Q2B04_SRC,
    atomic_json,
    ensure_jm_path,
    reward_contract,
    sha256,
    utc_now,
    verify_gpu_contract,
)
from torch import nn
from .train_q1 import ANCHOR_WEIGHT, ENSEMBLE_SEEDS, TARGET_CONTRACT
from .train_q2 import normalization_equal

DEFAULT_D3 = EXPERIMENT_ROOT / "outputs" / "replay" / "d3_q2_anchor0p5_lambda0p01.npz"
DEFAULT_OUTPUT = EXPERIMENT_ROOT / "outputs" / "checkpoints" / "q4_anchor0p5_lambda0p01"
DEFAULT_PREFLIGHT = EXPERIMENT_ROOT / "outputs" / "q4_training_preflight_anchor0p5_lambda0p01.json"
FROZEN_PROTOCOL = FROZEN_PROTOCOL_PATH
Q4_SCHEMA = "nurec_gt_timed_command_q4_ensemble_v1"
D4_VALIDATION_SCHEMA = "nurec_gt_timed_command_coc_cfg_d4_validation_v1"

D4_WEIGHT = 1.0
D3_WEIGHT = 0.4
D2_WEIGHT = 0.16
D1_WEIGHT = 0.064
STAGE_WEIGHTS = {
    "d1": D1_WEIGHT,
    "d2": D2_WEIGHT,
    "d3": D3_WEIGHT,
    "d4": D4_WEIGHT,
}
OBJECTIVE_CONTRACT = {
    "name": "q3_continuation_mc_d4_plus_0p4_d3_plus_0p16_d2_plus_0p064_d1_v1",
    "formula": "L_D4 + 0.4 * L_D3 + 0.16 * L_D2 + 0.064 * L_D1",
    "aggregation": "four independently mean-reduced replay losses; not row-merged",
    "d4_loss_weight": D4_WEIGHT,
    "d3_loss_weight": D3_WEIGHT,
    "d2_loss_weight": D2_WEIGHT,
    "d1_loss_weight": D1_WEIGHT,
    "warm_start": "matching Q3 ensemble member",
    "model_config": "inherited exactly from matching Q3 member",
    "split": "inherited exactly from matching Q3 member",
    "normalization": "inherited unchanged from matching Q3 member",
    "backup": "terminal Monte-Carlo counterfactual; no TD/Bellman backup",
}
CHECKPOINT_SELECTION = {
    "name": "mixed_d4_plus_0p4_d3_plus_0p16_d2_plus_0p064_d1_raw_gt_reward_first_v1",
    "validation_mixing": "D4 + 0.4*D3 + 0.16*D2 + 0.064*D1 group mass",
    "ordered_criteria": [
        "maximize mixed validation chosen_mean_raw_advantage",
        "minimize mixed validation harmful_fraction",
        "minimize mixed validation target_RMSE",
        "minimize mixed validation anchor0p5_departure_fraction",
    ],
    "epoch0_q3_teacher_candidate": True,
    "strict_improvement_only": True,
    "inference_action_penalty": 0.0,
}
EPOCH0_FALLBACK = {
    "candidate": "matching Q3 teacher before any optimizer update",
    "replacement_rule": "replace only when candidate selection tuple is strictly greater",
    "tie_rule": "retain epoch0 teacher",
}
DATA_FIREWALL = {
    "training_scene_source": "frozen train120 only",
    "eval358_used": False,
    "eval288_post_selection_untouched_used": False,
    "reserve438_used": False,
    "post_hoc_fixed_weight_results_used": False,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d1", type=Path, default=DEFAULT_D1)
    parser.add_argument("--d2", type=Path, default=DEFAULT_D2)
    parser.add_argument("--d3", type=Path, default=DEFAULT_D3)
    parser.add_argument("--d4", type=Path, default=DEFAULT_D4)
    parser.add_argument("--q3-dir", type=Path, default=DEFAULT_Q3)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--preflight", type=Path, default=DEFAULT_PREFLIGHT)
    parser.add_argument("--frozen-protocol", type=Path, default=FROZEN_PROTOCOL)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object: {path}")
    return value


def _require_target_contract() -> None:
    expected = {
        "anchor_weight": 0.5,
        "baseline_weight": 1.0,
        "lambda": 0.01,
        "penalty_application": "training_target_once",
        "inference_action_penalty": 0.0,
    }
    if any(TARGET_CONTRACT.get(key) != value for key, value in expected.items()):
        raise RuntimeError("Q4 requires the frozen anchor=0.5/lambda=0.01 target")
    if ANCHOR_WEIGHT != 0.5:
        raise RuntimeError("Q4 action anchor must remain exactly w=0.5")
    if D4_DATA_FIREWALL != DATA_FIREWALL:
        raise RuntimeError("D4 and Q4 train120 data firewalls differ")


def validate_q4_frozen_protocol(
    path: Path,
    q3_lineage: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """Validate the D4 input freeze and the Q4 training contract within it."""

    protocol, protocol_hash = load_frozen_protocol(path, q3_lineage)
    q4 = protocol.get("q4")
    if not isinstance(q4, dict):
        raise TypeError("frozen D4/Q4 protocol has no q4 contract")
    checks = {
        "objective": q4.get("objective_contract") == OBJECTIVE_CONTRACT,
        "target": q4.get("target_contract") == TARGET_CONTRACT,
        "selection": q4.get("checkpoint_selection") == CHECKPOINT_SELECTION,
        "epoch0": q4.get("epoch0_fallback") == EPOCH0_FALLBACK,
        "firewall": q4.get("data_firewall") == DATA_FIREWALL,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"frozen Q4 protocol mismatch: {failed}")
    return protocol, protocol_hash


def validate_d4_replay(
    path: Path,
    d1: Path,
    d2: Path,
    d3: Path,
    q3_lineage: dict[str, Any],
    frozen_protocol: Path,
) -> dict[str, Any]:
    """Require the exact validated D4 replay and its Q3 ancestry."""

    manifest_path = path.with_suffix(".manifest.json")
    validation_path = path.with_suffix(".validation.json")
    manifest = _json(manifest_path)
    validation = _json(validation_path)
    _protocol, frozen_hash = validate_q4_frozen_protocol(frozen_protocol, q3_lineage)
    d3_lineage = q3_lineage.get("d3_lineage", {})
    q2_lineage = q3_lineage.get("q2_lineage", {})
    d2_lineage = q3_lineage.get("d2_lineage", {})
    q1_lineage = q3_lineage.get("q1_lineage", {})
    d1_lineage = q3_lineage.get("d1_lineage", {})
    checks = {
        "manifest schema": manifest.get("schema") == D4_REPLAY_SCHEMA,
        "manifest status": manifest.get("status") == "complete",
        "manifest stage": manifest.get("stage") == "d4",
        "manifest scenes": int(manifest.get("scenes", -1)) == 120,
        "manifest groups": int(manifest.get("groups", -1)) == 2400,
        "manifest rows": int(manifest.get("rows", -1)) == 16800,
        "replay hash": manifest.get("sha256") == sha256(path),
        "D1 hash": d1_lineage.get("sha256") == sha256(d1),
        "D2 hash": d2_lineage.get("sha256") == sha256(d2),
        "D3 hash": d3_lineage.get("sha256") == sha256(d3),
        "Q3 lineage": manifest.get("q3_lineage") == q3_lineage,
        "D3 lineage": manifest.get("d3_lineage") == d3_lineage,
        "Q2 lineage": manifest.get("q2_lineage") == q2_lineage,
        "D2 lineage": manifest.get("d2_lineage") == d2_lineage,
        "Q1 lineage": manifest.get("q1_lineage") == q1_lineage,
        "D1 lineage": manifest.get("d1_lineage") == d1_lineage,
        "D4 contract": manifest.get("d4_contract") == D4_CONTRACT,
        "manifest firewall": manifest.get("data_firewall") == DATA_FIREWALL,
        "frozen hash": manifest.get("frozen_protocol_sha256") == frozen_hash,
        "validation schema": validation.get("schema") == D4_VALIDATION_SCHEMA,
        "validation status": validation.get("status") == "valid",
        "validation errors": validation.get("errors") == [],
        "validation replay hash": validation.get("replay_sha256") == sha256(path),
        "validation manifest hash": validation.get("manifest_sha256") == sha256(manifest_path),
        "validation Q3 lineage": validation.get("q3_lineage") == q3_lineage,
        "validation D3 lineage": validation.get("d3_lineage") == d3_lineage,
        "validation Q2 lineage": validation.get("q2_lineage") == q2_lineage,
        "validation D2 lineage": validation.get("d2_lineage") == d2_lineage,
        "validation Q1 lineage": validation.get("q1_lineage") == q1_lineage,
        "validation D1 lineage": validation.get("d1_lineage") == d1_lineage,
        "validation frozen hash": validation.get("frozen_protocol_sha256") == frozen_hash,
        "validation D4 contract": validation.get("d4_contract") == D4_CONTRACT,
        "validation firewall": validation.get("data_firewall") == DATA_FIREWALL,
        "validation scenes": int(validation.get("scenes", -1)) == 120,
        "validation groups": int(validation.get("groups", -1)) == 2400,
        "validation rows": int(validation.get("rows", -1)) == 16800,
        "validation behavior chain": validation.get("deterministic_behavior_chain_verified")
        is True,
        "validation aggregate": validation.get("piece_aggregate_bit_exact") is True,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"validated D4 replay contract mismatch: {failed}")
    return {
        "manifest": manifest,
        "validation": validation,
        "manifest_path": manifest_path,
        "validation_path": validation_path,
        "frozen_protocol_sha256": frozen_hash,
    }


def decision_eval(
    training: Any,
    model: nn.Module,
    replay: dict[str, Any],
    groups: list[np.ndarray],
) -> dict[str, float]:
    prediction = training._predict_all(model, replay)
    result = training._decision_eval(prediction, replay, groups)
    actions = replay["action"][:, 0]
    result["anchor_departure_groups"] = float(
        sum(
            not np.isclose(
                actions[int(group[int(np.argmax(prediction[group]))])],
                ANCHOR_WEIGHT,
            )
            for group in groups
        )
    )
    return result


def mixed_decision(stages: dict[str, dict[str, float]]) -> dict[str, float]:
    mass = sum(STAGE_WEIGHTS[name] * stages[name]["groups"] for name in STAGE_WEIGHTS)

    def weighted_count(key: str) -> float:
        return float(sum(STAGE_WEIGHTS[name] * stages[name][key] for name in STAGE_WEIGHTS))

    advantage_total = sum(
        STAGE_WEIGHTS[name] * stages[name]["groups"] * stages[name]["chosen_mean_advantage"]
        for name in STAGE_WEIGHTS
    )
    return {
        "groups": float(mass),
        "chosen_mean_advantage": float(advantage_total / mass),
        "harmful_groups": weighted_count("harmful_groups"),
        "anchor_departure_groups": weighted_count("anchor_departure_groups"),
    }


def mixed_rmse(stages: dict[str, dict[str, Any]]) -> float:
    mass = sum(
        STAGE_WEIGHTS[name] * float(stages[name]["val_decision"]["groups"])
        for name in STAGE_WEIGHTS
    )
    numerator = sum(
        STAGE_WEIGHTS[name]
        * float(stages[name]["val_decision"]["groups"])
        * float(stages[name]["val_rmse"]) ** 2
        for name in STAGE_WEIGHTS
    )
    return float(np.sqrt(numerator / mass))


def selection_key(decision: dict[str, float], rmse: float) -> tuple[float, float, float, float]:
    mass = max(float(decision["groups"]), 1.0)
    return (
        float(decision["chosen_mean_advantage"]),
        -float(decision["harmful_groups"]) / mass,
        -(rmse if np.isfinite(rmse) else 1e9),
        -float(decision["anchor_departure_groups"]) / mass,
    )


def stage_eval(
    training: Any,
    model: nn.Module,
    replay: dict[str, Any],
    train_groups: list[np.ndarray],
    validation_groups: list[np.ndarray],
) -> dict[str, Any]:
    evaluated = training._evaluate(model, replay, train_groups, validation_groups)
    evaluated["val_decision"] = decision_eval(training, model, replay, validation_groups)
    return evaluated


def train_member(
    training: Any,
    paths: tuple[Path, Path, Path, Path],
    teacher_path: Path,
    output: Path,
    seed: int,
    epochs: int,
    device: str,
    contracts: dict[str, Any],
) -> dict[str, Any]:
    """Train one member with independent stage means and a strict epoch-0 fallback."""

    replays = [training._load_replay(path) for path in paths]
    teacher = torch.load(teacher_path, map_location="cpu", weights_only=False)
    model_config = deepcopy(teacher["model_config"])
    normalization = deepcopy(teacher["normalization"])
    split = deepcopy(teacher["split"])
    target_device = torch.device(device)
    model = training.QNet(**model_config).to(target_device)
    model.load_state_dict(teacher["model_state"], strict=True)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    train_scenes = set(split["train_scenes"])
    validation_scenes = set(split["val_scenes"])
    train_groups: list[list[np.ndarray]] = []
    validation_groups: list[list[np.ndarray]] = []
    for replay in replays:
        training._tensorize(replay, normalization, target_device)
        replay["normalization"] = normalization
        train_groups.append(
            [group for group in replay["groups"] if replay["scene_ids"][group[0]] in train_scenes]
        )
        validation_groups.append(
            [
                group
                for group in replay["groups"]
                if replay["scene_ids"][group[0]] in validation_scenes
            ]
        )
    if {len(value) for value in train_groups} != {1800}:
        raise RuntimeError("D1/D2/D3/D4 train group counts must all equal 1800")
    if {len(value) for value in validation_groups} != {600}:
        raise RuntimeError("D1/D2/D3/D4 validation group counts must all equal 600")

    def evaluate(epoch: int, loss: float | None) -> tuple[tuple[float, ...], dict[str, Any]]:
        evaluated = {
            name: stage_eval(training, model, replay, train, validation)
            for name, replay, train, validation in zip(
                STAGE_WEIGHTS,
                replays,
                train_groups,
                validation_groups,
                strict=True,
            )
        }
        decision = mixed_decision(
            {name: value["val_decision"] for name, value in evaluated.items()}
        )
        rmse = mixed_rmse(evaluated)
        row = {
            "epoch": epoch,
            "loss": loss,
            "mixed_val_rmse": rmse,
            "mixed_val_decision": decision,
            "stages": evaluated,
        }
        return selection_key(decision, rmse), row

    best_key, initial = evaluate(0, None)
    best_epoch = 0
    best_state = deepcopy(model.state_dict())
    history = [initial]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00045, weight_decay=0.0005)
    rng = np.random.default_rng(seed)
    for epoch in range(1, epochs + 1):
        orders = [rng.permutation(len(groups)) for groups in train_groups]
        losses: list[float] = []
        model.train()
        for start in range(0, len(orders[0]), 64):
            stage_losses = [
                training._batch_loss(
                    model,
                    replay,
                    [groups[index] for index in order[start : start + 64]],
                )
                for replay, groups, order in zip(replays, train_groups, orders, strict=True)
            ]
            loss = sum(
                STAGE_WEIGHTS[name] * stage_losses[index]
                for index, name in enumerate(STAGE_WEIGHTS)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.item()))
        key, row = evaluate(epoch, float(np.mean(losses)))
        history.append(row)
        if key > best_key:
            best_key = key
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state, strict=True)
    checkpoint = {
        "model_state": model.state_dict(),
        "model_config": model_config,
        "normalization": normalization,
        "split": split,
        "target_meta": TARGET_CONTRACT,
        "train_config": {
            "epochs": epochs,
            "objective": OBJECTIVE_CONTRACT["formula"],
            "aggregation": OBJECTIVE_CONTRACT["aggregation"],
            "group_batch_size_per_replay": 64,
            "lr": 0.00045,
            "weight_decay": 0.0005,
            "seed": seed,
        },
        "decision_config": {
            "action_penalty": 0.0,
            "anchor_weight": ANCHOR_WEIGHT,
        },
        "lineage": contracts,
        "experiment_contract": {
            "schema": Q4_SCHEMA,
            "stage": "q4",
            "target_contract": TARGET_CONTRACT,
            "objective_contract": OBJECTIVE_CONTRACT,
            "checkpoint_selection": CHECKPOINT_SELECTION,
            "epoch0_fallback": EPOCH0_FALLBACK,
            "model_config": "inherited exactly from matching Q3 member",
            "normalization": "inherited unchanged from matching Q3 member",
            "inference_action_penalty": 0.0,
            **contracts,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".pt.tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(output)
    summary = {
        "checkpoint": str(output.resolve()),
        "seed": seed,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_key": list(best_key),
        "epoch0_q3_teacher_candidate": True,
        "history": history,
    }
    atomic_json(output.with_name(f"{output.stem}_train_summary.json"), summary)
    return summary


def ordered_scenes(replay: dict[str, Any]) -> list[str]:
    return list(dict.fromkeys(str(value) for value in replay["scene_ids"]))


def main() -> None:
    args = parse_args()
    if not args.validate_only:
        from .common import guard_new_training

        guard_new_training(args.output)
    if args.epochs != 180:
        raise RuntimeError("Q4 contract requires exactly 180 epochs")
    _require_target_contract()
    d1, d2, d3, d4, q3_dir = map(ensure_jm_path, (args.d1, args.d2, args.d3, args.d4, args.q3_dir))
    output, preflight, frozen_path = map(
        ensure_jm_path, (args.output, args.preflight, args.frozen_protocol)
    )
    q3_lineage = load_q3_lineage(q3_dir, d3, d2, d1)
    if q3_lineage.get("d3_lineage", {}).get("sha256") != sha256(d3):
        raise RuntimeError("Q3 teacher is not bound to the selected D3 replay")
    q3_manifest = _json(Path(q3_lineage["experiment_manifest"]))
    member_split = q3_manifest.get("member_split")
    if not isinstance(member_split, dict) or len(member_split.get("members", [])) != 4:
        raise RuntimeError("Q3 member split contract is incomplete")
    _frozen, frozen_hash = validate_q4_frozen_protocol(frozen_path, q3_lineage)
    d4_contract = validate_d4_replay(d4, d1, d2, d3, q3_lineage, frozen_path)

    import coc_cfg_alpasim._vendor.q2b04.train as training
    from .train_q1 import regularized_target

    training.regularized_target = regularized_target
    replay_paths = (d1, d2, d3, d4)
    loaded = [training._load_replay(path) for path in replay_paths]
    scene_orders = [ordered_scenes(replay) for replay in loaded]
    if not all(order == scene_orders[0] for order in scene_orders[1:]):
        raise RuntimeError("D1/D2/D3/D4 Scene order differs")
    if len(scene_orders[0]) != 120:
        raise RuntimeError("Q4 requires exactly the frozen train120 Scene set")

    preflight_value = {
        "schema": "nurec_gt_timed_command_q4_training_preflight_v1",
        "status": "valid",
        "validated_at": utc_now(),
        "d1_sha256": sha256(d1),
        "d2_sha256": sha256(d2),
        "d3_sha256": sha256(d3),
        "d4_sha256": sha256(d4),
        "d4_manifest_sha256": sha256(d4_contract["manifest_path"]),
        "d4_validation_sha256": sha256(d4_contract["validation_path"]),
        "q3_manifest_sha256": q3_lineage["experiment_manifest_sha256"],
        "q3_validation_sha256": q3_lineage["validation_sha256"],
        "q3_checkpoint_sha256": q3_lineage["checkpoint_sha256"],
        "frozen_protocol_sha256": frozen_hash,
        "target_contract": TARGET_CONTRACT,
        "objective_contract": OBJECTIVE_CONTRACT,
        "checkpoint_selection": CHECKPOINT_SELECTION,
        "epoch0_fallback": EPOCH0_FALLBACK,
        "member_split": member_split,
        "data_firewall": DATA_FIREWALL,
    }
    atomic_json(preflight, preflight_value)
    if args.validate_only:
        print(json.dumps(preflight_value, indent=2), flush=True)
        return
    if args.device != "cuda:0":
        raise RuntimeError("Q4 training device is locked to cuda:0")
    gpu_contract = verify_gpu_contract()

    output.mkdir(parents=True, exist_ok=True)
    implementation = {
        "runner": sha256(Path(__file__).resolve()),
        "canonical_train": sha256(Q2B04_SRC / "q2b04" / "train.py"),
        "canonical_q_policy": sha256(Q2B04_SRC / "q2b04" / "q_policy.py"),
    }
    base = {
        "schema": Q4_SCHEMA,
        "status": "running",
        "stage": "q4",
        "started_at": utc_now(),
        "epochs": 180,
        "members": 4,
        "d1_path": str(d1),
        "d1_sha256": sha256(d1),
        "d2_path": str(d2),
        "d2_sha256": sha256(d2),
        "d3_path": str(d3),
        "d3_sha256": sha256(d3),
        "d4_path": str(d4),
        "d4_sha256": sha256(d4),
        "d4_manifest_sha256": sha256(d4_contract["manifest_path"]),
        "d4_validation_sha256": sha256(d4_contract["validation_path"]),
        "q3_dir": str(q3_dir),
        "q3_manifest_sha256": q3_lineage["experiment_manifest_sha256"],
        "q3_validation_sha256": q3_lineage["validation_sha256"],
        "q3_checkpoint_sha256": q3_lineage["checkpoint_sha256"],
        "q2_manifest_sha256": q3_lineage["q2_lineage"]["experiment_manifest_sha256"],
        "q2_validation_sha256": q3_lineage["q2_lineage"]["validation_sha256"],
        "q2_checkpoint_sha256": q3_lineage["q2_lineage"]["checkpoint_sha256"],
        "q1_manifest_sha256": q3_lineage["q1_lineage"]["experiment_manifest_sha256"],
        "q1_validation_sha256": q3_lineage["q1_lineage"]["validation_sha256"],
        "q1_checkpoint_sha256": q3_lineage["q1_lineage"]["checkpoint_sha256"],
        "frozen_protocol_path": str(frozen_path),
        "frozen_protocol_sha256": frozen_hash,
        "reward": reward_contract(),
        "target_contract": TARGET_CONTRACT,
        "objective_contract": OBJECTIVE_CONTRACT,
        "checkpoint_selection": CHECKPOINT_SELECTION,
        "epoch0_fallback": EPOCH0_FALLBACK,
        "member_split": member_split,
        "model_config": "inherited exactly from matching Q3 member",
        "normalization": "inherited unchanged from matching Q3 member",
        "inference": {"action_penalty": 0.0, "anchor_weight_metadata": 0.5},
        "data_firewall": deepcopy(DATA_FIREWALL),
        "implementation_sha256": implementation,
        "gpu_contract": gpu_contract,
        "preflight_path": str(preflight),
        "preflight_sha256": sha256(preflight),
    }
    atomic_json(output / "experiment_manifest.json", base)

    summaries: list[dict[str, Any]] = []
    teacher_paths = [Path(path) for path in q3_lineage["checkpoint_paths"]]
    common_lineage = {
        "d1_sha256": sha256(d1),
        "d2_sha256": sha256(d2),
        "d3_sha256": sha256(d3),
        "d4_sha256": sha256(d4),
        "d4_manifest_sha256": sha256(d4_contract["manifest_path"]),
        "d4_validation_sha256": sha256(d4_contract["validation_path"]),
        "q1_manifest_sha256": base["q1_manifest_sha256"],
        "q1_validation_sha256": base["q1_validation_sha256"],
        "q1_checkpoint_sha256": base["q1_checkpoint_sha256"],
        "q2_manifest_sha256": base["q2_manifest_sha256"],
        "q2_validation_sha256": base["q2_validation_sha256"],
        "q2_checkpoint_sha256": base["q2_checkpoint_sha256"],
        "q3_manifest_sha256": base["q3_manifest_sha256"],
        "q3_validation_sha256": base["q3_validation_sha256"],
        "frozen_protocol_sha256": frozen_hash,
        "data_firewall": deepcopy(DATA_FIREWALL),
    }
    for index, seed in enumerate(ENSEMBLE_SEEDS):
        teacher = teacher_paths[index]
        lineage = {
            **common_lineage,
            "q3_teacher_checkpoint_sha256": sha256(teacher),
        }
        summaries.append(
            train_member(
                training,
                replay_paths,
                teacher,
                output / f"seed{index}.pt",
                seed,
                180,
                args.device,
                lineage,
            )
        )

    paths = [output / f"seed{index}.pt" for index in range(4)]
    for index, path in enumerate(paths):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        teacher = torch.load(teacher_paths[index], map_location="cpu", weights_only=False)
        if not (
            checkpoint["model_config"] == teacher["model_config"]
            and checkpoint["split"] == teacher["split"]
            and normalization_equal(checkpoint["normalization"], teacher["normalization"])
        ):
            raise RuntimeError(
                f"Q4 member {index} did not exactly inherit Q3 model/split/normalization"
            )

    complete = {
        **base,
        "status": "complete",
        "completed_at": utc_now(),
        "checkpoint_paths": [str(path.resolve()) for path in paths],
        "checkpoint_sha256": [sha256(path) for path in paths],
        "member_results": [
            {
                "member_index": index,
                "seed": ENSEMBLE_SEEDS[index],
                "checkpoint": str(path.resolve()),
                "checkpoint_sha256": sha256(path),
                "q3_teacher_checkpoint_sha256": sha256(teacher_paths[index]),
                "best_epoch": summaries[index]["best_epoch"],
                "best_key": summaries[index]["best_key"],
                "epoch0_teacher_was_candidate": True,
                "model_config_inherited_exactly": True,
                "normalization_inherited_exactly": True,
                "split_inherited_exactly": True,
            }
            for index, path in enumerate(paths)
        ],
        "upstream_summaries": summaries,
    }
    atomic_json(output / "experiment_manifest.json", complete)
    print(
        json.dumps(
            {key: value for key, value in complete.items() if key != "upstream_summaries"},
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
