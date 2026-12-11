"""Train Q3 on D3 + 0.4 D2 + 0.16 D1, warm-started from Q2."""

from __future__ import annotations

import argparse
import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from .capture_d3 import frozen_implementation_hashes
from .common import (
    EXPECTED_GPU_UUID,
    EXPERIMENT_ROOT,
    Q2B04_SRC,
    atomic_json,
    ensure_jm_path,
    reward_contract,
    sha256,
    utc_now,
)
from torch import nn
from .train_q1 import ANCHOR_WEIGHT, DEFAULT_D1, ENSEMBLE_SEEDS, TARGET_CONTRACT
from .train_q2 import DEFAULT_D2, normalization_equal
from .train_q2 import DEFAULT_OUTPUT as DEFAULT_Q2

DEFAULT_D3 = EXPERIMENT_ROOT / "outputs" / "replay" / "d3_q2_anchor0p5_lambda0p01.npz"
DEFAULT_OUTPUT = EXPERIMENT_ROOT / "outputs" / "checkpoints" / "q3_anchor0p5_lambda0p01"
DEFAULT_PREFLIGHT = EXPERIMENT_ROOT / "outputs" / "q3_training_preflight_anchor0p5_lambda0p01.json"
FROZEN_PROTOCOL = EXPERIMENT_ROOT / "outputs" / "d3_q3_protocol_frozen.json"
FROZEN_PROTOCOL_SCHEMA = "nurec_gt_timed_command_d3_q3_protocol_frozen_v1"
Q3_SCHEMA = "nurec_gt_timed_command_q3_ensemble_v1"
D3_WEIGHT, D2_WEIGHT, D1_WEIGHT = 1.0, 0.4, 0.16
OBJECTIVE_CONTRACT = {
    "name": "q2_continuation_mc_d3_plus_0p4_d2_plus_0p16_d1_v1",
    "formula": "L_D3 + 0.4 * L_D2 + 0.16 * L_D1",
    "d3_loss_weight": D3_WEIGHT,
    "d2_loss_weight": D2_WEIGHT,
    "d1_loss_weight": D1_WEIGHT,
    "warm_start": "matching Q2 ensemble member",
    "split": "inherited exactly from matching Q2 member",
    "normalization": "inherited unchanged from matching Q2 member",
    "backup": "terminal Monte-Carlo counterfactual; no TD/Bellman backup",
}
CHECKPOINT_SELECTION = {
    "name": "mixed_d3_plus_0p4_d2_plus_0p16_d1_raw_gt_reward_first_v1",
    "validation_mixing": "D3 + 0.4*D2 + 0.16*D1 group mass",
    "ordered_criteria": [
        "maximize mixed validation chosen_mean_raw_advantage",
        "minimize mixed validation harmful_fraction",
        "minimize mixed validation target_RMSE",
        "minimize mixed validation anchor0p5_departure_fraction",
    ],
    "epoch0_q2_teacher_candidate": True,
    "strict_improvement_only": True,
    "inference_action_penalty": 0.0,
}
EPOCH0_FALLBACK = {
    "candidate": "matching Q2 teacher before any optimizer update",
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
    parser.add_argument("--q2-dir", type=Path, default=DEFAULT_Q2)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--preflight", type=Path, default=DEFAULT_PREFLIGHT)
    parser.add_argument("--frozen-protocol", type=Path, default=FROZEN_PROTOCOL)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _frozen_value(protocol: dict[str, Any], key: str) -> Any:
    q3 = protocol.get("q3", protocol)
    return q3.get(key)


def validate_frozen_protocol(
    path: Path, expected_bindings: dict[str, Any] | None = None
) -> dict[str, Any]:
    if not path.is_file():
        raise RuntimeError(f"required frozen D3/Q3 protocol is missing: {path}")
    protocol = _json(path)
    checks = {
        "schema": protocol.get("schema") == FROZEN_PROTOCOL_SCHEMA,
        "status": protocol.get("status") == "frozen",
        "objective_contract": _frozen_value(protocol, "objective_contract") == OBJECTIVE_CONTRACT,
        "target_contract": _frozen_value(protocol, "target_contract") == TARGET_CONTRACT,
        "checkpoint_selection": _frozen_value(protocol, "checkpoint_selection")
        == CHECKPOINT_SELECTION,
        "epoch0_fallback": _frozen_value(protocol, "epoch0_fallback") == EPOCH0_FALLBACK,
        "data_firewall": _frozen_value(protocol, "data_firewall") == DATA_FIREWALL,
        "implementation_sha256": protocol.get("implementation_sha256")
        == frozen_implementation_hashes(),
    }
    if expected_bindings:
        checks.update(
            {
                f"binding:{key}": protocol.get(key) == value
                for key, value in expected_bindings.items()
            }
        )
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"frozen Q3 protocol mismatch: {failed}")
    return protocol


def load_q2(q2_dir: Path, d1: Path, d2: Path) -> dict[str, Any]:
    manifest_path, validation_path = q2_dir / "experiment_manifest.json", q2_dir / "validation.json"
    manifest, validation = _json(manifest_path), _json(validation_path)
    checkpoints = [q2_dir / f"seed{i}.pt" for i in range(4)]
    if not all(path.is_file() for path in checkpoints):
        raise RuntimeError("Q2 must contain exactly seed0.pt through seed3.pt")
    extras = set(q2_dir.glob("seed*.pt")) - set(checkpoints)
    valid = (
        not extras
        and manifest.get("schema") == "nurec_gt_timed_command_q2_ensemble_v1"
        and manifest.get("status") == "complete"
        and validation.get("status") == "valid"
        and validation.get("manifest_sha256") == sha256(manifest_path)
        and manifest.get("d1_sha256") == sha256(d1)
        and manifest.get("d2_sha256") == sha256(d2)
        and manifest.get("checkpoint_sha256") == [sha256(path) for path in checkpoints]
        and manifest.get("target_contract") == TARGET_CONTRACT
        and manifest.get("inference", {}).get("action_penalty") == 0.0
    )
    if not valid:
        raise RuntimeError("validated Q2 teacher lineage mismatch")
    members = manifest.get("member_results", [])
    splits = manifest.get("member_split", {}).get("members", [])
    if len(members) != 4 or len(splits) != 4:
        raise RuntimeError("Q2 member records/splits are incomplete")
    for index, path in enumerate(checkpoints):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if not (
            members[index].get("member_index") == index
            and members[index].get("seed") == ENSEMBLE_SEEDS[index]
            and members[index].get("checkpoint") == str(path.resolve())
            and members[index].get("checkpoint_sha256") == sha256(path)
            and checkpoint.get("split", {}).get("train_scenes")
            == splits[index].get("train_scene_ids")
            and checkpoint.get("split", {}).get("val_scenes")
            == splits[index].get("validation_scene_ids")
            and checkpoint.get("target_meta") == TARGET_CONTRACT
            and checkpoint.get("decision_config", {}).get("action_penalty") == 0.0
        ):
            raise RuntimeError(f"Q2 member {index} split/lineage contract mismatch")
    return {
        "manifest": manifest,
        "manifest_path": manifest_path,
        "validation_path": validation_path,
        "checkpoints": checkpoints,
    }


def validate_replay(
    path: Path, stage: str, d1: Path, d2: Path, q2: dict[str, Any]
) -> dict[str, Any]:
    manifest_path, validation_path = (
        path.with_suffix(".manifest.json"),
        path.with_suffix(".validation.json"),
    )
    manifest, validation = _json(manifest_path), _json(validation_path)
    if not (
        manifest.get("status") == "complete"
        and manifest.get("stage") == stage
        and manifest.get("sha256") == sha256(path)
        and validation.get("status") == "valid"
        and validation.get("replay_sha256") == sha256(path)
        and validation.get("manifest_sha256") == sha256(manifest_path)
    ):
        raise RuntimeError(f"validated {stage.upper()} replay contract mismatch")
    if stage == "d3":
        q2_lineage = manifest.get("q2_lineage", {})
        d2_lineage = manifest.get("d2_lineage", {})
        d1_lineage = manifest.get("d1_lineage", {})
        checks = {
            "D1": d1_lineage.get("sha256") == sha256(d1),
            "D2": d2_lineage.get("sha256") == sha256(d2),
            "Q2 manifest": q2_lineage.get("experiment_manifest_sha256")
            == sha256(q2["manifest_path"]),
            "Q2 validation": q2_lineage.get("validation_sha256") == sha256(q2["validation_path"]),
            "Q2 checkpoints": q2_lineage.get("checkpoint_sha256")
            == [sha256(p) for p in q2["checkpoints"]],
            "Q1 manifest": q2_lineage.get("q1_lineage", {}).get("experiment_manifest_sha256")
            == q2["manifest"].get("q1_manifest_sha256"),
            "Q1 validation": q2_lineage.get("q1_lineage", {}).get("validation_sha256")
            == q2["manifest"].get("q1_validation_sha256"),
            "Q1 checkpoints": q2_lineage.get("q1_lineage", {}).get("checkpoint_sha256")
            == q2["manifest"].get("q1_checkpoint_sha256"),
            "firewall": manifest.get("data_firewall", {}).get("eval358_used") is False
            and manifest.get("data_firewall", {}).get("eval288_post_selection_untouched_used")
            is False
            and manifest.get("data_firewall", {}).get("reserve438_used") is False
            and manifest.get("data_firewall", {}).get("post_hoc_fixed_weight_results_used")
            is False,
        }
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            raise RuntimeError(f"D3 Q2/Q1/D2/D1 lineage or firewall mismatch: {failed}")
    return {
        "manifest": manifest,
        "validation": validation,
        "manifest_path": manifest_path,
        "validation_path": validation_path,
    }


def decision_eval(
    training: Any, model: nn.Module, replay: dict[str, Any], groups: list[np.ndarray]
) -> dict[str, float]:
    prediction = training._predict_all(model, replay)
    result = training._decision_eval(prediction, replay, groups)
    actions = replay["action"][:, 0]
    result["anchor_departure_groups"] = float(
        sum(
            not np.isclose(actions[int(group[int(np.argmax(prediction[group]))])], ANCHOR_WEIGHT)
            for group in groups
        )
    )
    return result


def mixed(d3: dict[str, float], d2: dict[str, float], d1: dict[str, float]) -> dict[str, float]:
    mass = d3["groups"] + D2_WEIGHT * d2["groups"] + D1_WEIGHT * d1["groups"]

    def count_total(key: str) -> float:
        return float(d3[key] + D2_WEIGHT * d2[key] + D1_WEIGHT * d1[key])

    advantage_total = (
        d3["groups"] * d3["chosen_mean_advantage"]
        + D2_WEIGHT * d2["groups"] * d2["chosen_mean_advantage"]
        + D1_WEIGHT * d1["groups"] * d1["chosen_mean_advantage"]
    )
    return {
        "groups": float(mass),
        "chosen_mean_advantage": float(advantage_total / mass),
        "harmful_groups": count_total("harmful_groups"),
        "anchor_departure_groups": count_total("anchor_departure_groups"),
    }


def selection_key(value: dict[str, float], rmse: float) -> tuple[float, float, float, float]:
    mass = max(value["groups"], 1.0)
    return (
        value["chosen_mean_advantage"],
        -value["harmful_groups"] / mass,
        -(rmse if np.isfinite(rmse) else 1e9),
        -value["anchor_departure_groups"] / mass,
    )


def _stage_eval(
    training: Any,
    model: nn.Module,
    replay: dict[str, Any],
    train: list[np.ndarray],
    val: list[np.ndarray],
) -> dict[str, Any]:
    evaluated = training._evaluate(model, replay, train, val)
    evaluated["val_decision"] = decision_eval(training, model, replay, val)
    return evaluated


def train_member(
    training: Any,
    paths: tuple[Path, Path, Path],
    teacher_path: Path,
    output: Path,
    seed: int,
    epochs: int,
    device: str,
    contracts: dict[str, Any],
) -> dict[str, Any]:
    replays = [training._load_replay(path) for path in paths]
    teacher = torch.load(teacher_path, map_location="cpu", weights_only=False)
    model = training.QNet(**teacher["model_config"]).to(torch.device(device))
    model.load_state_dict(teacher["model_state"], strict=True)
    normalization = teacher["normalization"]
    train_scenes, val_scenes = (
        set(teacher["split"]["train_scenes"]),
        set(teacher["split"]["val_scenes"]),
    )
    train_groups, val_groups = [], []
    for replay in replays:
        training._tensorize(replay, normalization, torch.device(device))
        replay["normalization"] = normalization
        train_groups.append(
            [g for g in replay["groups"] if replay["scene_ids"][g[0]] in train_scenes]
        )
        val_groups.append([g for g in replay["groups"] if replay["scene_ids"][g[0]] in val_scenes])
    if (
        len({len(value) for value in train_groups}) != 1
        or len({len(value) for value in val_groups}) != 1
    ):
        raise RuntimeError("D1/D2/D3 inherited split group counts differ")

    def evaluate(epoch: int, loss: float | None) -> tuple[tuple[float, ...], dict[str, Any]]:
        ev = [
            _stage_eval(training, model, r, tr, va)
            for r, tr, va in zip(replays, train_groups, val_groups, strict=True)
        ]
        d1e, d2e, d3e = ev
        decision = mixed(d3e["val_decision"], d2e["val_decision"], d1e["val_decision"])
        rmse = float(
            np.sqrt(
                (
                    d3e["val_rmse"] ** 2
                    + D2_WEIGHT * d2e["val_rmse"] ** 2
                    + D1_WEIGHT * d1e["val_rmse"] ** 2
                )
                / (1 + D2_WEIGHT + D1_WEIGHT)
            )
        )
        row = {
            "epoch": epoch,
            "loss": loss,
            "mixed_val_rmse": rmse,
            "mixed_val_decision": decision,
            "d1": d1e,
            "d2": d2e,
            "d3": d3e,
        }
        return selection_key(decision, rmse), row

    best_key, initial = evaluate(0, None)
    best_epoch, best_state, history = 0, deepcopy(model.state_dict()), [initial]
    optimizer, rng = (
        torch.optim.AdamW(model.parameters(), lr=0.00045, weight_decay=0.0005),
        np.random.default_rng(seed),
    )
    for epoch in range(1, epochs + 1):
        orders = [rng.permutation(len(groups)) for groups in train_groups]
        losses = []
        model.train()
        for start in range(0, len(orders[0]), 64):
            losses_at_stage = [
                training._batch_loss(model, replay, [groups[i] for i in order[start : start + 64]])
                for replay, groups, order in zip(replays, train_groups, orders, strict=True)
            ]
            loss = (
                losses_at_stage[2] + D2_WEIGHT * losses_at_stage[1] + D1_WEIGHT * losses_at_stage[0]
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.item()))
        key, row = evaluate(epoch, float(np.mean(losses)))
        history.append(row)
        if key > best_key:  # Deliberately strict: ties preserve the epoch-0 Q2 teacher.
            best_key, best_epoch, best_state = key, epoch, deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    checkpoint = {
        "model_state": model.state_dict(),
        "model_config": teacher["model_config"],
        "normalization": normalization,
        "split": deepcopy(teacher["split"]),
        "target_meta": TARGET_CONTRACT,
        "train_config": {
            "epochs": epochs,
            "objective": OBJECTIVE_CONTRACT["formula"],
            "group_batch_size": 64,
            "lr": 0.00045,
            "weight_decay": 0.0005,
            "seed": seed,
        },
        "decision_config": {"action_penalty": 0.0, "anchor_weight": ANCHOR_WEIGHT},
        "lineage": contracts,
        "experiment_contract": {
            "schema": Q3_SCHEMA,
            "stage": "q3",
            "target_contract": TARGET_CONTRACT,
            "objective_contract": OBJECTIVE_CONTRACT,
            "checkpoint_selection": CHECKPOINT_SELECTION,
            "epoch0_fallback": EPOCH0_FALLBACK,
            "normalization": "inherited unchanged from matching Q2 member",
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
        "history": history,
    }
    atomic_json(output.with_name(f"{output.stem}_train_summary.json"), summary)
    return summary


def main() -> None:
    args = parse_args()
    if not args.validate_only:
        from .common import guard_new_training

        guard_new_training(args.output)
    d1, d2, d3, q2_dir = map(ensure_jm_path, (args.d1, args.d2, args.d3, args.q2_dir))
    output, preflight, frozen_path = map(
        ensure_jm_path, (args.output, args.preflight, args.frozen_protocol)
    )
    if args.epochs != 180:
        raise RuntimeError("frozen Q3 protocol requires exactly 180 epochs")
    q2 = load_q2(q2_dir, d1, d2)
    frozen_bindings = {
        "d1_sha256": sha256(d1),
        "d2_sha256": sha256(d2),
        "q2_manifest_sha256": sha256(q2["manifest_path"]),
        "q2_validation_sha256": sha256(q2["validation_path"]),
        "q2_checkpoint_sha256": [sha256(path) for path in q2["checkpoints"]],
    }
    validate_frozen_protocol(frozen_path, frozen_bindings)
    d3_contract = validate_replay(d3, "d3", d1, d2, q2)
    if d3_contract["manifest"].get("frozen_protocol_sha256") != sha256(frozen_path):
        raise RuntimeError("D3 replay is not bound to the selected frozen protocol hash")
    import coc_cfg_alpasim._vendor.q2b04.train as training
    from .train_q1 import regularized_target

    training.regularized_target = regularized_target
    loaded = [training._load_replay(path) for path in (d1, d2, d3)]
    scene_sets = [set(r["scene_ids"].tolist()) for r in loaded]
    if not (scene_sets[0] == scene_sets[1] == scene_sets[2]):
        raise RuntimeError("D1/D2/D3 Scene sets differ")
    firewall = deepcopy(DATA_FIREWALL)
    preflight_value = {
        "schema": "nurec_gt_timed_command_q3_training_preflight_v1",
        "status": "valid",
        "validated_at": utc_now(),
        "d1_sha256": sha256(d1),
        "d2_sha256": sha256(d2),
        "d3_sha256": sha256(d3),
        "q2_manifest_sha256": sha256(q2["manifest_path"]),
        "q2_validation_sha256": sha256(q2["validation_path"]),
        "q2_checkpoint_sha256": [sha256(p) for p in q2["checkpoints"]],
        "frozen_protocol_sha256": sha256(frozen_path),
        "q1_manifest_sha256": q2["manifest"]["q1_manifest_sha256"],
        "q1_validation_sha256": q2["manifest"]["q1_validation_sha256"],
        "q1_checkpoint_sha256": q2["manifest"]["q1_checkpoint_sha256"],
        "target_contract": TARGET_CONTRACT,
        "objective_contract": OBJECTIVE_CONTRACT,
        "checkpoint_selection": CHECKPOINT_SELECTION,
        "epoch0_fallback": EPOCH0_FALLBACK,
        "member_split": q2["manifest"]["member_split"],
        "data_firewall": firewall,
    }
    atomic_json(preflight, preflight_value)
    if args.validate_only:
        print(json.dumps(preflight_value, indent=2))
        return
    if args.device != "cuda:0":
        raise RuntimeError("frozen Q3 training device must be cuda:0")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != EXPECTED_GPU_UUID:
        raise RuntimeError(
            "Q3 requires physical GPU1 UUID as CUDA_VISIBLE_DEVICES; "
            f"got {os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
        )
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Q3 requires exactly one visible CUDA device")
    output.mkdir(parents=True, exist_ok=True)
    implementation = {
        "runner": sha256(Path(__file__)),
        "canonical_train": sha256(Q2B04_SRC / "q2b04" / "train.py"),
        "canonical_q_policy": sha256(Q2B04_SRC / "q2b04" / "q_policy.py"),
    }
    base = {
        "schema": Q3_SCHEMA,
        "status": "running",
        "stage": "q3",
        "started_at": utc_now(),
        "epochs": 180,
        "members": 4,
        "d1_path": str(d1),
        "d1_sha256": sha256(d1),
        "d2_path": str(d2),
        "d2_sha256": sha256(d2),
        "d3_path": str(d3),
        "d3_sha256": sha256(d3),
        "d3_manifest_sha256": sha256(d3_contract["manifest_path"]),
        "d3_validation_sha256": sha256(d3_contract["validation_path"]),
        "q2_dir": str(q2_dir),
        "q2_manifest_sha256": sha256(q2["manifest_path"]),
        "q2_validation_sha256": sha256(q2["validation_path"]),
        "q2_checkpoint_sha256": [sha256(p) for p in q2["checkpoints"]],
        "frozen_protocol_path": str(frozen_path),
        "frozen_protocol_sha256": sha256(frozen_path),
        "q1_manifest_sha256": q2["manifest"]["q1_manifest_sha256"],
        "q1_validation_sha256": q2["manifest"]["q1_validation_sha256"],
        "q1_checkpoint_sha256": q2["manifest"]["q1_checkpoint_sha256"],
        "reward": reward_contract(),
        "target_contract": TARGET_CONTRACT,
        "objective_contract": OBJECTIVE_CONTRACT,
        "checkpoint_selection": CHECKPOINT_SELECTION,
        "epoch0_fallback": EPOCH0_FALLBACK,
        "member_split": q2["manifest"]["member_split"],
        "normalization": "inherited unchanged from matching Q2 member",
        "inference": {"action_penalty": 0.0, "anchor_weight_metadata": 0.5},
        "data_firewall": firewall,
        "implementation_sha256": implementation,
        "preflight_path": str(preflight),
        "preflight_sha256": sha256(preflight),
    }
    atomic_json(output / "experiment_manifest.json", base)
    summaries = []
    for index, seed in enumerate(ENSEMBLE_SEEDS):
        teacher = q2["checkpoints"][index]
        contracts = {
            "d1_sha256": sha256(d1),
            "d2_sha256": sha256(d2),
            "d3_sha256": sha256(d3),
            "q1_manifest_sha256": q2["manifest"]["q1_manifest_sha256"],
            "q1_validation_sha256": q2["manifest"]["q1_validation_sha256"],
            "q1_checkpoint_sha256": q2["manifest"]["q1_checkpoint_sha256"],
            "q2_manifest_sha256": sha256(q2["manifest_path"]),
            "q2_validation_sha256": sha256(q2["validation_path"]),
            "q2_teacher_checkpoint_sha256": sha256(teacher),
            "frozen_protocol_sha256": sha256(frozen_path),
            "data_firewall": deepcopy(DATA_FIREWALL),
        }
        summaries.append(
            train_member(
                training,
                (d1, d2, d3),
                teacher,
                output / f"seed{index}.pt",
                seed,
                180,
                args.device,
                contracts,
            )
        )
    paths = [output / f"seed{i}.pt" for i in range(4)]
    for index, path in enumerate(paths):
        checkpoint, teacher = (
            torch.load(path, map_location="cpu", weights_only=False),
            torch.load(q2["checkpoints"][index], map_location="cpu", weights_only=False),
        )
        if checkpoint["split"] != teacher["split"] or not normalization_equal(
            checkpoint["normalization"], teacher["normalization"]
        ):
            raise RuntimeError(f"Q3 member {index} did not exactly inherit Q2 split/normalization")
    complete = {
        **base,
        "status": "complete",
        "completed_at": utc_now(),
        "checkpoint_paths": [str(p.resolve()) for p in paths],
        "checkpoint_sha256": [sha256(p) for p in paths],
        "member_results": [
            {
                "member_index": i,
                "seed": ENSEMBLE_SEEDS[i],
                "checkpoint": str(p.resolve()),
                "checkpoint_sha256": sha256(p),
                "q2_teacher_checkpoint_sha256": sha256(q2["checkpoints"][i]),
                "best_epoch": summaries[i]["best_epoch"],
                "best_key": summaries[i]["best_key"],
                "epoch0_teacher_was_candidate": True,
                "normalization_inherited_exactly": True,
            }
            for i, p in enumerate(paths)
        ],
        "upstream_summaries": summaries,
    }
    atomic_json(output / "experiment_manifest.json", complete)
    print(json.dumps({k: v for k, v in complete.items() if k != "upstream_summaries"}, indent=2))


if __name__ == "__main__":
    main()
