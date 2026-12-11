"""Analyze Q2 versus Q1 on inherited member-validation D1 and D2 groups."""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from .common import ACTION_VALUES, COMMANDS, atomic_json, sha256
from .train_q1 import DEFAULT_OUTPUT as DEFAULT_Q1
from .train_q2 import (
    CHECKPOINT_SELECTION,
    D1_LOSS_WEIGHT,
    DEFAULT_D1,
    DEFAULT_D2,
    DEFAULT_OUTPUT,
    OBJECTIVE_CONTRACT,
    TARGET_CONTRACT,
)

OUTPUT_JSON = DEFAULT_OUTPUT / "member_validation_analysis.json"
OUTPUT_MD = DEFAULT_OUTPUT / "member_validation_analysis.md"
METRICS = ("reward", "advantage_vs_w1", "ade3_m", "ade5_m", "fde3_m", "fde5_m")


def atomic_text(path: Path, value: str) -> None:
    temporary = path.parent / f".{path.name}.tmp-{os.getpid()}"
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def load_checkpoint(path: Path) -> tuple[torch.nn.Module, dict[str, Any]]:
    from coc_cfg_alpasim._vendor.q2b04.q_policy import QNet

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = QNet(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    return model, checkpoint


def predict_all(
    model: torch.nn.Module,
    checkpoint: dict[str, Any],
    scene: np.ndarray,
    state: np.ndarray,
    action: np.ndarray,
) -> np.ndarray:
    normalization = checkpoint["normalization"]
    scene_input = (scene - normalization["scene_mean"]) / normalization["scene_std"]
    state_input = (state - normalization["state_mean"]) / normalization["state_std"]
    action_input = (action - normalization["action_mean"]) / normalization["action_std"]
    values: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(action), 4096):
            stop = start + 4096
            prediction = model(
                torch.from_numpy(scene_input[start:stop].astype(np.float32)),
                torch.from_numpy(state_input[start:stop].astype(np.float32)),
                torch.from_numpy(action_input[start:stop].astype(np.float32)),
            )
            values.append(prediction.numpy())
    normalized = np.concatenate(values)
    return (
        normalized * float(normalization["target_std"]) + float(normalization["target_mean"])
    ).astype(np.float32)


def load_replay(path: Path) -> dict[str, Any]:
    from coc_cfg_alpasim._vendor.q2b04.constants import STATE_INDICES

    with np.load(path, allow_pickle=False) as replay:
        result: dict[str, Any] = {
            "scene": replay["scene_features"].astype(np.float32),
            "state": replay["state_features"].astype(np.float32)[:, STATE_INDICES],
            "action": replay["actions"].astype(np.float32),
            "scene_ids": replay["scene_ids"].astype(str),
            "commands": replay["q_commands"].astype(str),
            "seeds": replay["seed"].astype(np.int32),
            "steps": replay["step_idx"].astype(np.int32),
            "episodes": replay["episode_id"].astype(np.int32),
            "advantage": replay["advantage"].astype(np.float32),
            "reward": replay["q_rfs"].astype(np.float32),
            "metrics": {
                name: np.asarray(replay[f"candidate_{name.removesuffix('_m')}"], dtype=np.float32)
                for name in ("ade3_m", "ade5_m", "fde3_m", "fde5_m")
            },
        }
    groups: dict[tuple[str, int, int, int], list[int]] = defaultdict(list)
    for index, key in enumerate(
        zip(
            result["scene_ids"],
            result["seeds"],
            result["steps"],
            result["episodes"],
            strict=True,
        )
    ):
        groups[(str(key[0]), int(key[1]), int(key[2]), int(key[3]))].append(index)
    result["groups"] = groups
    return result


def select_rows(
    replay: dict[str, Any],
    predictions: np.ndarray,
    validation_scenes: set[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, indices in replay["groups"].items():
        if key[0] not in validation_scenes:
            continue
        group = np.asarray(indices, dtype=np.int64)
        selected = int(group[int(np.argmax(predictions[group]))])
        row: dict[str, Any] = {
            "group": key,
            "scene_id": str(replay["scene_ids"][selected]),
            "command": str(replay["commands"][selected]),
            "seed": int(replay["seeds"][selected]),
            "step": int(replay["steps"][selected]),
            "action": float(replay["action"][selected, 0]),
            "predicted_regularized_advantage": float(predictions[selected]),
            "reward": float(replay["reward"][selected]),
            "advantage_vs_w1": float(replay["advantage"][selected]),
        }
        row.update({name: float(values[selected]) for name, values in replay["metrics"].items()})
        rows.append(row)
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    actions = np.asarray([row["action"] for row in rows], dtype=np.float64)
    advantage = np.asarray([row["advantage_vs_w1"] for row in rows], dtype=np.float64)
    return {
        "groups": len(rows),
        "action_distribution": {
            str(value): int(Counter(actions.tolist()).get(value, 0)) for value in ACTION_VALUES
        },
        "action_mean": float(actions.mean()),
        "anchor0p5_fraction": float(np.mean(np.isclose(actions, 0.5))),
        "anchor0p5_departure_fraction": float(np.mean(~np.isclose(actions, 0.5))),
        "extreme_action_fraction": float(
            np.mean(np.isclose(actions, 0.25) | np.isclose(actions, 2.0))
        ),
        "helpful_fraction": float(np.mean(advantage > 1e-9)),
        "harmful_fraction": float(np.mean(advantage < -1e-9)),
        **{f"mean_{metric}": float(np.mean([row[metric] for row in rows])) for metric in METRICS},
    }


def compare_rows(q1_rows: list[dict[str, Any]], q2_rows: list[dict[str, Any]]) -> dict[str, Any]:
    q1_by_group = {row["group"]: row for row in q1_rows}
    q2_by_group = {row["group"]: row for row in q2_rows}
    if q1_by_group.keys() != q2_by_group.keys():
        raise RuntimeError("Q1/Q2 validation groups differ")
    ordered = sorted(q1_by_group)
    reward_delta = np.asarray(
        [q2_by_group[key]["reward"] - q1_by_group[key]["reward"] for key in ordered],
        dtype=np.float64,
    )
    action_agreement = np.asarray(
        [np.isclose(q2_by_group[key]["action"], q1_by_group[key]["action"]) for key in ordered],
        dtype=bool,
    )
    return {
        "groups": len(ordered),
        "mean_q2_minus_q1_reward": float(reward_delta.mean()),
        "median_q2_minus_q1_reward": float(np.median(reward_delta)),
        "q2_better_fraction": float(np.mean(reward_delta > 1e-9)),
        "q2_worse_fraction": float(np.mean(reward_delta < -1e-9)),
        "action_agreement_fraction": float(action_agreement.mean()),
    }


def weighted_mean(d2: float, d1: float) -> float:
    return float((d2 + D1_LOSS_WEIGHT * d1) / (1.0 + D1_LOSS_WEIGHT))


def mixed_summary(d2: dict[str, Any], d1: dict[str, Any]) -> dict[str, float]:
    return {
        "groups_effective": float(d2["groups"] + D1_LOSS_WEIGHT * d1["groups"]),
        "mean_advantage_vs_w1": weighted_mean(
            d2["mean_advantage_vs_w1"], d1["mean_advantage_vs_w1"]
        ),
        "harmful_fraction": weighted_mean(d2["harmful_fraction"], d1["harmful_fraction"]),
        "anchor0p5_departure_fraction": weighted_mean(
            d2["anchor0p5_departure_fraction"],
            d1["anchor0p5_departure_fraction"],
        ),
        "extreme_action_fraction": weighted_mean(
            d2["extreme_action_fraction"], d1["extreme_action_fraction"]
        ),
    }


def main() -> None:
    manifest_path = DEFAULT_OUTPUT / "experiment_manifest.json"
    validation_path = DEFAULT_OUTPUT / "validation.json"
    q1_manifest_path = DEFAULT_Q1 / "experiment_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    q1_manifest = json.loads(q1_manifest_path.read_text(encoding="utf-8"))
    q2_paths = sorted(DEFAULT_OUTPUT.glob("seed*.pt"))
    q1_paths = sorted(DEFAULT_Q1.glob("seed*.pt"))
    if not (
        manifest.get("status") == "complete"
        and validation.get("status") == "valid"
        and validation.get("manifest_sha256") == sha256(manifest_path)
        and manifest.get("target_contract") == TARGET_CONTRACT
        and manifest.get("objective_contract") == OBJECTIVE_CONTRACT
        and manifest.get("checkpoint_selection") == CHECKPOINT_SELECTION
        and manifest.get("checkpoint_sha256") == [sha256(path) for path in q2_paths]
        and manifest.get("q1_checkpoint_sha256") == [sha256(path) for path in q1_paths]
        and manifest.get("q1_manifest_sha256") == sha256(q1_manifest_path)
        and len(q2_paths) == len(q1_paths) == 4
    ):
        raise RuntimeError("Q2 checkpoint contract is not valid")

    replays = {"d1": load_replay(DEFAULT_D1), "d2": load_replay(DEFAULT_D2)}
    member_results: list[dict[str, Any]] = []
    for member_index, (q1_path, q2_path) in enumerate(zip(q1_paths, q2_paths, strict=True)):
        q1_model, q1_checkpoint = load_checkpoint(q1_path)
        q2_model, q2_checkpoint = load_checkpoint(q2_path)
        validation_scenes = set(q2_checkpoint["split"]["val_scenes"])
        if validation_scenes != set(q1_checkpoint["split"]["val_scenes"]):
            raise RuntimeError(f"member {member_index}: Q1/Q2 validation split differs")

        stage_results: dict[str, Any] = {}
        for stage, replay in replays.items():
            q1_predictions = predict_all(
                q1_model,
                q1_checkpoint,
                replay["scene"],
                replay["state"],
                replay["action"],
            )
            q2_predictions = predict_all(
                q2_model,
                q2_checkpoint,
                replay["scene"],
                replay["state"],
                replay["action"],
            )
            q1_rows = select_rows(replay, q1_predictions, validation_scenes)
            q2_rows = select_rows(replay, q2_predictions, validation_scenes)
            if len(q1_rows) != 600 or len(q2_rows) != 600:
                raise RuntimeError(
                    f"member {member_index} {stage}: validation group count mismatch"
                )
            stage_results[stage] = {
                "scope": (
                    f"{stage.upper()} one-step all-action counterfactual on this member's "
                    "inherited validation30"
                ),
                "q1": {
                    "overall": summarize(q1_rows),
                    "by_command": {
                        command: summarize([row for row in q1_rows if row["command"] == command])
                        for command in COMMANDS
                    },
                },
                "q2": {
                    "overall": summarize(q2_rows),
                    "by_command": {
                        command: summarize([row for row in q2_rows if row["command"] == command])
                        for command in COMMANDS
                    },
                },
                "paired_q2_vs_q1": compare_rows(q1_rows, q2_rows),
            }

        q1_mixed = mixed_summary(
            stage_results["d2"]["q1"]["overall"],
            stage_results["d1"]["q1"]["overall"],
        )
        q2_mixed = mixed_summary(
            stage_results["d2"]["q2"]["overall"],
            stage_results["d1"]["q2"]["overall"],
        )
        member_results.append(
            {
                "member_index": member_index,
                "seed": int(manifest["member_split"]["members"][member_index]["seed"]),
                "q1_checkpoint_sha256": sha256(q1_path),
                "q2_checkpoint_sha256": sha256(q2_path),
                "q1_best_epoch": int(q1_manifest["member_results"][member_index]["best_epoch"]),
                "q2_best_epoch": int(manifest["member_results"][member_index]["best_epoch"]),
                "d1": stage_results["d1"],
                "d2": stage_results["d2"],
                "mixed_d2_plus_0p4_d1": {
                    "q1": q1_mixed,
                    "q2": q2_mixed,
                    "q2_minus_q1_mean_advantage": float(
                        q2_mixed["mean_advantage_vs_w1"] - q1_mixed["mean_advantage_vs_w1"]
                    ),
                    "q2_minus_q1_harmful_fraction": float(
                        q2_mixed["harmful_fraction"] - q1_mixed["harmful_fraction"]
                    ),
                },
            }
        )

    payload = {
        "schema": "nurec_gt_timed_command_q2_member_validation_analysis_v1",
        "status": "complete",
        "q2_manifest_sha256": sha256(manifest_path),
        "q2_validation_sha256": sha256(validation_path),
        "q1_manifest_sha256": sha256(q1_manifest_path),
        "d1_sha256": sha256(DEFAULT_D1),
        "d2_sha256": sha256(DEFAULT_D2),
        "target_contract": TARGET_CONTRACT,
        "objective_contract": OBJECTIVE_CONTRACT,
        "interpretation": (
            "Internal member-validation diagnostic only. D2 states come from the frozen "
            "Q1 behavior distribution and each candidate follows Q1 continuation; D1 follows "
            "w=1 continuation. These one-step terminal counterfactuals are not a sequential "
            "10-step Q2 rollout and use no Eval358 or reserve438 result."
        ),
        "members": member_results,
    }
    atomic_json(OUTPUT_JSON, payload)

    lines = [
        "# Q2 member validation analysis",
        "",
        (
            "> One-step terminal counterfactual diagnostic on the internal validation30. "
            "Not a 10-step Q2 rollout and not new held-out performance."
        ),
        "",
        "## D2 validation",
        "",
        (
            "| member | Q1 epoch→Q2 epoch | Q2 advantage | Q2 harmful | "
            "Q2 anchor 0.5 | Q2 extreme | Q2−Q1 reward | action agree |"
        ),
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for member in member_results:
        q2 = member["d2"]["q2"]["overall"]
        paired = member["d2"]["paired_q2_vs_q1"]
        lines.append(
            f"| {member['member_index']} | {member['q1_best_epoch']}→"
            f"{member['q2_best_epoch']} | {q2['mean_advantage_vs_w1']:+.6f} | "
            f"{q2['harmful_fraction']:.3f} | {q2['anchor0p5_fraction']:.3f} | "
            f"{q2['extreme_action_fraction']:.3f} | "
            f"{paired['mean_q2_minus_q1_reward']:+.6f} | "
            f"{paired['action_agreement_fraction']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Mixed D2 + 0.4 D1 validation",
            "",
            (
                "| member | Q1 advantage | Q2 advantage | Δ advantage | "
                "Q1 harmful | Q2 harmful | Δ harmful |"
            ),
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for member in member_results:
        mixed = member["mixed_d2_plus_0p4_d1"]
        lines.append(
            f"| {member['member_index']} | "
            f"{mixed['q1']['mean_advantage_vs_w1']:+.6f} | "
            f"{mixed['q2']['mean_advantage_vs_w1']:+.6f} | "
            f"{mixed['q2_minus_q1_mean_advantage']:+.6f} | "
            f"{mixed['q1']['harmful_fraction']:.3f} | "
            f"{mixed['q2']['harmful_fraction']:.3f} | "
            f"{mixed['q2_minus_q1_harmful_fraction']:+.3f} |"
        )
    lines.extend(
        [
            "",
            "## Q2 D2 validation by command",
            "",
            "| member | command | groups | advantage | harmful | anchor 0.5 | extreme |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for member in member_results:
        for command in COMMANDS:
            row = member["d2"]["q2"]["by_command"][command]
            lines.append(
                f"| {member['member_index']} | {command} | {row['groups']} | "
                f"{row['mean_advantage_vs_w1']:+.6f} | {row['harmful_fraction']:.3f} | "
                f"{row['anchor0p5_fraction']:.3f} | {row['extreme_action_fraction']:.3f} |"
            )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "- Each Q2 checkpoint warm-starts from the same member's Q1 and inherits its split and normalisation unchanged.",
            "- D2 and D1 both apply the same `anchor=0.5`, `lambda=0.01` target exactly once.",
            "- The results above are internal metrics that audit Q2 fitting and checkpoint selection.",
            (
                "- Eval358 was already used in the Q1/fixed-weight analyses, so later Q2 comparisons "
                "must be labelled post-hoc development comparisons, not held-out confirmation."
            ),
        ]
    )
    atomic_text(OUTPUT_MD, "\n".join(lines) + "\n")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
