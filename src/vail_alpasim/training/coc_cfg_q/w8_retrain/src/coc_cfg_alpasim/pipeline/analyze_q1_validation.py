"""Analyze each Q1 member on its own stratified validation30 replay rows."""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from .common import ACTION_VALUES, COMMANDS, atomic_json, sha256
from .train_q1 import CHECKPOINT_SELECTION, DEFAULT_D1, DEFAULT_OUTPUT, TARGET_CONTRACT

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


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    actions = [float(row["action"]) for row in rows]
    action_array = np.asarray(actions, dtype=np.float64)
    advantage = np.asarray([row["advantage_vs_w1"] for row in rows], dtype=np.float64)
    return {
        "groups": len(rows),
        "action_distribution": {
            str(value): int(Counter(actions).get(value, 0)) for value in ACTION_VALUES
        },
        "action_mean": float(np.mean(actions)),
        "anchor0p5_fraction": float(np.mean(np.isclose(actions, 0.5))),
        "anchor0p5_departure_fraction": float(np.mean(~np.isclose(actions, 0.5))),
        "low0p25_fraction": float(np.mean(np.isclose(action_array, 0.25))),
        "high2p0_fraction": float(np.mean(np.isclose(action_array, 2.0))),
        "extreme_action_fraction": float(
            np.mean(np.isclose(action_array, 0.25) | np.isclose(action_array, 2.0))
        ),
        "helpful_fraction": float(np.mean(advantage > 1e-9)),
        "harmful_fraction": float(np.mean(advantage < -1e-9)),
        **{f"mean_{metric}": float(np.mean([row[metric] for row in rows])) for metric in METRICS},
    }


def main() -> None:
    manifest_path = DEFAULT_OUTPUT / "experiment_manifest.json"
    validation_path = DEFAULT_OUTPUT / "validation.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    checkpoints = sorted(DEFAULT_OUTPUT.glob("seed*.pt"))
    if not (
        manifest.get("status") == "complete"
        and validation.get("status") == "valid"
        and manifest.get("target_contract") == TARGET_CONTRACT
        and manifest.get("checkpoint_selection") == CHECKPOINT_SELECTION
        and manifest.get("checkpoint_sha256") == [sha256(path) for path in checkpoints]
        and len(checkpoints) == 4
    ):
        raise RuntimeError("Q1 checkpoint contract is not valid")

    from coc_cfg_alpasim._vendor.q2b04.constants import STATE_INDICES

    with np.load(DEFAULT_D1, allow_pickle=False) as replay:
        scene = replay["scene_features"].astype(np.float32)
        state = replay["state_features"].astype(np.float32)[:, STATE_INDICES]
        action = replay["actions"].astype(np.float32)
        scene_ids = replay["scene_ids"].astype(str)
        commands = replay["q_commands"].astype(str)
        seeds = replay["seed"].astype(np.int32)
        steps = replay["step_idx"].astype(np.int32)
        episodes = replay["episode_id"].astype(np.int32)
        advantage = replay["advantage"].astype(np.float32)
        reward = replay["q_rfs"].astype(np.float32)
        metric_arrays = {
            name: np.asarray(replay[f"candidate_{name.removesuffix('_m')}"], dtype=np.float32)
            for name in ("ade3_m", "ade5_m", "fde3_m", "fde5_m")
        }

    groups: dict[tuple[str, int, int, int], list[int]] = defaultdict(list)
    for index, key in enumerate(zip(scene_ids, seeds, steps, episodes, strict=True)):
        groups[(str(key[0]), int(key[1]), int(key[2]), int(key[3]))].append(index)

    member_results: list[dict[str, Any]] = []
    for member_index, path in enumerate(checkpoints):
        model, checkpoint = load_checkpoint(path)
        predictions = predict_all(model, checkpoint, scene, state, action)
        validation_scenes = set(checkpoint["split"]["val_scenes"])
        selected_rows: list[dict[str, Any]] = []
        for key, indices in groups.items():
            if key[0] not in validation_scenes:
                continue
            group = np.asarray(indices, dtype=np.int64)
            selected = int(group[int(np.argmax(predictions[group]))])
            row = {
                "scene_id": str(scene_ids[selected]),
                "command": str(commands[selected]),
                "seed": int(seeds[selected]),
                "step": int(steps[selected]),
                "action": float(action[selected, 0]),
                "predicted_regularized_advantage": float(predictions[selected]),
                "reward": float(reward[selected]),
                "advantage_vs_w1": float(advantage[selected]),
            }
            row.update({name: float(values[selected]) for name, values in metric_arrays.items()})
            selected_rows.append(row)
        if len(selected_rows) != 600:
            raise RuntimeError(f"member {member_index} validation group count mismatch")
        member_results.append(
            {
                "member_index": member_index,
                "seed": int(manifest["member_split"]["members"][member_index]["seed"]),
                "checkpoint_sha256": sha256(path),
                "best_epoch": int(manifest["member_results"][member_index]["best_epoch"]),
                "scope": (
                    "D1 one-step counterfactual selection on this member's validation30; "
                    "not a sequential 10-step policy rollout"
                ),
                "overall": summarize(selected_rows),
                "by_command": {
                    command: summarize([row for row in selected_rows if row["command"] == command])
                    for command in COMMANDS
                },
            }
        )

    payload = {
        "schema": "nurec_gt_timed_command_q1_member_validation_analysis_v1",
        "status": "complete",
        "q1_manifest_sha256": sha256(manifest_path),
        "q1_validation_sha256": sha256(validation_path),
        "d1_sha256": sha256(DEFAULT_D1),
        "interpretation": (
            "Each member is evaluated on its own validation30 D1 groups. Every selected "
            "candidate changes one diffusion step and then follows w=1, so these results "
            "diagnose Q fitting/selection and are not the final sequential policy score."
        ),
        "members": member_results,
    }
    atomic_json(OUTPUT_JSON, payload)

    extreme_fractions = [member["overall"]["extreme_action_fraction"] for member in member_results]
    anchor_fractions = [member["overall"]["anchor0p5_fraction"] for member in member_results]
    harmful_fractions = [member["overall"]["harmful_fraction"] for member in member_results]
    right_w2_fractions = [
        member["by_command"]["Turn Right"]["high2p0_fraction"] for member in member_results
    ]
    left_advantages = [
        member["by_command"]["Turn Left"]["mean_advantage_vs_w1"] for member in member_results
    ]

    lines = [
        "# Q1 member validation analysis",
        "",
        "> One-step counterfactual analysis of D1; not a 10-step Q-policy Eval358 result.",
        "",
        "## Overall",
        "",
        "| member | best epoch | mean advantage | harmful | anchor 0.5 | action distribution |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for member in member_results:
        value = member["overall"]
        distribution = ", ".join(
            f"{key}:{count}" for key, count in value["action_distribution"].items()
        )
        lines.append(
            f"| {member['member_index']} | {member['best_epoch']} | "
            f"{value['mean_advantage_vs_w1']:+.6f} | {value['harmful_fraction']:.3f} | "
            f"{value['anchor0p5_fraction']:.3f} | {distribution} |"
        )
    lines.extend(
        [
            "",
            "## By command",
            "",
            "| member | command | groups | advantage | ADE3 | ADE5 | FDE3 | FDE5 | harmful |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for member in member_results:
        for command in COMMANDS:
            value = member["by_command"][command]
            lines.append(
                f"| {member['member_index']} | {command} | {value['groups']} | "
                f"{value['mean_advantage_vs_w1']:+.6f} | {value['mean_ade3_m']:.4f} | "
                f"{value['mean_ade5_m']:.4f} | {value['mean_fde3_m']:.4f} | "
                f"{value['mean_fde5_m']:.4f} | {value['harmful_fraction']:.3f} |"
            )
    lines.extend(
        [
            "",
            "## Member-command action distribution",
            "",
            "| member | command | 0.25 | 0.5 | 0.75 | 1.0 | 1.25 | 1.5 | 2.0 |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for member in member_results:
        for command in COMMANDS:
            distribution = member["by_command"][command]["action_distribution"]
            counts = " | ".join(str(distribution[str(value)]) for value in ACTION_VALUES)
            lines.append(f"| {member['member_index']} | {command} | {counts} |")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- For all four members the individual argmax piles up on the extreme actions `0.25/2.0`. "
            "Extreme-action selection rate, members 0/1/2/3: "
            + ", ".join(f"`{value:.3f}`" for value in extreme_fractions)
            + ".",
            "- `w=0.5` anchor selection rate, members 0/1/2/3: "
            + ", ".join(f"`{value:.3f}`" for value in anchor_fractions)
            + f". `lambda={TARGET_CONTRACT['lambda']}` is the value applied in the individual heads' "
            "selection.",
            (
                "- Per-member `w=2.0` selection rate on Right: "
                + ", ".join(f"`{value:.3f}`" for value in right_w2_fractions)
                + "."
            ),
            (
                "- Per-member mean advantage on Left: "
                + ", ".join(f"`{value:+.6f}`" for value in left_advantages)
                + "."
            ),
            (
                "- Overall harmful-fraction range: "
                f"`{min(harmful_fractions):.3f}~{max(harmful_fractions):.3f}`. "
                "Also consider the tail risk that a few large improvements pull the mean up."
            ),
            (
                "- The deployed action is the argmax of the mean of the four members' Q. The table above is an individual-"
                "member diagnostic; the final decision uses the 10-step ensemble rollout on Eval358."
            ),
        ]
    )
    atomic_text(OUTPUT_MD, "\n".join(lines) + "\n")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
