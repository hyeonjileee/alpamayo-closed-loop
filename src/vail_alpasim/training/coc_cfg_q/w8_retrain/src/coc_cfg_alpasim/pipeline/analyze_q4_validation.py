"""Analyze Q4 versus its matching Q3 teachers on inherited validation groups."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from .analyze_q2_validation import (
    load_checkpoint,
    load_replay,
    predict_all,
    select_rows,
    summarize,
)
from .common import ACTION_VALUES, COMMANDS, atomic_json, ensure_jm_path, sha256, utc_now
from .train_q1 import TARGET_CONTRACT
from .train_q2 import normalization_equal
from .train_q4 import (
    CHECKPOINT_SELECTION,
    DATA_FIREWALL,
    DEFAULT_D1,
    DEFAULT_D2,
    DEFAULT_D3,
    DEFAULT_D4,
    DEFAULT_OUTPUT,
    DEFAULT_Q3,
    EPOCH0_FALLBACK,
    FROZEN_PROTOCOL,
    OBJECTIVE_CONTRACT,
    Q4_SCHEMA,
    STAGE_WEIGHTS,
    load_q3_lineage,
    validate_d4_replay,
    validate_q4_frozen_protocol,
)
from .validate_q4 import VALIDATION_SCHEMA

ANALYSIS_SCHEMA = "nurec_gt_timed_command_q4_member_validation_analysis_v1"
GROUPS_PER_SCENE = 20
SUMMARY_METRICS = (
    "mean_reward",
    "mean_advantage_vs_w1",
    "mean_ade3_m",
    "mean_ade5_m",
    "mean_fde3_m",
    "mean_fde5_m",
    "helpful_fraction",
    "harmful_fraction",
    "anchor0p5_fraction",
    "anchor0p5_departure_fraction",
    "extreme_action_fraction",
    "action_mean",
)
COMPARISON_METRICS = (
    "mean_q4_minus_q3_reward",
    "mean_q4_minus_q3_advantage_vs_w1",
    "mean_q4_minus_q3_ade3_m",
    "mean_q4_minus_q3_ade5_m",
    "mean_q4_minus_q3_fde3_m",
    "mean_q4_minus_q3_fde5_m",
    "q4_better_fraction",
    "q4_worse_fraction",
    "action_agreement_fraction",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q4-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--q3-dir", type=Path, default=DEFAULT_Q3)
    parser.add_argument("--d1", type=Path, default=DEFAULT_D1)
    parser.add_argument("--d2", type=Path, default=DEFAULT_D2)
    parser.add_argument("--d3", type=Path, default=DEFAULT_D3)
    parser.add_argument("--d4", type=Path, default=DEFAULT_D4)
    parser.add_argument("--frozen-protocol", type=Path, default=FROZEN_PROTOCOL)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-md", type=Path)
    return parser.parse_args()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object: {path}")
    return value


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.tmp-{os.getpid()}"
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def rows_by_command(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        command: summarize([row for row in rows if row["command"] == command])
        for command in COMMANDS
    }


def paired_comparison(
    q3_rows: list[dict[str, Any]], q4_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Compare policies on exact shared counterfactual groups."""

    q3_by_group = {row["group"]: row for row in q3_rows}
    q4_by_group = {row["group"]: row for row in q4_rows}
    if q3_by_group.keys() != q4_by_group.keys():
        raise RuntimeError("Q3/Q4 validation groups differ")
    ordered = sorted(q3_by_group)
    if not ordered:
        raise RuntimeError("Q3/Q4 comparison received no groups")
    reward_delta = np.asarray(
        [q4_by_group[key]["reward"] - q3_by_group[key]["reward"] for key in ordered],
        dtype=np.float64,
    )
    metric_delta = {
        name: np.asarray(
            [q4_by_group[key][name] - q3_by_group[key][name] for key in ordered],
            dtype=np.float64,
        )
        for name in ("advantage_vs_w1", "ade3_m", "ade5_m", "fde3_m", "fde5_m")
    }
    agreement = np.asarray(
        [np.isclose(q4_by_group[key]["action"], q3_by_group[key]["action"]) for key in ordered],
        dtype=bool,
    )
    return {
        "groups": len(ordered),
        "mean_q4_minus_q3_reward": float(reward_delta.mean()),
        "median_q4_minus_q3_reward": float(np.median(reward_delta)),
        **{
            f"mean_q4_minus_q3_{name}": float(values.mean())
            for name, values in metric_delta.items()
        },
        "q4_better_fraction": float(np.mean(reward_delta > 1e-9)),
        "q4_worse_fraction": float(np.mean(reward_delta < -1e-9)),
        "action_agreement_fraction": float(agreement.mean()),
    }


def comparison_by_command(
    q3_rows: list[dict[str, Any]], q4_rows: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    return {
        command: paired_comparison(
            [row for row in q3_rows if row["command"] == command],
            [row for row in q4_rows if row["command"] == command],
        )
        for command in COMMANDS
    }


def weighted_summary(stages: dict[str, dict[str, Any]]) -> dict[str, Any]:
    mass = sum(STAGE_WEIGHTS[name] * float(stages[name]["groups"]) for name in STAGE_WEIGHTS)
    if mass <= 0:
        raise RuntimeError("mixed Q4 validation mass is empty")
    action_counts = {
        str(action): float(
            sum(
                STAGE_WEIGHTS[name] * float(stages[name]["action_distribution"][str(action)])
                for name in STAGE_WEIGHTS
            )
        )
        for action in ACTION_VALUES
    }
    return {
        "groups_effective": float(mass),
        "action_distribution_effective": action_counts,
        **{
            metric: float(
                sum(
                    STAGE_WEIGHTS[name]
                    * float(stages[name]["groups"])
                    * float(stages[name][metric])
                    for name in STAGE_WEIGHTS
                )
                / mass
            )
            for metric in SUMMARY_METRICS
        },
    }


def weighted_comparison(stages: dict[str, dict[str, Any]]) -> dict[str, Any]:
    mass = sum(STAGE_WEIGHTS[name] * float(stages[name]["groups"]) for name in STAGE_WEIGHTS)
    if mass <= 0:
        raise RuntimeError("mixed Q3/Q4 comparison mass is empty")
    return {
        "groups_effective": float(mass),
        **{
            metric: float(
                sum(
                    STAGE_WEIGHTS[name]
                    * float(stages[name]["groups"])
                    * float(stages[name][metric])
                    for name in STAGE_WEIGHTS
                )
                / mass
            )
            for metric in COMPARISON_METRICS
        },
    }


def _require_validated_inputs(
    q4_dir: Path,
    q3_dir: Path,
    d1: Path,
    d2: Path,
    d3: Path,
    d4: Path,
    frozen_protocol: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    manifest_path = q4_dir / "experiment_manifest.json"
    validation_path = q4_dir / "validation.json"
    manifest = _json(manifest_path)
    validation = _json(validation_path)
    q3_lineage = load_q3_lineage(q3_dir, d3, d2, d1)
    _frozen, frozen_hash = validate_q4_frozen_protocol(frozen_protocol, q3_lineage)
    d4_contract = validate_d4_replay(d4, d1, d2, d3, q3_lineage, frozen_protocol)
    q4_paths = [q4_dir / f"seed{index}.pt" for index in range(4)]
    checks = {
        "manifest schema": manifest.get("schema") == Q4_SCHEMA,
        "manifest status": manifest.get("status") == "complete",
        "manifest stage": manifest.get("stage") == "q4",
        "manifest target": manifest.get("target_contract") == TARGET_CONTRACT,
        "manifest objective": manifest.get("objective_contract") == OBJECTIVE_CONTRACT,
        "manifest selection": manifest.get("checkpoint_selection") == CHECKPOINT_SELECTION,
        "manifest epoch0": manifest.get("epoch0_fallback") == EPOCH0_FALLBACK,
        "manifest firewall": manifest.get("data_firewall") == DATA_FIREWALL,
        "manifest D1": manifest.get("d1_sha256") == sha256(d1),
        "manifest D2": manifest.get("d2_sha256") == sha256(d2),
        "manifest D3": manifest.get("d3_sha256") == sha256(d3),
        "manifest D4": manifest.get("d4_sha256") == sha256(d4),
        "manifest D4 manifest": manifest.get("d4_manifest_sha256")
        == sha256(d4_contract["manifest_path"]),
        "manifest D4 validation": manifest.get("d4_validation_sha256")
        == sha256(d4_contract["validation_path"]),
        "manifest Q3 manifest": manifest.get("q3_manifest_sha256")
        == q3_lineage["experiment_manifest_sha256"],
        "manifest Q3 validation": manifest.get("q3_validation_sha256")
        == q3_lineage["validation_sha256"],
        "manifest Q3 checkpoints": manifest.get("q3_checkpoint_sha256")
        == q3_lineage["checkpoint_sha256"],
        "manifest frozen protocol": manifest.get("frozen_protocol_sha256") == frozen_hash,
        "manifest checkpoint paths": manifest.get("checkpoint_paths")
        == [str(path.resolve()) for path in q4_paths],
        "manifest checkpoint hashes": manifest.get("checkpoint_sha256")
        == [sha256(path) for path in q4_paths],
        "validation schema": validation.get("schema") == VALIDATION_SCHEMA,
        "validation status": validation.get("status") == "valid",
        "validation errors": validation.get("errors") == [],
        "validation manifest": validation.get("manifest_sha256") == sha256(manifest_path),
        "validation D4": validation.get("d4_sha256") == sha256(d4),
        "validation Q3": validation.get("q3_checkpoint_sha256") == q3_lineage["checkpoint_sha256"],
        "validation target": validation.get("target_contract") == TARGET_CONTRACT,
        "validation objective": validation.get("objective_contract") == OBJECTIVE_CONTRACT,
        "validation selection": validation.get("checkpoint_selection") == CHECKPOINT_SELECTION,
        "validation epoch0": validation.get("epoch0_fallback") == EPOCH0_FALLBACK,
        "validation penalty": validation.get("inference_action_penalty") == 0.0,
        "validation firewall": validation.get("data_firewall") == DATA_FIREWALL,
        "validation frozen protocol": validation.get("frozen_protocol_sha256") == frozen_hash,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"Q4 analysis input contract mismatch: {failed}")
    return manifest, validation, q3_lineage


def main() -> None:
    args = parse_args()
    q4_dir, q3_dir, d1, d2, d3, d4, frozen_protocol = map(
        ensure_jm_path,
        (
            args.q4_dir,
            args.q3_dir,
            args.d1,
            args.d2,
            args.d3,
            args.d4,
            args.frozen_protocol,
        ),
    )
    output_json = ensure_jm_path(args.output_json or q4_dir / "member_validation_analysis.json")
    output_md = ensure_jm_path(args.output_md or q4_dir / "member_validation_analysis.md")
    manifest, validation, q3_lineage = _require_validated_inputs(
        q4_dir, q3_dir, d1, d2, d3, d4, frozen_protocol
    )
    q3_manifest = _json(Path(q3_lineage["experiment_manifest"]))
    q3_paths = [Path(path) for path in q3_lineage["checkpoint_paths"]]
    q4_paths = [q4_dir / f"seed{index}.pt" for index in range(4)]
    replays = {
        name: load_replay(path) for name, path in {"d1": d1, "d2": d2, "d3": d3, "d4": d4}.items()
    }

    members: list[dict[str, Any]] = []
    for index, (q3_path, q4_path) in enumerate(zip(q3_paths, q4_paths, strict=True)):
        q3_model, q3_checkpoint = load_checkpoint(q3_path)
        q4_model, q4_checkpoint = load_checkpoint(q4_path)
        member_contract = manifest["member_results"][index]
        split_contract = q3_manifest["member_split"]["members"][index]
        inherited = {
            "model_config": q4_checkpoint.get("model_config") == q3_checkpoint.get("model_config"),
            "split": q4_checkpoint.get("split") == q3_checkpoint.get("split"),
            "normalization": normalization_equal(
                q4_checkpoint.get("normalization"),
                q3_checkpoint.get("normalization"),
            ),
            "teacher hash": q4_checkpoint.get("lineage", {}).get("q3_teacher_checkpoint_sha256")
            == sha256(q3_path),
            "manifest teacher hash": member_contract.get("q3_teacher_checkpoint_sha256")
            == sha256(q3_path),
            "member index": int(member_contract.get("member_index", -1)) == index,
            "seed": member_contract.get("seed") == split_contract.get("seed"),
        }
        failed = [name for name, passed in inherited.items() if not passed]
        if failed:
            raise RuntimeError(f"Q4 member {index} inheritance mismatch: {failed}")

        validation_scenes = set(q4_checkpoint["split"]["val_scenes"])
        expected_validation_scenes = set(split_contract["validation_scene_ids"])
        if validation_scenes != expected_validation_scenes or len(validation_scenes) != 30:
            raise RuntimeError(f"Q4 member {index} validation30 split mismatch")

        stages: dict[str, dict[str, Any]] = {}
        q3_stage_overall: dict[str, dict[str, Any]] = {}
        q4_stage_overall: dict[str, dict[str, Any]] = {}
        comparison_overall: dict[str, dict[str, Any]] = {}
        q3_stage_commands: dict[str, dict[str, dict[str, Any]]] = {
            command: {} for command in COMMANDS
        }
        q4_stage_commands: dict[str, dict[str, dict[str, Any]]] = {
            command: {} for command in COMMANDS
        }
        comparison_commands: dict[str, dict[str, dict[str, Any]]] = {
            command: {} for command in COMMANDS
        }
        for stage, replay in replays.items():
            q3_prediction = predict_all(
                q3_model,
                q3_checkpoint,
                replay["scene"],
                replay["state"],
                replay["action"],
            )
            q4_prediction = predict_all(
                q4_model,
                q4_checkpoint,
                replay["scene"],
                replay["state"],
                replay["action"],
            )
            q3_rows = select_rows(replay, q3_prediction, validation_scenes)
            q4_rows = select_rows(replay, q4_prediction, validation_scenes)
            if len(q3_rows) != 600 or len(q4_rows) != 600:
                raise RuntimeError(f"Q4 member {index} {stage}: expected 600 validation groups")
            observed_command_groups = Counter(row["command"] for row in q4_rows)
            expected_command_groups = {
                command: int(split_contract["validation_command_counts"][command])
                * GROUPS_PER_SCENE
                for command in COMMANDS
            }
            if dict(observed_command_groups) != expected_command_groups:
                raise RuntimeError(f"Q4 member {index} {stage}: command group counts differ")
            q3_overall = summarize(q3_rows)
            q4_overall = summarize(q4_rows)
            q3_commands = rows_by_command(q3_rows)
            q4_commands = rows_by_command(q4_rows)
            comparison = paired_comparison(q3_rows, q4_rows)
            command_comparison = comparison_by_command(q3_rows, q4_rows)
            stages[stage] = {
                "scope": (
                    f"{stage.upper()} one-step all-action counterfactual on member "
                    f"{index}'s inherited validation30"
                ),
                "q3": {"overall": q3_overall, "by_command": q3_commands},
                "q4": {"overall": q4_overall, "by_command": q4_commands},
                "paired_q4_vs_q3": {
                    "overall": comparison,
                    "by_command": command_comparison,
                },
            }
            q3_stage_overall[stage] = q3_overall
            q4_stage_overall[stage] = q4_overall
            comparison_overall[stage] = comparison
            for command in COMMANDS:
                q3_stage_commands[command][stage] = q3_commands[command]
                q4_stage_commands[command][stage] = q4_commands[command]
                comparison_commands[command][stage] = command_comparison[command]

        members.append(
            {
                "member_index": index,
                "seed": int(split_contract["seed"]),
                "validation_scenes": len(validation_scenes),
                "validation_command_scene_counts": split_contract["validation_command_counts"],
                "q3_checkpoint_sha256": sha256(q3_path),
                "q4_checkpoint_sha256": sha256(q4_path),
                "q3_best_epoch": int(q3_manifest["member_results"][index]["best_epoch"]),
                "q4_best_epoch": int(member_contract["best_epoch"]),
                "stages": stages,
                "mixed": {
                    "q3": weighted_summary(q3_stage_overall),
                    "q4": weighted_summary(q4_stage_overall),
                    "paired_q4_vs_q3": weighted_comparison(comparison_overall),
                    "by_command": {
                        command: {
                            "q3": weighted_summary(q3_stage_commands[command]),
                            "q4": weighted_summary(q4_stage_commands[command]),
                            "paired_q4_vs_q3": weighted_comparison(comparison_commands[command]),
                        }
                        for command in COMMANDS
                    },
                },
            }
        )

    manifest_path = q4_dir / "experiment_manifest.json"
    validation_path = q4_dir / "validation.json"
    report = {
        "schema": ANALYSIS_SCHEMA,
        "status": "complete",
        "created_at": utc_now(),
        "scope": (
            "internal inherited member validation only; one-step all-action "
            "counterfactuals, not sequential 10-step Q4 rollout and not Eval358"
        ),
        "policy_comparison": "matching Q4 member versus its matching Q3 teacher",
        "stage_weights": STAGE_WEIGHTS,
        "aggregation": ("stage metrics weighted by stage coefficient times validation group mass"),
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "validation": str(validation_path),
        "validation_sha256": sha256(validation_path),
        "d1_sha256": sha256(d1),
        "d2_sha256": sha256(d2),
        "d3_sha256": sha256(d3),
        "d4_sha256": sha256(d4),
        "q3_manifest_sha256": q3_lineage["experiment_manifest_sha256"],
        "q3_validation_sha256": q3_lineage["validation_sha256"],
        "q3_checkpoint_sha256": q3_lineage["checkpoint_sha256"],
        "q4_checkpoint_sha256": manifest["checkpoint_sha256"],
        "frozen_protocol_sha256": validation["frozen_protocol_sha256"],
        "target_contract": TARGET_CONTRACT,
        "objective_contract": OBJECTIVE_CONTRACT,
        "checkpoint_selection": CHECKPOINT_SELECTION,
        "epoch0_fallback": EPOCH0_FALLBACK,
        "inference_action_penalty": 0.0,
        "data_firewall": DATA_FIREWALL,
        "members": members,
    }
    atomic_json(output_json, report)

    lines = [
        "# Q4 member-validation diagnostics",
        "",
        (
            "> Internal inherited validation only. These are one-step replay "
            "counterfactual decisions, not a sequential 10-step Q4 rollout or Eval358."
        ),
        "",
        "| member | split | Q4 mixed advantage | Q4 harmful | Q4-Q3 reward | agreement |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for member in members:
        q4_mixed = member["mixed"]["q4"]
        comparison = member["mixed"]["paired_q4_vs_q3"]
        lines.append(
            f"| {member['member_index']} | {member['validation_scenes']} | "
            f"{q4_mixed['mean_advantage_vs_w1']:.6f} | "
            f"{q4_mixed['harmful_fraction']:.4f} | "
            f"{comparison['mean_q4_minus_q3_reward']:.6f} | "
            f"{comparison['action_agreement_fraction']:.4f} |"
        )
    lines.extend(
        [
            "",
            (
                "The JSON contains D1/D2/D3/D4 overall and command-stratified "
                "Q3/Q4 summaries, paired comparisons, and stage-mass-weighted mixtures."
            ),
            "",
        ]
    )
    atomic_text(output_md, "\n".join(lines))
    print(
        json.dumps({"output": str(output_json), "members": len(members)}, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()
