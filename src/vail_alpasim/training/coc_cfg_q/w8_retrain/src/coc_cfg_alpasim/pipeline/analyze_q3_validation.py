"""Internal member-validation diagnostics for Q3 versus its Q2 teacher."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .analyze_q2_validation import (
    compare_rows,
    load_checkpoint,
    load_replay,
    predict_all,
    select_rows,
    summarize,
)
from .common import COMMANDS, atomic_json, sha256, utc_now
from .train_q3 import (
    D1_WEIGHT,
    D2_WEIGHT,
    DEFAULT_D1,
    DEFAULT_D2,
    DEFAULT_D3,
    DEFAULT_OUTPUT,
)

OUTPUT_JSON = DEFAULT_OUTPUT / "member_validation_analysis.json"
OUTPUT_MD = DEFAULT_OUTPUT / "member_validation_analysis.md"


def atomic_text(path: Path, value: str) -> None:
    temporary = path.parent / f".{path.name}.tmp-{os.getpid()}"
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def mixed_summary(stages: dict[str, dict[str, Any]]) -> dict[str, float]:
    weights = {"d1": D1_WEIGHT, "d2": D2_WEIGHT, "d3": 1.0}
    mass = sum(weights[name] * stages[name]["groups"] for name in weights)
    metrics = (
        "mean_advantage_vs_w1",
        "harmful_fraction",
        "helpful_fraction",
        "anchor0p5_departure_fraction",
        "extreme_action_fraction",
    )
    return {
        "groups_effective": float(mass),
        **{
            metric: float(
                sum(
                    weights[name] * stages[name]["groups"] * stages[name][metric]
                    for name in weights
                )
                / mass
            )
            for metric in metrics
        },
    }


def mixed_comparison(stages: dict[str, dict[str, Any]]) -> dict[str, float]:
    weights = {"d1": D1_WEIGHT, "d2": D2_WEIGHT, "d3": 1.0}
    mass = sum(weights[name] * stages[name]["groups"] for name in weights)
    metrics = (
        "mean_q2_minus_q1_reward",
        "q2_better_fraction",
        "q2_worse_fraction",
        "action_agreement_fraction",
    )
    renamed = {
        "mean_q2_minus_q1_reward": "mean_q3_minus_q2_reward",
        "q2_better_fraction": "q3_better_fraction",
        "q2_worse_fraction": "q3_worse_fraction",
        "action_agreement_fraction": "action_agreement_fraction",
    }
    return {
        "groups_effective": float(mass),
        **{
            renamed[metric]: float(
                sum(
                    weights[name] * stages[name]["groups"] * stages[name][metric]
                    for name in weights
                )
                / mass
            )
            for metric in metrics
        },
    }


def by_command(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        command: summarize([row for row in rows if row["command"] == command])
        for command in COMMANDS
    }


def compare_by_command(
    q2_rows: list[dict[str, Any]], q3_rows: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    return {
        command: compare_rows(
            [row for row in q2_rows if row["command"] == command],
            [row for row in q3_rows if row["command"] == command],
        )
        for command in COMMANDS
    }


def main() -> None:
    manifest_path, validation_path = (
        DEFAULT_OUTPUT / "experiment_manifest.json",
        DEFAULT_OUTPUT / "validation.json",
    )
    manifest, validation = (
        json.loads(manifest_path.read_text()),
        json.loads(validation_path.read_text()),
    )
    if not (
        manifest.get("status") == "complete"
        and validation.get("status") == "valid"
        and validation.get("manifest_sha256") == sha256(manifest_path)
    ):
        raise RuntimeError("validated Q3 checkpoints are required")
    q2_dir = Path(manifest["q2_dir"])
    q2_paths, q3_paths = (
        [q2_dir / f"seed{i}.pt" for i in range(4)],
        [DEFAULT_OUTPUT / f"seed{i}.pt" for i in range(4)],
    )
    replays = {
        name: load_replay(path)
        for name, path in {"d1": DEFAULT_D1, "d2": DEFAULT_D2, "d3": DEFAULT_D3}.items()
    }
    members: list[dict[str, Any]] = []
    for index, (q2_path, q3_path) in enumerate(zip(q2_paths, q3_paths, strict=True)):
        q2_model, q2_checkpoint = load_checkpoint(q2_path)
        q3_model, q3_checkpoint = load_checkpoint(q3_path)
        if q2_checkpoint["split"] != q3_checkpoint["split"]:
            raise RuntimeError(f"member {index}: Q2/Q3 split differs")
        validation_scenes = set(q3_checkpoint["split"]["val_scenes"])
        stages: dict[str, Any] = {}
        for name, replay in replays.items():
            q2_rows = select_rows(
                replay,
                predict_all(
                    q2_model, q2_checkpoint, replay["scene"], replay["state"], replay["action"]
                ),
                validation_scenes,
            )
            q3_rows = select_rows(
                replay,
                predict_all(
                    q3_model, q3_checkpoint, replay["scene"], replay["state"], replay["action"]
                ),
                validation_scenes,
            )
            q2_summary, q3_summary = summarize(q2_rows), summarize(q3_rows)
            comparison = compare_rows(q2_rows, q3_rows)
            stages[name] = {
                "q2": q2_summary,
                "q3": q3_summary,
                "q2_by_command": by_command(q2_rows),
                "q3_by_command": by_command(q3_rows),
                "q3_vs_q2_by_command": compare_by_command(q2_rows, q3_rows),
                "q3_vs_q2": {
                    "groups": comparison["groups"],
                    "mean_q3_minus_q2_reward": comparison["mean_q2_minus_q1_reward"],
                    "q3_better_fraction": comparison["q2_better_fraction"],
                    "q3_worse_fraction": comparison["q2_worse_fraction"],
                    "action_agreement_fraction": comparison["action_agreement_fraction"],
                },
            }
        members.append(
            {
                "member_index": index,
                "validation_scenes": len(validation_scenes),
                "stages": stages,
                "mixed_q2": mixed_summary({name: stages[name]["q2"] for name in stages}),
                "mixed_q3": mixed_summary({name: stages[name]["q3"] for name in stages}),
                "mixed_q3_vs_q2": mixed_comparison(
                    {
                        name: {
                            "groups": stages[name]["q3_vs_q2"]["groups"],
                            "mean_q2_minus_q1_reward": stages[name]["q3_vs_q2"][
                                "mean_q3_minus_q2_reward"
                            ],
                            "q2_better_fraction": stages[name]["q3_vs_q2"]["q3_better_fraction"],
                            "q2_worse_fraction": stages[name]["q3_vs_q2"]["q3_worse_fraction"],
                            "action_agreement_fraction": stages[name]["q3_vs_q2"][
                                "action_agreement_fraction"
                            ],
                        }
                        for name in stages
                    }
                ),
            }
        )
    report = {
        "schema": "nurec_gt_timed_command_q3_member_validation_analysis_v1",
        "status": "complete",
        "created_at": utc_now(),
        "manifest_sha256": sha256(manifest_path),
        "validation_sha256": sha256(validation_path),
        "weights": {"d3": 1.0, "d2": D2_WEIGHT, "d1": D1_WEIGHT},
        "scope": "internal inherited member validation only; not sequential 10-step Q3 rollout and not Eval358",
        "members": members,
    }
    atomic_json(OUTPUT_JSON, report)
    lines = [
        "# Q3 member-validation diagnostics",
        "",
        "> Internal inherited validation only. This is not a sequential 10-step rollout and not Eval358.",
        "",
        "| member | split | Q3 mixed advantage | Q3 harmful | Q3-Q2 reward | agreement |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in members:
        lines.append(
            f"| {row['member_index']} | {row['validation_scenes']} | {row['mixed_q3']['mean_advantage_vs_w1']:.6f} | {row['mixed_q3']['harmful_fraction']:.4f} | {row['mixed_q3_vs_q2']['mean_q3_minus_q2_reward']:.6f} | {row['mixed_q3_vs_q2']['action_agreement_fraction']:.4f} |"
        )
    lines += [
        "",
        "Each JSON member also contains separate D1, D2, and D3 Q2/Q3 summaries and paired comparisons.",
        "",
    ]
    atomic_text(OUTPUT_MD, "\n".join(lines))
    print(json.dumps({"output": str(OUTPUT_JSON), "members": len(members)}, indent=2))


if __name__ == "__main__":
    main()
