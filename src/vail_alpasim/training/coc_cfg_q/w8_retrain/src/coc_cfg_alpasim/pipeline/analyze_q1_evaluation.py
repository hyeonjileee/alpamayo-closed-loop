"""Analyze paired Q1, prompt-only, and fixed-weight Eval358 results."""

from __future__ import annotations

import json
import os
from collections import Counter
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from .common import (
    ACTION_VALUES,
    COMMANDS,
    DIFFUSION_SEEDS,
    atomic_json,
    read_ids,
    sha256,
)
from .evaluate_q1 import (
    CONDITIONS,
    DEFAULT_IDS,
    DEFAULT_OUTPUT,
    FIXED_WEIGHTS,
    MANIFEST_SCHEMA,
    ROW_SCHEMA,
)
from .train_q1 import TARGET_CONTRACT

BOOTSTRAP_SEED = 260904
BOOTSTRAP_SAMPLES = 5000
DEPLOYMENT_COUNTS = {"Go Straight": 846, "Turn Left": 29, "Turn Right": 41}
METRICS = ("reward", "ade3_m", "ade5_m", "fde3_m", "fde5_m")
CONTRAST_PAIRS = {
    "q1_vs_prompt_only_w0": ("q1", "prompt_only_w0"),
    "q1_vs_fixed_w0p5": ("q1", "fixed_w0p5"),
    "q1_vs_default_w1": ("q1", "default_w1"),
    "fixed_w0p5_vs_default_w1": ("fixed_w0p5", "default_w1"),
}


def validate_rollouts(row: dict[str, Any]) -> None:
    for condition in CONDITIONS:
        rollouts = row["conditions"][condition]
        if [int(item["seed"]) for item in rollouts] != list(DIFFUSION_SEEDS):
            raise RuntimeError(f"seed pairing mismatch: {row['scene_id']} {condition}")
        for rollout in rollouts:
            weights = np.asarray(rollout["selected_weights"], dtype=np.float64)
            trajectory = np.asarray(rollout["trajectory_4hz_xy_m"], dtype=np.float64)
            metrics = rollout["metrics"]
            if weights.shape != (10,) or trajectory.shape != (20, 2):
                raise RuntimeError(f"rollout shape mismatch: {row['scene_id']} {condition}")
            if condition in FIXED_WEIGHTS:
                if not np.allclose(weights, FIXED_WEIGHTS[condition], atol=0, rtol=0):
                    raise RuntimeError(f"fixed-weight mismatch: {row['scene_id']} {condition}")
            elif not np.isin(weights, np.asarray(ACTION_VALUES)).all():
                raise RuntimeError(f"Q action support mismatch: {row['scene_id']}")
            numeric = np.asarray(
                [
                    float(rollout["reward"]),
                    float(metrics["reward"]),
                    float(metrics["normalized_cost"]),
                    *[float(metrics[name]) for name in METRICS if name != "reward"],
                ],
                dtype=np.float64,
            )
            if not np.isfinite(numeric).all() or not np.isfinite(trajectory).all():
                raise RuntimeError(f"non-finite rollout value: {row['scene_id']} {condition}")
            if not (
                np.isclose(numeric[0], numeric[1], atol=1e-12, rtol=0)
                and np.isclose(numeric[0], -numeric[2], atol=1e-12, rtol=0)
            ):
                raise RuntimeError(f"reward arithmetic mismatch: {row['scene_id']} {condition}")


def atomic_text(path: Path, value: str) -> None:
    temporary = path.parent / f".{path.name}.tmp-{os.getpid()}"
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def summarize_rollouts(rollouts: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "reward": float(np.mean([row["reward"] for row in rollouts])),
        **{
            metric: float(np.mean([row["metrics"][metric] for row in rollouts]))
            for metric in METRICS
            if metric != "reward"
        },
        "selected_weights": [
            float(weight) for row in rollouts for weight in row["selected_weights"]
        ],
    }


def stratified_ci(values: np.ndarray, labels: np.ndarray) -> list[float]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    groups = [group for command in COMMANDS if len(group := np.flatnonzero(labels == command)) > 0]
    if not groups:
        raise ValueError("bootstrap received no Scene")
    samples = np.empty(BOOTSTRAP_SAMPLES, dtype=np.float64)
    for index in range(BOOTSTRAP_SAMPLES):
        selected = np.concatenate(
            [rng.choice(group, size=len(group), replace=True) for group in groups]
        )
        samples[index] = values[selected].mean()
    return [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]


def paired(rows: list[dict[str, Any]], left: str, right: str) -> dict[str, Any]:
    labels = np.asarray([row["command"] for row in rows])
    result: dict[str, Any] = {}
    for metric in METRICS:
        values = np.asarray(
            [row["summary"][left][metric] - row["summary"][right][metric] for row in rows],
            dtype=np.float64,
        )
        result[metric] = {
            "mean_delta": float(values.mean()),
            "median_delta": float(np.median(values)),
            "ci95": stratified_ci(values, labels),
            "improved_fraction": float(
                np.mean(values > 0) if metric == "reward" else np.mean(values < 0)
            ),
        }
    return result


def aggregate(rows: list[dict[str, Any]], condition: str) -> dict[str, float]:
    return {
        metric: float(np.mean([row["summary"][condition][metric] for row in rows]))
        for metric in METRICS
    }


def rollout_selection_diagnostics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rollouts = [rollout for row in rows for rollout in row["conditions"]["q1"]]
    sequences = [
        tuple(float(weight) for weight in rollout["selected_weights"]) for rollout in rollouts
    ]
    switch_counts = np.asarray(
        [sum(left != right for left, right in pairwise(sequence)) for sequence in sequences],
        dtype=np.float64,
    )
    pair_agreement = np.asarray(
        [
            np.mean(
                np.asarray(row["conditions"]["q1"][0]["selected_weights"])
                == np.asarray(row["conditions"]["q1"][1]["selected_weights"])
            )
            for row in rows
        ],
        dtype=np.float64,
    )
    sequence_counts = Counter(
        ",".join(format(weight, "g") for weight in sequence) for sequence in sequences
    )
    return {
        "rollouts": len(rollouts),
        "constant_weight_rollout_fraction": float(
            np.mean([len(set(sequence)) == 1 for sequence in sequences])
        ),
        "mean_switches_per_10_step_rollout": float(switch_counts.mean()),
        "median_switches_per_10_step_rollout": float(np.median(switch_counts)),
        "exact_sequence_seed_pair_agreement_fraction": float(
            np.mean(np.isclose(pair_agreement, 1.0))
        ),
        "mean_per_step_seed_pair_agreement": float(pair_agreement.mean()),
        "top_sequences": dict(sequence_counts.most_common(10)),
    }


def performance_scope(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("performance scope is empty")
    by_command: dict[str, dict[str, dict[str, float]]] = {}
    for command in COMMANDS:
        selected = [row for row in rows if row["command"] == command]
        if not selected:
            raise ValueError(f"performance scope has no {command} Scene")
        by_command[command] = {
            condition: aggregate(selected, condition) for condition in CONDITIONS
        }
    overall = {condition: aggregate(rows, condition) for condition in CONDITIONS}
    macro = {
        condition: {
            metric: float(np.mean([by_command[command][condition][metric] for command in COMMANDS]))
            for metric in METRICS
        }
        for condition in CONDITIONS
    }
    deployment_total = sum(DEPLOYMENT_COUNTS.values())
    deployment_weighted = {
        condition: {
            metric: float(
                sum(
                    DEPLOYMENT_COUNTS[command] * by_command[command][condition][metric]
                    for command in COMMANDS
                )
                / deployment_total
            )
            for metric in METRICS
        }
        for condition in CONDITIONS
    }
    contrasts = {name: paired(rows, left, right) for name, (left, right) in CONTRAST_PAIRS.items()}
    command_contrasts = {
        command: {
            name: paired(selected, left, right) for name, (left, right) in CONTRAST_PAIRS.items()
        }
        for command in COMMANDS
        if (selected := [row for row in rows if row["command"] == command])
    }
    return {
        "scenes": len(rows),
        "command_distribution": dict(Counter(row["command"] for row in rows)),
        "overall_micro": overall,
        "by_command": by_command,
        "command_macro": macro,
        "deployment_weighted_846_29_41": deployment_weighted,
        "paired_contrasts": contrasts,
        "paired_contrasts_by_command": command_contrasts,
    }


def main() -> None:
    ids = read_ids(DEFAULT_IDS)
    manifest_path = DEFAULT_OUTPUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not (
        manifest.get("schema") == MANIFEST_SCHEMA
        and manifest.get("status") == "complete"
        and manifest.get("requested") == len(ids)
        and manifest.get("complete") == len(ids)
        and manifest.get("errors") == 0
        and tuple(manifest.get("conditions", [])) == CONDITIONS
        and manifest.get("eval_ids_sha256") == sha256(DEFAULT_IDS)
        and manifest.get("q1_target_contract") == TARGET_CONTRACT
        and manifest.get("inference_action_penalty") == 0.0
    ):
        raise RuntimeError("Eval358 manifest contract mismatch")

    rows: list[dict[str, Any]] = []
    for scene_id in ids:
        path = DEFAULT_OUTPUT / "scenes" / f"{scene_id}.json"
        row = json.loads(path.read_text(encoding="utf-8"))
        source_contract = manifest["source_contract"][scene_id]["contract"]
        if not (
            row.get("schema") == ROW_SCHEMA
            and row.get("scene_id") == scene_id
            and row.get("contract") == source_contract
            and set(row.get("conditions", {})) == set(CONDITIONS)
        ):
            raise RuntimeError(f"Scene evaluation contract mismatch: {scene_id}")
        validate_rollouts(row)
        row["summary"] = {
            condition: summarize_rollouts(row["conditions"][condition]) for condition in CONDITIONS
        }
        rows.append(row)

    full = performance_scope(rows)
    by_command = full["by_command"]
    overall = full["overall_micro"]
    macro = full["command_macro"]
    deployment_weighted = full["deployment_weighted_846_29_41"]
    contrasts = full["paired_contrasts"]
    command_contrasts = full["paired_contrasts_by_command"]

    q_weights = [weight for row in rows for weight in row["summary"]["q1"]["selected_weights"]]
    selection = {
        "overall": {
            "count": len(q_weights),
            "mean": float(np.mean(q_weights)),
            "distribution": dict(Counter(map(str, q_weights))),
            "extreme_fraction": float(
                np.mean(np.isclose(q_weights, 0.25) | np.isclose(q_weights, 2.0))
            ),
            "anchor0p5_fraction": float(np.mean(np.isclose(q_weights, 0.5))),
        },
        "by_command": {},
        "by_diffusion_step": {},
        "rollout_diagnostics": rollout_selection_diagnostics(rows),
    }
    for command in COMMANDS:
        values = [
            weight
            for row in rows
            if row["command"] == command
            for weight in row["summary"]["q1"]["selected_weights"]
        ]
        selection["by_command"][command] = {
            "count": len(values),
            "mean": float(np.mean(values)),
            "distribution": dict(Counter(map(str, values))),
            "extreme_fraction": float(np.mean(np.isclose(values, 0.25) | np.isclose(values, 2.0))),
            "anchor0p5_fraction": float(np.mean(np.isclose(values, 0.5))),
        }
    for step in range(10):
        values = [
            float(rollout["selected_weights"][step])
            for row in rows
            for rollout in row["conditions"]["q1"]
        ]
        selection["by_diffusion_step"][str(step)] = {
            "count": len(values),
            "mean": float(np.mean(values)),
            "distribution": dict(Counter(map(str, values))),
        }

    payload = {
        "schema": "nurec_gt_timed_command_q1_eval_analysis_v1",
        "status": "complete",
        "scenes": len(rows),
        "seeds_per_scene": 2,
        "inferential_unit": "Scene; two diffusion seeds averaged within Scene",
        "command_distribution": dict(Counter(row["command"] for row in rows)),
        "condition_semantics": manifest["condition_semantics"],
        "overall_micro": overall,
        "by_command": by_command,
        "command_macro": macro,
        "deployment_weighted_846_29_41": deployment_weighted,
        "paired_contrasts": contrasts,
        "paired_contrasts_by_command": command_contrasts,
        "q1_selection": selection,
        "bootstrap": {
            "samples": BOOTSTRAP_SAMPLES,
            "seed": BOOTSTRAP_SEED,
            "method": "Scene bootstrap within command strata; original Eval358 counts retained",
        },
        "evaluation_manifest_sha256": sha256(manifest_path),
        "analysis_implementation_sha256": sha256(Path(__file__).resolve()),
    }
    atomic_json(DEFAULT_OUTPUT / "analysis.json", payload)

    lines = [
        "# Command-conditioned NuRec Q1 Eval358",
        "",
        "`prompt_only_w0` keeps the route command in the prompt and sets only the forced-CoC velocity contribution to 0.",
        "",
        "## Overall micro mean",
        "",
        "| condition | reward ↑ | ADE3 ↓ | ADE5 ↓ | FDE3 ↓ | FDE5 ↓ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        value = overall[condition]
        lines.append(
            f"| {condition} | {value['reward']:.6f} | {value['ade3_m']:.4f} | "
            f"{value['ade5_m']:.4f} | {value['fde3_m']:.4f} | {value['fde5_m']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Command-wise",
            "",
            "| command | condition | reward ↑ | ADE3 ↓ | ADE5 ↓ | FDE3 ↓ | FDE5 ↓ |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for command in COMMANDS:
        for condition in CONDITIONS:
            value = by_command[command][condition]
            lines.append(
                f"| {command} | {condition} | {value['reward']:.6f} | "
                f"{value['ade3_m']:.4f} | {value['ade5_m']:.4f} | "
                f"{value['fde3_m']:.4f} | {value['fde5_m']:.4f} |"
            )
    lines.extend(
        [
            "",
            "## Aggregate views",
            "",
            "| aggregation | condition | reward ↑ | ADE3 ↓ | ADE5 ↓ | FDE3 ↓ | FDE5 ↓ |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for label, values in (
        ("equal-command macro", macro),
        ("deployment-weighted 846/29/41", deployment_weighted),
    ):
        for condition in CONDITIONS:
            value = values[condition]
            lines.append(
                f"| {label} | {condition} | {value['reward']:.6f} | "
                f"{value['ade3_m']:.4f} | {value['ade5_m']:.4f} | "
                f"{value['fde3_m']:.4f} | {value['fde5_m']:.4f} |"
            )
    lines.extend(
        [
            "",
            "## Paired reward contrasts",
            "",
            "| contrast | mean Δreward | 95% CI | improved scenes |",
            "|---|---:|---:|---:|",
        ]
    )
    for name, value in contrasts.items():
        reward = value["reward"]
        lines.append(
            f"| {name} | {reward['mean_delta']:+.6f} | "
            f"[{reward['ci95'][0]:+.6f}, {reward['ci95'][1]:+.6f}] | "
            f"{reward['improved_fraction']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Command-wise Q1 paired reward contrasts",
            "",
            "| command | contrast | mean Δreward | 95% CI | improved scenes |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for command in COMMANDS:
        for name, value in command_contrasts[command].items():
            reward = value["reward"]
            lines.append(
                f"| {command} | {name} | {reward['mean_delta']:+.6f} | "
                f"[{reward['ci95'][0]:+.6f}, {reward['ci95'][1]:+.6f}] | "
                f"{reward['improved_fraction']:.3f} |"
            )
    lines.extend(
        [
            "",
            "## Q1 action distribution",
            "",
            f"- Overall: `{selection['overall']['distribution']}`",
        ]
    )
    for command in COMMANDS:
        lines.append(f"- {command}: `{selection['by_command'][command]['distribution']}`")
    diagnostics = selection["rollout_diagnostics"]
    lines.extend(
        [
            "",
            "### Rollout adaptivity diagnostics",
            "",
            f"- Constant-weight rollout fraction: `{diagnostics['constant_weight_rollout_fraction']:.4f}`",
            f"- Mean switches per 10-step rollout: `{diagnostics['mean_switches_per_10_step_rollout']:.4f}`",
            f"- Exact two-seed sequence agreement: `{diagnostics['exact_sequence_seed_pair_agreement_fraction']:.4f}`",
            f"- Mean per-step two-seed action agreement: `{diagnostics['mean_per_step_seed_pair_agreement']:.4f}`",
            f"- Most common sequences: `{diagnostics['top_sequences']}`",
        ]
    )
    lines.extend(
        [
            "",
            "### By diffusion step",
            "",
            "| step | mean w | distribution |",
            "|---:|---:|---|",
        ]
    )
    for step, value in selection["by_diffusion_step"].items():
        lines.append(f"| {step} | {value['mean']:.4f} | `{value['distribution']}` |")
    atomic_text(DEFAULT_OUTPUT / "analysis.md", "\n".join(lines) + "\n")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
