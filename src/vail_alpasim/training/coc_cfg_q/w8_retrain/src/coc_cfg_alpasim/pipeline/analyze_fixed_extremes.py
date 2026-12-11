"""Strictly merge fixed w=0.25/2 results with the completed Q1 Eval358."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from .common import (
    ACTION_VALUES,
    COMMANDS,
    DIFFUSION_SEEDS,
    EXPERIMENT_ROOT,
    atomic_json,
    read_ids,
    sha256,
)
from .evaluate_fixed_extremes import (
    ANALYSIS_ROLE,
    DEFAULT_IDS,
    DEFAULT_OUTPUT,
    Q1_EVAL_ROOT,
)
from .evaluate_fixed_extremes import (
    CONDITIONS as EXTREME_CONDITIONS,
)
from .evaluate_fixed_extremes import (
    FIXED_WEIGHTS as EXTREME_WEIGHTS,
)
from .evaluate_fixed_extremes import (
    MANIFEST_SCHEMA as EXTREME_MANIFEST_SCHEMA,
)
from .evaluate_fixed_extremes import (
    ROW_SCHEMA as EXTREME_ROW_SCHEMA,
)
from .evaluate_q1 import (
    CONDITIONS as Q1_CONDITIONS,
)
from .evaluate_q1 import (
    FIXED_WEIGHTS as Q1_FIXED_WEIGHTS,
)
from .evaluate_q1 import (
    MANIFEST_SCHEMA as Q1_MANIFEST_SCHEMA,
)
from .evaluate_q1 import (
    ROW_SCHEMA as Q1_ROW_SCHEMA,
)
from .train_q1 import TARGET_CONTRACT

BOOTSTRAP_SEED = 260904
BOOTSTRAP_SAMPLES = 5000
DEPLOYMENT_COUNTS = {"Go Straight": 846, "Turn Left": 29, "Turn Right": 41}
METRICS = ("reward", "ade3_m", "ade5_m", "fde3_m", "fde5_m")
CONDITIONS = (
    "prompt_only_w0",
    "fixed_w0p25",
    "fixed_w0p5",
    "default_w1",
    "fixed_w2",
    "q1",
)
FIXED_WEIGHTS = {**Q1_FIXED_WEIGHTS, **EXTREME_WEIGHTS}
CONTRAST_PAIRS = {
    "fixed_w0p25_vs_q1": ("fixed_w0p25", "q1"),
    "fixed_w2_vs_q1": ("fixed_w2", "q1"),
    "fixed_w0p25_vs_fixed_w0p5": ("fixed_w0p25", "fixed_w0p5"),
    "fixed_w0p25_vs_default_w1": ("fixed_w0p25", "default_w1"),
    "fixed_w2_vs_fixed_w0p5": ("fixed_w2", "fixed_w0p5"),
    "fixed_w2_vs_default_w1": ("fixed_w2", "default_w1"),
}
UNTOUCHED_IDS = EXPERIMENT_ROOT / "splits" / "eval288_post_selection_untouched.txt"
UNTOUCHED_AUDIT = EXPERIMENT_ROOT / "outputs" / "eval288_post_selection_untouched_audit.json"


def atomic_text(path: Path, value: str) -> None:
    temporary = path.parent / f".{path.name}.tmp-{os.getpid()}"
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def validate_rollouts(
    scene_id: str,
    conditions: dict[str, list[dict[str, Any]]],
    expected_conditions: tuple[str, ...],
) -> None:
    if set(conditions) != set(expected_conditions):
        raise RuntimeError(f"condition mismatch: {scene_id}")
    for condition in expected_conditions:
        rollouts = conditions[condition]
        if [int(row["seed"]) for row in rollouts] != list(DIFFUSION_SEEDS):
            raise RuntimeError(f"seed pairing mismatch: {scene_id}/{condition}")
        for rollout in rollouts:
            weights = np.asarray(rollout["selected_weights"], dtype=np.float64)
            trajectory = np.asarray(rollout["trajectory_4hz_xy_m"], dtype=np.float64)
            metrics = rollout["metrics"]
            numeric = np.asarray(
                [
                    float(rollout["reward"]),
                    float(metrics["reward"]),
                    float(metrics["normalized_cost"]),
                    *[float(metrics[key]) for key in METRICS if key != "reward"],
                ]
            )
            if weights.shape != (10,) or trajectory.shape != (20, 2):
                raise RuntimeError(f"rollout shape mismatch: {scene_id}/{condition}")
            if condition in FIXED_WEIGHTS and not np.allclose(
                weights, FIXED_WEIGHTS[condition], atol=0.0, rtol=0.0
            ):
                raise RuntimeError(f"fixed weight mismatch: {scene_id}/{condition}")
            if (
                condition == "q1"
                and not np.isin(weights, np.asarray(ACTION_VALUES, dtype=np.float64)).all()
            ):
                raise RuntimeError(f"Q1 action support mismatch: {scene_id}")
            if not np.isfinite(numeric).all() or not np.isfinite(trajectory).all():
                raise RuntimeError(f"non-finite rollout: {scene_id}/{condition}")
            if not (
                np.isclose(numeric[0], numeric[1], atol=1e-12, rtol=0.0)
                and np.isclose(numeric[0], -numeric[2], atol=1e-12, rtol=0.0)
            ):
                raise RuntimeError(f"reward arithmetic mismatch: {scene_id}/{condition}")


def summarize(rollouts: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "reward": float(np.mean([row["reward"] for row in rollouts])),
        **{
            metric: float(np.mean([row["metrics"][metric] for row in rollouts]))
            for metric in METRICS
            if metric != "reward"
        },
    }


def aggregate(rows: list[dict[str, Any]], condition: str) -> dict[str, float]:
    return {
        metric: float(np.mean([row["summary"][condition][metric] for row in rows]))
        for metric in METRICS
    }


def stratified_ci(values: np.ndarray, labels: np.ndarray) -> list[float]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    strata = [
        indices for command in COMMANDS if len(indices := np.flatnonzero(labels == command)) > 0
    ]
    if not strata:
        raise ValueError("bootstrap received no Scene")
    samples = np.empty(BOOTSTRAP_SAMPLES, dtype=np.float64)
    for index in range(BOOTSTRAP_SAMPLES):
        selected = np.concatenate(
            [rng.choice(stratum, size=len(stratum), replace=True) for stratum in strata]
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
                np.mean(values > 0.0) if metric == "reward" else np.mean(values < 0.0)
            ),
        }
    return result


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
    deployment = {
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
    by_command_contrasts = {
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
        "deployment_weighted_846_29_41": deployment,
        "paired_contrasts": contrasts,
        "paired_contrasts_by_command": by_command_contrasts,
    }


def main() -> None:
    ids = read_ids(DEFAULT_IDS)
    q1_manifest_path = Q1_EVAL_ROOT / "manifest.json"
    fixed_manifest_path = DEFAULT_OUTPUT / "manifest.json"
    q1_manifest = json.loads(q1_manifest_path.read_text(encoding="utf-8"))
    fixed_manifest = json.loads(fixed_manifest_path.read_text(encoding="utf-8"))
    q1_manifest_hash = sha256(q1_manifest_path)
    if not (
        q1_manifest.get("schema") == Q1_MANIFEST_SCHEMA
        and q1_manifest.get("status") == "complete"
        and int(q1_manifest.get("complete", -1)) == len(ids)
        and int(q1_manifest.get("errors", -1)) == 0
        and tuple(q1_manifest.get("conditions", [])) == Q1_CONDITIONS
        and tuple(q1_manifest.get("seeds", [])) == DIFFUSION_SEEDS
        and q1_manifest.get("eval_ids_sha256") == sha256(DEFAULT_IDS)
        and q1_manifest.get("q1_target_contract") == TARGET_CONTRACT
    ):
        raise RuntimeError("Q1 Eval358 manifest contract mismatch")
    if not (
        fixed_manifest.get("schema") == EXTREME_MANIFEST_SCHEMA
        and fixed_manifest.get("status") == "complete"
        and int(fixed_manifest.get("complete", -1)) == len(ids)
        and int(fixed_manifest.get("errors", -1)) == 0
        and tuple(fixed_manifest.get("conditions", [])) == EXTREME_CONDITIONS
        and fixed_manifest.get("fixed_weights") == EXTREME_WEIGHTS
        and fixed_manifest.get("analysis_role") == ANALYSIS_ROLE
        and tuple(fixed_manifest.get("seeds", [])) == DIFFUSION_SEEDS
        and fixed_manifest.get("eval_ids_sha256") == sha256(DEFAULT_IDS)
        and fixed_manifest.get("reference_q1_eval_manifest_sha256") == q1_manifest_hash
        and fixed_manifest.get("reference_q1_checkpoint_sha256")
        == q1_manifest.get("checkpoint_sha256")
        and fixed_manifest.get("reward_scales_sha256") == q1_manifest.get("reward_scales_sha256")
        and fixed_manifest.get("protocol_sha256") == q1_manifest.get("protocol_sha256")
    ):
        raise RuntimeError("fixed-extremes Eval358 manifest contract mismatch")

    rows: list[dict[str, Any]] = []
    for scene_id in ids:
        q1_path = Q1_EVAL_ROOT / "scenes" / f"{scene_id}.json"
        fixed_path = DEFAULT_OUTPUT / "scenes" / f"{scene_id}.json"
        q1_row = json.loads(q1_path.read_text(encoding="utf-8"))
        fixed_row = json.loads(fixed_path.read_text(encoding="utf-8"))
        q1_contract = q1_manifest["source_contract"][scene_id]["contract"]
        fixed_contract = fixed_manifest["source_contract"][scene_id]["contract"]
        if not (
            q1_row.get("schema") == Q1_ROW_SCHEMA
            and q1_row.get("scene_id") == scene_id
            and q1_row.get("contract") == q1_contract
            and fixed_row.get("schema") == EXTREME_ROW_SCHEMA
            and fixed_row.get("status") == "complete"
            and fixed_row.get("scene_id") == scene_id
            and fixed_row.get("contract") == fixed_contract
            and fixed_contract.get("reference_q1_source_contract") == q1_contract
            and fixed_contract.get("reference_q1_eval_manifest_sha256") == q1_manifest_hash
        ):
            raise RuntimeError(f"paired Scene contract mismatch: {scene_id}")
        for key in ("command", "nav_text", "coc_text", "raw_perplexity"):
            if q1_row.get(key) != fixed_row.get(key):
                raise RuntimeError(f"paired Scene field mismatch: {scene_id}/{key}")
        validate_rollouts(scene_id, q1_row["conditions"], Q1_CONDITIONS)
        validate_rollouts(scene_id, fixed_row["conditions"], EXTREME_CONDITIONS)
        combined = {**q1_row["conditions"], **fixed_row["conditions"]}
        rows.append(
            {
                "scene_id": scene_id,
                "command": str(q1_row["command"]),
                "summary": {condition: summarize(combined[condition]) for condition in CONDITIONS},
            }
        )

    full = performance_scope(rows)
    untouched_ids = read_ids(UNTOUCHED_IDS)
    untouched_audit = json.loads(UNTOUCHED_AUDIT.read_text(encoding="utf-8"))
    if not (
        len(untouched_ids) == 288
        and set(untouched_ids).issubset(ids)
        and untouched_audit.get("status") == "frozen"
        and untouched_audit.get("untouched", {}).get("split_sha256") == sha256(UNTOUCHED_IDS)
    ):
        raise RuntimeError("untouched Eval288 contract mismatch")
    by_id = {row["scene_id"]: row for row in rows}
    untouched = performance_scope([by_id[scene_id] for scene_id in untouched_ids])
    untouched.update(
        {
            "role": (
                "previously frozen post-lambda-selection sensitivity subset; "
                "not untouched for this post-hoc fixed-extremes comparison"
            ),
            "split_sha256": sha256(UNTOUCHED_IDS),
            "audit_sha256": sha256(UNTOUCHED_AUDIT),
        }
    )
    ranking = sorted(
        (
            {"condition": condition, **metrics}
            for condition, metrics in full["overall_micro"].items()
        ),
        key=lambda row: row["reward"],
        reverse=True,
    )
    payload = {
        "schema": "nurec_gt_timed_command_fixed_extremes_merged_q1_analysis_v1",
        "status": "complete",
        "inferential_unit": "Scene; two paired diffusion seeds averaged within Scene",
        "analysis_role": ANALYSIS_ROLE,
        "confirmatory_status": (
            "exploratory_only; w=0.25 and w=2.0 were selected after reviewing "
            "Q1 Eval358 action distributions"
        ),
        "conditions": list(CONDITIONS),
        "full_eval358": full,
        "untouched_eval288_sensitivity": untouched,
        "overall_reward_ranking": ranking,
        "bootstrap": {
            "samples": BOOTSTRAP_SAMPLES,
            "seed": BOOTSTRAP_SEED,
            "method": "Scene bootstrap within command strata",
        },
        "q1_eval_manifest_sha256": q1_manifest_hash,
        "fixed_eval_manifest_sha256": sha256(fixed_manifest_path),
        "analysis_implementation_sha256": sha256(Path(__file__).resolve()),
    }
    atomic_json(DEFAULT_OUTPUT / "analysis.json", payload)

    overall = full["overall_micro"]
    lines = [
        "# Fixed w=0.25 / w=2 merged Eval358 analysis",
        "",
        "Reuses the existing Q1 Eval358 cache and strict-paired-merges only the new fixed-extremes results.",
        "",
        (
            "Caution: w=0.25 and w=2.0 were chosen after looking at the Q1 Eval358 action distribution. "
            "This comparison is therefore a post-hoc exploratory analysis, and for this comparison Eval288 below is "
            "not an untouched confirmatory set either."
        ),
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
            "## Paired reward contrasts",
            "",
            "A positive Δreward means the left condition in the table is better.",
            "",
            "| contrast | mean Δreward | 95% CI | improved scenes |",
            "|---|---:|---:|---:|",
        ]
    )
    for name, value in full["paired_contrasts"].items():
        reward = value["reward"]
        lines.append(
            f"| {name} | {reward['mean_delta']:+.6f} | "
            f"[{reward['ci95'][0]:+.6f}, {reward['ci95'][1]:+.6f}] | "
            f"{reward['improved_fraction']:.3f} |"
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
            value = full["by_command"][command][condition]
            lines.append(
                f"| {command} | {condition} | {value['reward']:.6f} | "
                f"{value['ade3_m']:.4f} | {value['ade5_m']:.4f} | "
                f"{value['fde3_m']:.4f} | {value['fde5_m']:.4f} |"
            )
    lines.extend(
        [
            "",
            "## Eval288 sensitivity (not untouched for this post-hoc comparison)",
            "",
            "| contrast | mean Δreward | 95% CI | improved scenes |",
            "|---|---:|---:|---:|",
        ]
    )
    for name, value in untouched["paired_contrasts"].items():
        reward = value["reward"]
        lines.append(
            f"| {name} | {reward['mean_delta']:+.6f} | "
            f"[{reward['ci95'][0]:+.6f}, {reward['ci95'][1]:+.6f}] | "
            f"{reward['improved_fraction']:.3f} |"
        )
    atomic_text(DEFAULT_OUTPUT / "analysis.md", "\n".join(lines) + "\n")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
