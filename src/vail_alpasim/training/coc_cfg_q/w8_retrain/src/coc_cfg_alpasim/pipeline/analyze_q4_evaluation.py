#!/usr/bin/env python3
"""Strict paired Q4 Eval358 analysis against Q3 and prior baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from . import analyze_q_policy_evaluation as analysis
from . import evaluate_q4_policy as q4_adapter
import numpy as np

# The adapter mutates the shared STAGES dictionary imported by the analysis helpers.

Q3_EVAL_ROOT = Path(analysis.STAGES["q3"]["output"])
Q4_EVAL_ROOT = q4_adapter.DEFAULT_OUTPUT
ANALYSIS_SCHEMA = "nurec_gt_timed_command_q4_paired_eval358_analysis_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-ids", type=Path, default=analysis.DEFAULT_IDS)
    parser.add_argument("--evaluation", type=Path, default=Q4_EVAL_ROOT)
    parser.add_argument("--q3-evaluation", type=Path, default=Q3_EVAL_ROOT)
    parser.add_argument("--q2-evaluation", type=Path, default=analysis.Q2_EVAL_ROOT)
    parser.add_argument("--q1-evaluation", type=Path, default=analysis.Q1_EVAL_ROOT)
    parser.add_argument("--fixed-evaluation", type=Path, default=analysis.FIXED_EVAL_ROOT)
    return parser.parse_args()


def q4_contrast_pairs() -> list[tuple[str, str]]:
    """Put the prespecified Q4-vs-Q3 comparison first, then diagnostics."""

    return [
        ("q4", "q3"),
        ("q4", "q2"),
        ("q4", "q1"),
        *(("q4", baseline) for baseline in analysis.BASELINE_CONDITIONS),
        ("q3", "q2"),
        ("q3", "q1"),
        *(("q3", baseline) for baseline in analysis.BASELINE_CONDITIONS),
        ("q2", "q1"),
        *(("q2", baseline) for baseline in analysis.BASELINE_CONDITIONS),
    ]


def delta_cell(value: dict[str, Any]) -> str:
    return f"{value['mean_delta']:+.6f} [{value['ci95'][0]:+.6f}, {value['ci95'][1]:+.6f}]"


def render_markdown(payload: dict[str, Any]) -> str:
    base = analysis.render_markdown(payload).rstrip()
    primary = payload["paired_contrasts"]["q4_vs_q3"]
    lines = [
        base,
        "",
        "## Primary paired comparison: Q4 minus Q3",
        "",
        (
            "Each cell is mean delta [95% stratified-bootstrap CI]. For reward a positive value, "
            "for ADE/FDE a negative value is an improvement."
        ),
        "",
        "| scope | reward | ADE3 | ADE5 | FDE3 | FDE5 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, scope in (
        ("micro", "overall_micro"),
        ("command macro", "command_macro"),
        ("deployment 846/29/41", "deployment_weighted_846_29_41"),
    ):
        value = primary[scope]
        lines.append(
            f"| {label} | {delta_cell(value['reward'])} | "
            f"{delta_cell(value['ade3_m'])} | {delta_cell(value['ade5_m'])} | "
            f"{delta_cell(value['fde3_m'])} | {delta_cell(value['fde5_m'])} |"
        )
    lines.extend(
        [
            "",
            "## Q4 minus Q3 by command",
            "",
            "| command | reward | ADE3 | ADE5 | FDE3 | FDE5 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for command in analysis.COMMANDS:
        value = primary["by_command"][command]
        lines.append(
            f"| {command} | {delta_cell(value['reward'])} | "
            f"{delta_cell(value['ade3_m'])} | {delta_cell(value['ade5_m'])} | "
            f"{delta_cell(value['fde3_m'])} | {delta_cell(value['fde5_m'])} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            (
                "Eval358 is a development set already observed repeatedly in Q1/Q2/Q3. "
                "The D4/Q4 frozen contract records that Q4 was fixed, before the Q3 aggregate was read, as the "
                "mechanical next iteration with decay=0.4; even so, this Q4 result must not be "
                "read as an untouched confirmatory test."
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    ids = analysis.read_ids(args.scene_ids)
    if (
        args.scene_ids.resolve() != analysis.DEFAULT_IDS.resolve()
        or ids != analysis.read_ids(analysis.DEFAULT_IDS)
        or len(ids) != analysis.EXPECTED_SCENES
        or len(ids) != len(set(ids))
    ):
        raise RuntimeError("Q4 analysis requires the exact frozen Eval358 order")

    q1_root = analysis.ensure_jm_path(args.q1_evaluation)
    fixed_root = analysis.ensure_jm_path(args.fixed_evaluation)
    q2_root = analysis.ensure_jm_path(args.q2_evaluation)
    q3_root = analysis.ensure_jm_path(args.q3_evaluation)
    q4_root = analysis.ensure_jm_path(args.evaluation)
    if q4_root != Q4_EVAL_ROOT.resolve():
        raise RuntimeError("Q4 analysis output must be the canonical Q4 Eval358 root")

    q1_manifest, q1_manifest_hash = analysis.validate_q1_manifest(q1_root, ids)
    fixed_manifest, fixed_manifest_hash = analysis.validate_fixed_manifest(
        fixed_root, ids, q1_manifest, q1_manifest_hash
    )
    adaptive_roots = {"q2": q2_root, "q3": q3_root, "q4": q4_root}
    adaptive_manifests: dict[str, dict[str, Any]] = {}
    adaptive_manifest_hashes: dict[str, str] = {}
    for stage, root in adaptive_roots.items():
        manifest, manifest_hash = analysis.validate_policy_eval_manifest(
            stage, root, ids, q1_manifest, q1_manifest_hash
        )
        adaptive_manifests[stage] = manifest
        adaptive_manifest_hashes[stage] = manifest_hash

    frozen_protocol = q4_adapter.read_json(q4_adapter.FROZEN_PROTOCOL)
    expected_firewall = frozen_protocol.get("q4", {}).get("data_firewall")
    actual_firewall = adaptive_manifests["q4"].get("training_manifest", {}).get("data_firewall")
    if not isinstance(expected_firewall, dict) or actual_firewall != expected_firewall:
        raise RuntimeError("Q4 Eval358 training firewall differs from frozen protocol")
    adapter_provenance, adapter_provenance_hash = q4_adapter.validate_complete_adapter_provenance(
        q4_root
    )

    inventories = {
        "q1": analysis.validate_inventory(q1_root, ids),
        "fixed_extremes": analysis.validate_inventory(fixed_root, ids),
        **{stage: analysis.validate_inventory(root, ids) for stage, root in adaptive_roots.items()},
    }
    conditions = (
        *analysis.BASELINE_CONDITIONS,
        "q1",
        "q2",
        "q3",
        "q4",
    )
    scales = analysis.load_reward_scales()
    rows, discrepancy = analysis.load_joined_rows(
        ids,
        q1_root,
        fixed_root,
        adaptive_roots,
        q1_manifest,
        q1_manifest_hash,
        fixed_manifest,
        adaptive_manifests,
        conditions,
        scales,
    )
    performance = analysis.performance_scope(rows, conditions)
    labels = np.asarray([row["command"] for row in rows])
    draws = analysis.build_bootstrap_draws(labels)
    pairs = q4_contrast_pairs()
    contrasts = {
        f"{left}_vs_{right}": analysis.contrast_summary(rows, left, right, draws)
        for left, right in pairs
    }
    adaptive_conditions = ("q1", "q2", "q3", "q4")
    actions = {
        condition: analysis.policy_action_diagnostics(rows, condition)
        for condition in adaptive_conditions
    }
    action_pairs = [
        ("q2", "q1"),
        ("q3", "q2"),
        ("q3", "q1"),
        ("q4", "q3"),
        ("q4", "q2"),
        ("q4", "q1"),
    ]
    policy_firewalls = {
        stage: manifest.get("training_manifest", {}).get("data_firewall")
        for stage, manifest in adaptive_manifests.items()
    }
    payload = {
        "schema": ANALYSIS_SCHEMA,
        "status": "complete",
        "stage": "q4",
        "analysis_role": analysis.ANALYSIS_ROLE,
        "confirmatory_status": ("post_hoc_repeated_development_evaluation_not_untouched_test"),
        "interpretation_boundary": {
            "scene_overlap_with_train120": False,
            "eval358_previously_observed_for_q1_q2_q3": True,
            "fixed_w0p25_w2_selected_after_q1_action_review": True,
            "q4_protocol_timing": frozen_protocol.get("freeze_guard", {}).get("design_source"),
            "claim": (
                "Paired development comparison only. Do not describe Q4 or the "
                "post-hoc fixed endpoints as an untouched confirmatory result."
            ),
        },
        "scenes": len(rows),
        "seeds_per_scene": len(analysis.DIFFUSION_SEEDS),
        "inferential_unit": ("Scene; the two paired diffusion seeds are averaged within Scene"),
        "command_distribution": analysis.EXPECTED_COMMAND_COUNTS,
        "conditions": list(conditions),
        "primary_comparison": "q4_vs_q3",
        "performance": performance,
        "paired_contrasts": contrasts,
        "action_diagnostics": actions,
        "cross_policy_action_diagnostics": analysis.cross_policy_action_diagnostics(
            rows, action_pairs
        ),
        "trajectory_recalculation": {
            "status": "valid",
            "source": "saved raw 4 Hz prediction versus Scene.gt_trajectory_20",
            "stop_clamp": False,
            **discrepancy,
        },
        "bootstrap": {
            "samples": analysis.BOOTSTRAP_SAMPLES,
            "seed": analysis.BOOTSTRAP_SEED,
            "method": (
                "Scene bootstrap within command strata; micro retains 328/12/18, "
                "macro equally weights command means, deployment uses 846/29/41"
            ),
        },
        "lineage": {
            "eval_ids_sha256": analysis.sha256(analysis.DEFAULT_IDS),
            "protocol_sha256": analysis.sha256(analysis.PROTOCOL_PATH),
            "reward_scales_sha256": q1_manifest["reward_scales_sha256"],
            "q1_eval_manifest_sha256": q1_manifest_hash,
            "fixed_eval_manifest_sha256": fixed_manifest_hash,
            "adaptive_eval_manifest_sha256": adaptive_manifest_hashes,
            "scene_json_inventory_sha256": inventories,
            "policy_training_firewalls": policy_firewalls,
            "q4_adapter_provenance": adapter_provenance,
            "q4_adapter_provenance_sha256": adapter_provenance_hash,
            "analysis_adapter_sha256": analysis.sha256(Path(__file__).resolve()),
            "frozen_analysis_helpers_sha256": analysis.sha256(Path(analysis.__file__).resolve()),
        },
    }
    analysis.atomic_json(q4_root / "analysis.json", payload)
    analysis.atomic_text(q4_root / "analysis.md", render_markdown(payload))
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
