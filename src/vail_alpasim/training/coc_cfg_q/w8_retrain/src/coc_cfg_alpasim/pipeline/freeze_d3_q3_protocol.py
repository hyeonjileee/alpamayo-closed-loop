#!/usr/bin/env python3
"""Freeze the Q2-eval/D3/Q3 protocol before reading Q2 Eval358 results."""

from __future__ import annotations

import json
from typing import Any

from .capture_d3 import (
    D3_CONTRACT,
    DEFAULT_D1,
    DEFAULT_D2,
    DEFAULT_IDS,
    DEFAULT_Q2,
    FROZEN_PROTOCOL_PATH,
    FROZEN_PROTOCOL_SCHEMA,
    REWARD_SCALES,
    frozen_implementation_hashes,
    frozen_protocol_bindings,
    load_q2_lineage,
)
from .common import (
    DIFFUSION_SEEDS,
    EXPERIMENT_ROOT,
    NUM_STEPS,
    PROTOCOL_PATH,
    atomic_json,
    ensure_jm_path,
    sha256,
    utc_now,
)
from .train_q1 import TARGET_CONTRACT
from .train_q3 import (
    CHECKPOINT_SELECTION,
    DATA_FIREWALL,
    EPOCH0_FALLBACK,
    OBJECTIVE_CONTRACT,
)

Q2_EVALUATION = EXPERIMENT_ROOT / "outputs" / "evaluation_q2_anchor0p5_lambda0p01"
EXPECTED_EVAL_COMMAND_COUNTS = {
    "Go Straight": 328,
    "Turn Left": 12,
    "Turn Right": 18,
}


def frozen_payload() -> dict[str, Any]:
    q2_lineage = load_q2_lineage(DEFAULT_Q2, DEFAULT_D2, DEFAULT_D1)
    bindings = frozen_protocol_bindings(q2_lineage)
    return {
        "schema": FROZEN_PROTOCOL_SCHEMA,
        "status": "frozen",
        **bindings,
        "d3_contract": D3_CONTRACT,
        "q3": {
            "objective_contract": OBJECTIVE_CONTRACT,
            "target_contract": TARGET_CONTRACT,
            "checkpoint_selection": CHECKPOINT_SELECTION,
            "epoch0_fallback": EPOCH0_FALLBACK,
            "data_firewall": DATA_FIREWALL,
        },
        "q2_eval358": {
            "analysis_role": "post_hoc development evaluation; Eval358 was already used for Q1 selection",
            "scene_ids": str((EXPERIMENT_ROOT / "splits" / "eval358.txt").resolve()),
            "scene_ids_sha256": sha256(EXPERIMENT_ROOT / "splits" / "eval358.txt"),
            "scenes": 358,
            "command_counts": EXPECTED_EVAL_COMMAND_COUNTS,
            "diffusion_seeds": list(DIFFUSION_SEEDS),
            "diffusion_steps": NUM_STEPS,
            "policy": "raw unpenalized four-member Q2 ensemble argmax",
            "inference_action_penalty": 0.0,
            "trajectory": "raw 4 Hz 5 s trajectory; no stop-clamp",
            "analysis": (
                "paired Q2 vs Q1 and fixed w in {0,0.25,0.5,1,2}; micro, "
                "command, command-macro, deployment-weighted; command-stratified "
                "Scene bootstrap 5000"
            ),
        },
        "data_firewall": DATA_FIREWALL,
        "freeze_guard": {
            "rule": "freeze all D3/Q3 contracts and implementation hashes before reading Q2 Eval358 results",
            "q2_eval_scene_rows_present_at_initial_freeze": 0,
            "q2_eval_results_used_to_design_d3_or_q3": False,
            "protocol_path": str(PROTOCOL_PATH.resolve()),
            "reward_scales_path": str(REWARD_SCALES.resolve()),
            "train_scene_ids_path": str(DEFAULT_IDS.resolve()),
        },
        "implementation_sha256": frozen_implementation_hashes(),
    }


def main() -> None:
    output = ensure_jm_path(FROZEN_PROTOCOL_PATH)
    payload = frozen_payload()
    if output.is_file():
        existing = json.loads(output.read_text(encoding="utf-8"))
        existing_without_time = {
            key: value for key, value in existing.items() if key != "frozen_at"
        }
        if existing_without_time != payload:
            raise RuntimeError(
                "existing frozen D3/Q3 protocol differs from current inputs or code; "
                "refusing to overwrite it"
            )
        print(json.dumps(existing, indent=2), flush=True)
        return

    scene_dir = Q2_EVALUATION / "scenes"
    existing_q2_rows = list(scene_dir.glob("*.json")) if scene_dir.is_dir() else []
    if existing_q2_rows:
        raise RuntimeError(
            "Q2 Eval358 Scene rows already exist; refusing an after-the-fact protocol freeze"
        )
    payload["frozen_at"] = utc_now()
    atomic_json(output, payload)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
