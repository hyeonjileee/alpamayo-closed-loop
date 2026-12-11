"""Freeze the exact D4/Q4 protocol and code before any D4 capture."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .capture_d4 import (
    D4_CONTRACT,
    DEFAULT_D1,
    DEFAULT_D2,
    DEFAULT_D3,
    DEFAULT_IDS,
    DEFAULT_OUTPUT,
    DEFAULT_Q3,
    FROZEN_PROTOCOL_PATH,
    FROZEN_PROTOCOL_SCHEMA,
    REWARD_SCALES,
    frozen_implementation_hashes,
    frozen_protocol_bindings,
    load_q3_lineage,
)
from .common import PROTOCOL_PATH, atomic_json, ensure_jm_path, utc_now
from .train_q1 import TARGET_CONTRACT
from .train_q4 import (
    CHECKPOINT_SELECTION,
    DATA_FIREWALL,
    EPOCH0_FALLBACK,
    OBJECTIVE_CONTRACT,
)


def frozen_payload() -> dict[str, Any]:
    """Build a content-addressed D4/Q4 contract from validated train artifacts."""

    q3_lineage = load_q3_lineage(DEFAULT_Q3, DEFAULT_D3, DEFAULT_D2, DEFAULT_D1)
    return {
        "schema": FROZEN_PROTOCOL_SCHEMA,
        "status": "frozen",
        **frozen_protocol_bindings(q3_lineage),
        "d4_contract": D4_CONTRACT,
        "q4": {
            "objective_contract": OBJECTIVE_CONTRACT,
            "target_contract": TARGET_CONTRACT,
            "checkpoint_selection": CHECKPOINT_SELECTION,
            "epoch0_fallback": EPOCH0_FALLBACK,
            "data_firewall": DATA_FIREWALL,
        },
        "data_firewall": DATA_FIREWALL,
        "freeze_guard": {
            "rule": "freeze all D4/Q4 contracts and implementation hashes before the first D4 row",
            "d4_rows_present_at_freeze": 0,
            "q3_eval_status_at_freeze": "deferred_until_q4_complete",
            "q3_eval_metrics_used_to_tune_d4_or_q4": False,
            "design_source": (
                "W8 Q1-Q4 training requested before new Eval358 evaluation; "
                "decay=0.4 and all other hyperparameters inherited before aggregate "
                "Q3 metrics were read"
            ),
            "protocol_path": str(PROTOCOL_PATH.resolve()),
            "reward_scales_path": str(REWARD_SCALES.resolve()),
            "train_scene_ids_path": str(DEFAULT_IDS.resolve()),
        },
        "implementation_sha256": frozen_implementation_hashes(),
    }


def _existing_d4_paths() -> list[Path]:
    pieces = DEFAULT_OUTPUT.parent / f"{DEFAULT_OUTPUT.stem}_pieces"
    paths = [
        DEFAULT_OUTPUT,
        DEFAULT_OUTPUT.with_suffix(".manifest.json"),
        DEFAULT_OUTPUT.with_suffix(".progress.json"),
        DEFAULT_OUTPUT.with_suffix(".validation.json"),
    ]
    if pieces.is_dir():
        paths.extend(sorted(pieces.glob("*.npz")))
    return [path for path in paths if path.exists()]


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
                "existing frozen D4/Q4 protocol differs from current inputs or code; "
                "refusing to overwrite it"
            )
        print(json.dumps(existing, indent=2), flush=True)
        return

    existing_d4 = _existing_d4_paths()
    if existing_d4:
        rendered = ", ".join(str(path) for path in existing_d4[:5])
        raise RuntimeError(
            f"D4 artifacts already exist; refusing an after-the-fact protocol freeze: {rendered}"
        )
    payload["frozen_at"] = utc_now()
    atomic_json(output, payload)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
