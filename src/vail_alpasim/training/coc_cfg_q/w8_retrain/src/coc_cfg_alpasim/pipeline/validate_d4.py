"""Validate D4 replay, Q3 ancestry, rewards, grouping, and behavior chain."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from .capture_d1 import ARRAY_KEYS
from .capture_d4 import (
    BASELINE_DESCRIPTION,
    BEHAVIOR_DESCRIPTION,
    BEHAVIOR_EPSILON,
    BEHAVIOR_RANDOM_SEED,
    CANDIDATE_DESCRIPTION,
    D4_CONTRACT,
    DATA_FIREWALL,
    DEFAULT_D1,
    DEFAULT_D2,
    DEFAULT_D3,
    DEFAULT_IDS,
    DEFAULT_OUTPUT,
    DEFAULT_Q3,
    FROZEN_PROTOCOL_PATH,
    PIECE_SCHEMA,
    RANDOM_NONBASE_PROBABILITIES,
    REPLAY_SCHEMA,
    REWARD_SCALES,
    build_provenance,
    choose_behavior,
    implementation_hashes,
    load_frozen_protocol,
    load_q3_lineage,
    piece_metadata,
)
from .common import (
    ACTION_VALUES,
    COMMAND_ONE_HOT,
    DIFFUSION_SEEDS,
    NUM_STEPS,
    PROTOCOL_PATH,
    REWARD_WEIGHTS,
    atomic_json,
    ensure_jm_path,
    load_coc_record,
    load_protocol,
    load_reward_scales,
    protocol_rows,
    read_ids,
    reward_contract,
    sha256,
    utc_now,
)

VALIDATION_SCHEMA = "nurec_gt_timed_command_coc_cfg_d4_validation_v1"
FLOAT_KEYS = {
    "scene_features",
    "state_features",
    "actions",
    "q_rfs",
    "advantage",
    "base_rfs",
    "candidate_ade3",
    "candidate_ade5",
    "candidate_fde3",
    "candidate_fde5",
    "candidate_cost",
    "base_ade3",
    "base_ade5",
    "base_fde3",
    "base_fde5",
    "base_cost",
    "base_w",
    "behavior_w",
}
INT_KEYS = {"step_idx", "seed", "episode_id"}
STRING_KEYS = {"scene_ids", "q_commands", "nav_texts"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--scene-ids", type=Path, default=DEFAULT_IDS)
    parser.add_argument("--q3-dir", type=Path, default=DEFAULT_Q3)
    parser.add_argument("--d3", type=Path, default=DEFAULT_D3)
    parser.add_argument("--d2", type=Path, default=DEFAULT_D2)
    parser.add_argument("--d1", type=Path, default=DEFAULT_D1)
    parser.add_argument("--frozen-protocol", type=Path, default=FROZEN_PROTOCOL_PATH)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def distribution(values: list[float]) -> dict[str, int]:
    counts = Counter(float(value) for value in values)
    return {str(value): int(counts.get(value, 0)) for value in ACTION_VALUES}


def group_rows(data: Any) -> dict[tuple[str, int, int, int], np.ndarray]:
    grouped: dict[tuple[str, int, int, int], list[int]] = defaultdict(list)
    for index, key in enumerate(
        zip(
            data["scene_ids"].astype(str),
            data["seed"].astype(int),
            data["step_idx"].astype(int),
            data["episode_id"].astype(int),
            strict=True,
        )
    ):
        grouped[key].append(index)
    return {key: np.asarray(indices, dtype=np.int64) for key, indices in grouped.items()}


def validate_manifest(
    manifest: dict[str, Any],
    manifest_path: Path,
    replay: Path,
    scene_ids: Path,
    ids: list[str],
    expected_rows: int,
    expected_groups: int,
    q3_lineage: dict[str, Any],
    frozen_protocol_path: Path,
    frozen_protocol_sha256: str,
) -> list[str]:
    checks = {
        "schema": manifest.get("schema") == REPLAY_SCHEMA,
        "status": manifest.get("status") == "complete",
        "stage": manifest.get("stage") == "d4",
        "scene count": int(manifest.get("scenes", -1)) == len(ids),
        "row count": int(manifest.get("rows", -1)) == expected_rows,
        "group count": int(manifest.get("groups", -1)) == expected_groups,
        "scene feature": manifest.get("scene_feature") == "raw_perplexity",
        "replay hash": manifest.get("sha256") == sha256(replay),
        "protocol hash": manifest.get("protocol_sha256") == sha256(PROTOCOL_PATH),
        "scene IDs hash": manifest.get("scene_ids_sha256") == sha256(scene_ids),
        "reward-scales hash": manifest.get("reward_scales_sha256") == sha256(REWARD_SCALES),
        "reward": manifest.get("reward") == reward_contract(),
        "Q3 lineage": manifest.get("q3_lineage") == q3_lineage,
        "D3 lineage": manifest.get("d3_lineage") == q3_lineage["d3_lineage"],
        "Q2 lineage": manifest.get("q2_lineage") == q3_lineage["q2_lineage"],
        "D2 lineage": manifest.get("d2_lineage") == q3_lineage["d2_lineage"],
        "Q1 lineage": manifest.get("q1_lineage") == q3_lineage["q1_lineage"],
        "D1 lineage": manifest.get("d1_lineage") == q3_lineage["d1_lineage"],
        "behavior": manifest.get("behavior") == BEHAVIOR_DESCRIPTION,
        "epsilon": manifest.get("behavior_epsilon") == BEHAVIOR_EPSILON,
        "behavior seed": manifest.get("behavior_random_seed") == BEHAVIOR_RANDOM_SEED,
        "exploration distribution": manifest.get("random_nonbase_probabilities")
        == list(RANDOM_NONBASE_PROBABILITIES),
        "baseline": manifest.get("baseline") == BASELINE_DESCRIPTION,
        "continuation": manifest.get("continuation") == CANDIDATE_DESCRIPTION,
        "D4 contract": manifest.get("d4_contract") == D4_CONTRACT,
        "data firewall": manifest.get("data_firewall") == DATA_FIREWALL,
        "frozen protocol path": Path(str(manifest.get("frozen_protocol", "")))
        == frozen_protocol_path.resolve(),
        "frozen protocol hash": manifest.get("frozen_protocol_sha256") == frozen_protocol_sha256,
        "implementation hashes": manifest.get("implementation_sha256") == implementation_hashes(),
        "pieces directory": Path(str(manifest.get("pieces_dir", "")))
        == replay.parent / f"{replay.stem}_pieces",
    }
    return [
        f"manifest {name} mismatch: {manifest_path}"
        for name, passed in checks.items()
        if not passed
    ]


def validate_piece_materialization(
    data: Any,
    ids: list[str],
    pieces: Path,
    provenance: dict[str, dict[str, Any]],
) -> list[str]:
    errors: list[str] = []
    rows_per_scene = len(DIFFUSION_SEEDS) * NUM_STEPS * len(ACTION_VALUES)
    for scene_position, scene_id in enumerate(ids):
        path = pieces / f"{scene_id}.npz"
        metadata = piece_metadata(path)
        if not (
            metadata
            and metadata.get("schema") == PIECE_SCHEMA
            and metadata.get("status") == "complete"
            and metadata.get("contract") == provenance[scene_id]["contract"]
        ):
            errors.append(f"{scene_id}: missing or stale D4 piece contract")
            continue
        row_slice = slice(
            scene_position * rows_per_scene,
            (scene_position + 1) * rows_per_scene,
        )
        with np.load(path, allow_pickle=False) as piece:
            for key in ARRAY_KEYS:
                if not np.array_equal(piece[key], data[key][row_slice]):
                    errors.append(f"{scene_id}: piece/aggregate mismatch={key}")
                    break
        if len(errors) >= 100:
            break
    return errors


def main() -> None:
    args = parse_args()
    replay = ensure_jm_path(args.replay)
    scene_ids = ensure_jm_path(args.scene_ids)
    q3_dir = ensure_jm_path(args.q3_dir)
    d3_path = ensure_jm_path(args.d3)
    d2_path = ensure_jm_path(args.d2)
    d1_path = ensure_jm_path(args.d1)
    frozen_protocol_path = ensure_jm_path(args.frozen_protocol)

    protocol = load_protocol()
    rows = protocol_rows(protocol)
    ids = read_ids(scene_ids)
    if not ids or len(ids) != len(set(ids)):
        raise RuntimeError("D4 validation requires unique non-empty Scene IDs")
    expected_rows = len(ids) * len(DIFFUSION_SEEDS) * NUM_STEPS * len(ACTION_VALUES)
    expected_groups = len(ids) * len(DIFFUSION_SEEDS) * NUM_STEPS
    q3_lineage = load_q3_lineage(q3_dir, d3_path, d2_path, d1_path)
    _frozen_protocol, frozen_protocol_hash = load_frozen_protocol(frozen_protocol_path, q3_lineage)
    manifest_path = replay.with_suffix(".manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors = validate_manifest(
        manifest,
        manifest_path,
        replay,
        scene_ids,
        ids,
        expected_rows,
        expected_groups,
        q3_lineage,
        frozen_protocol_path,
        frozen_protocol_hash,
    )

    from coc_cfg_alpasim._vendor.q2b04.q_policy import QEnsemblePolicy

    torch.set_num_threads(1)
    policy = QEnsemblePolicy(
        [Path(path) for path in q3_lineage["checkpoint_paths"]],
        device="cpu",
        action_penalty=0.0,
    )
    scales = load_reward_scales(REWARD_SCALES)
    command_scene_counts = Counter(rows[scene_id]["command"] for scene_id in ids)
    greedy_actions: list[float] = []
    behavior_actions: list[float] = []
    behavior_different_from_greedy = 0
    state_equal_to_d3 = 0
    raw_ppl_by_scene: dict[str, float] = {}

    with (
        np.load(replay, allow_pickle=False) as data,
        np.load(d3_path, allow_pickle=False) as d3,
        np.load(d2_path, allow_pickle=False) as d2,
        np.load(d1_path, allow_pickle=False) as d1,
    ):
        if set(data.files) != set(ARRAY_KEYS):
            errors.append(
                f"replay array schema mismatch: missing={sorted(set(ARRAY_KEYS) - set(data.files))} "
                f"extra={sorted(set(data.files) - set(ARRAY_KEYS))}"
            )
        if data["state_features"].shape != (expected_rows, 293):
            errors.append(f"state shape={data['state_features'].shape}")
        if data["scene_features"].shape != (expected_rows, 1):
            errors.append(f"scene feature shape={data['scene_features'].shape}")
        if data["actions"].shape != (expected_rows, 1):
            errors.append(f"action shape={data['actions'].shape}")
        for key in FLOAT_KEYS:
            if data[key].dtype != np.dtype(np.float32):
                errors.append(f"{key} dtype={data[key].dtype}, expected float32")
        for key in INT_KEYS:
            if data[key].dtype != np.dtype(np.int32):
                errors.append(f"{key} dtype={data[key].dtype}, expected int32")
        for key in STRING_KEYS:
            if data[key].dtype.kind not in {"U", "S"}:
                errors.append(f"{key} dtype={data[key].dtype}, expected string")
        numeric = set(ARRAY_KEYS) - STRING_KEYS
        for key in numeric:
            if len(data[key]) != expected_rows or not np.isfinite(data[key]).all():
                errors.append(f"invalid numeric array={key}")
        if set(data["scene_ids"].astype(str)) != set(ids):
            errors.append("replay Scene membership mismatch")

        groups = group_rows(data)
        d3_groups = group_rows(d3)
        d2_groups = group_rows(d2)
        d1_groups = group_rows(d1)
        if len(groups) != expected_groups:
            errors.append(f"group count={len(groups)} expected={expected_groups}")
        expected_group_keys = set(groups)
        source_group_keys = [
            {key for key in source if key[0] in set(ids)}
            for source in (d1_groups, d2_groups, d3_groups)
        ]
        if any(expected_group_keys != keys for keys in source_group_keys):
            errors.append("D1/D2/D3/D4 selected-Scene group keys differ")

        implementation = implementation_hashes()
        provenance = build_provenance(
            ids,
            rows,
            sha256(REWARD_SCALES),
            sha256(PROTOCOL_PATH),
            implementation,
            q3_lineage,
            frozen_protocol_hash,
        )
        pieces = replay.parent / f"{replay.stem}_pieces"
        errors.extend(validate_piece_materialization(data, ids, pieces, provenance))

        for scene_id in ids:
            row = rows[scene_id]
            record = load_coc_record(scene_id, row)
            expected_ppl = np.float32(record["perplexity"])
            scene_mask = data["scene_ids"].astype(str) == scene_id
            if int(scene_mask.sum()) != 140:
                errors.append(f"{scene_id}: row count={int(scene_mask.sum())}")
                continue
            raw_ppl_by_scene[scene_id] = float(record["perplexity"])
            if not np.all(data["scene_features"][scene_mask, 0] == expected_ppl):
                errors.append(f"{scene_id}: raw PPL mismatch/transformation")
            if set(data["q_commands"][scene_mask].astype(str)) != {row["command"]}:
                errors.append(f"{scene_id}: q_command mismatch")
            if set(data["nav_texts"][scene_mask].astype(str)) != {row["nav_text"]}:
                errors.append(f"{scene_id}: nav_text mismatch")
            expected_one_hot = np.asarray(COMMAND_ONE_HOT[row["command"]], dtype=np.float32)
            if not np.all(data["state_features"][scene_mask, :3] == expected_one_hot):
                errors.append(f"{scene_id}: state command one-hot mismatch")

        greedy_by_group: dict[tuple[str, int, int, int], float] = {}
        for key, index in sorted(groups.items()):
            actions = data["actions"][index, 0]
            if len(index) != len(ACTION_VALUES) or not np.allclose(sorted(actions), ACTION_VALUES):
                errors.append(f"{key}: action group mismatch")
                continue
            base = index[np.isclose(actions, 1.0)]
            if len(base) != 1 or float(data["advantage"][base[0]]) != 0.0:
                errors.append(f"{key}: w=1 advantage mismatch")
            if not np.all(data["base_w"][index] == np.float32(1.0)):
                errors.append(f"{key}: base_w is not one")
            for invariant in (
                "scene_features",
                "state_features",
                "base_rfs",
                "base_ade3",
                "base_ade5",
                "base_fde3",
                "base_fde5",
                "base_cost",
                "base_w",
                "behavior_w",
                "scene_ids",
                "q_commands",
                "nav_texts",
                "episode_id",
            ):
                values = data[invariant][index]
                if not np.all(values == values[0]):
                    errors.append(f"{key}: group invariant mismatch={invariant}")
            if not np.allclose(
                data["advantage"][index],
                data["q_rfs"][index] - data["base_rfs"][index],
                atol=2e-6,
            ):
                errors.append(f"{key}: advantage arithmetic mismatch")
            for prefix in ("candidate", "base"):
                reconstructed = sum(
                    REWARD_WEIGHTS[name] * data[f"{prefix}_{name}"][index] / scales[name]
                    for name in REWARD_WEIGHTS
                )
                if not np.allclose(reconstructed, data[f"{prefix}_cost"][index], atol=2e-5):
                    errors.append(f"{key}: {prefix} cost mismatch")
            if not np.allclose(data["q_rfs"][index], -data["candidate_cost"][index], atol=2e-6):
                errors.append(f"{key}: q_rfs/reward mismatch")
            if not np.allclose(data["base_rfs"][index], -data["base_cost"][index], atol=2e-6):
                errors.append(f"{key}: base_rfs/reward mismatch")

            scene_id, seed, step, _episode = key
            raw_ppl = float(data["scene_features"][index[0], 0])
            raw_state = data["state_features"][index[0]]
            greedy = policy.select(raw_ppl, raw_state)[0]
            if greedy not in ACTION_VALUES:
                errors.append(f"{key}: Q3 selected unsupported action={greedy}")
            greedy_by_group[key] = greedy
            greedy_actions.append(greedy)
            behavior = choose_behavior(
                scene_id,
                str(data["q_commands"][index[0]]),
                seed,
                step,
                greedy,
            )
            behavior_actions.append(behavior)
            behavior_different_from_greedy += int(not np.isclose(behavior, greedy))
            if step == 0 and not np.all(data["behavior_w"][index] == np.float32(1.0)):
                errors.append(f"{key}: initial previous behavior is not w=1")
            if key in d3_groups:
                state_equal_to_d3 += int(
                    np.array_equal(
                        data["state_features"][index[0]],
                        d3["state_features"][d3_groups[key][0]],
                    )
                )
            if len(errors) >= 100:
                break

        if len(errors) < 100:
            for key, greedy in sorted(greedy_by_group.items()):
                scene_id, seed, step, episode = key
                if step >= NUM_STEPS - 1:
                    continue
                index = groups[key]
                expected_behavior = choose_behavior(
                    scene_id,
                    str(data["q_commands"][index[0]]),
                    seed,
                    step,
                    greedy,
                )
                next_key = (scene_id, seed, step + 1, episode)
                next_index = groups[next_key]
                observed_previous = data["behavior_w"][next_index]
                if not np.all(observed_previous == np.float32(expected_behavior)):
                    errors.append(
                        f"{next_key}: behavior_w does not match deterministic prior action"
                    )
                if len(errors) >= 100:
                    break

        report = {
            "schema": VALIDATION_SCHEMA,
            "status": "valid" if not errors else "invalid",
            "validated_at": utc_now(),
            "replay": str(replay.resolve()),
            "replay_sha256": sha256(replay),
            "manifest": str(manifest_path.resolve()),
            "manifest_sha256": sha256(manifest_path),
            "scene_ids_sha256": sha256(scene_ids),
            "scenes": len(ids),
            "groups": len(groups),
            "rows": expected_rows,
            "command_scene_counts": dict(command_scene_counts),
            "command_row_counts": {
                command: count * 140 for command, count in command_scene_counts.items()
            },
            "raw_perplexity": {
                "count": len(raw_ppl_by_scene),
                "min": min(raw_ppl_by_scene.values()),
                "mean": float(np.mean(list(raw_ppl_by_scene.values()))),
                "max": max(raw_ppl_by_scene.values()),
                "replay_feature_verified_exact_float32": not any(
                    "raw PPL" in error for error in errors
                ),
            },
            "state_original_dim": 293,
            "state_training_dim": 37,
            "command_one_hot_verified": not any("one-hot" in error for error in errors),
            "q3_lineage": q3_lineage,
            "d3_lineage": q3_lineage["d3_lineage"],
            "q2_lineage": q3_lineage["q2_lineage"],
            "d2_lineage": q3_lineage["d2_lineage"],
            "q1_lineage": q3_lineage["q1_lineage"],
            "d1_lineage": q3_lineage["d1_lineage"],
            "frozen_protocol": str(frozen_protocol_path.resolve()),
            "frozen_protocol_sha256": frozen_protocol_hash,
            "d4_contract": D4_CONTRACT,
            "data_firewall": DATA_FIREWALL,
            "q3_greedy_action_distribution": distribution(greedy_actions),
            "behavior_action_distribution": distribution(behavior_actions),
            "behavior_different_from_greedy_groups": behavior_different_from_greedy,
            "deterministic_behavior_chain_verified": not any(
                "behavior_w" in error or "initial previous" in error for error in errors
            ),
            "q3_greedy_cpu_recomputed_groups": len(greedy_actions),
            "groups_with_state_identical_to_d3": state_equal_to_d3,
            "piece_aggregate_bit_exact": not any(
                "piece/aggregate" in error or "piece contract" in error for error in errors
            ),
            "errors": errors,
        }
    output = args.output or replay.with_suffix(".validation.json")
    atomic_json(output, report)
    print(json.dumps(report, indent=2), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
