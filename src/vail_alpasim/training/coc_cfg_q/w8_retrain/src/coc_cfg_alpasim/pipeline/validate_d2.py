#!/usr/bin/env python3
"""Validate NuRec D2 replay, Q1 behavior lineage, rewards, and grouping."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from .capture_d1 import ARRAY_KEYS
from .capture_d2 import (
    BEHAVIOR_RANDOM_SEED,
    DEFAULT_D1,
    DEFAULT_IDS,
    DEFAULT_OUTPUT,
    RANDOM_NONBASE_PROBABILITIES,
    REPLAY_SCHEMA,
    choose_behavior,
    load_q1_lineage,
    validate_d1_lineage,
)
from .common import (
    ACTION_VALUES,
    COMMAND_ONE_HOT,
    DIFFUSION_SEEDS,
    EXPERIMENT_ROOT,
    NUM_STEPS,
    PROTOCOL_PATH,
    REWARD_WEIGHTS,
    atomic_json,
    load_coc_record,
    load_protocol,
    load_reward_scales,
    protocol_rows,
    read_ids,
    reward_contract,
    sha256,
    utc_now,
)
from .train_q1 import DEFAULT_OUTPUT as DEFAULT_Q1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--scene-ids", type=Path, default=DEFAULT_IDS)
    parser.add_argument("--q1-dir", type=Path, default=DEFAULT_Q1)
    parser.add_argument("--d1", type=Path, default=DEFAULT_D1)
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
    args: argparse.Namespace,
    ids: list[str],
    expected_rows: int,
    expected_groups: int,
    q1_lineage: dict[str, Any],
    d1_lineage: dict[str, Any],
) -> None:
    valid = bool(
        manifest.get("schema") == REPLAY_SCHEMA
        and manifest.get("status") == "complete"
        and manifest.get("stage") == "d2"
        and int(manifest.get("scenes", -1)) == len(ids)
        and int(manifest.get("rows", -1)) == expected_rows
        and int(manifest.get("groups", -1)) == expected_groups
        and manifest.get("scene_feature") == "raw_perplexity"
        and manifest.get("sha256") == sha256(args.replay)
        and manifest.get("protocol_sha256") == sha256(PROTOCOL_PATH)
        and manifest.get("scene_ids_sha256") == sha256(args.scene_ids)
        and manifest.get("reward_scales_sha256")
        == sha256(EXPERIMENT_ROOT / "outputs" / "reward_scales.json")
        and manifest.get("reward") == reward_contract()
        and manifest.get("q1_lineage") == q1_lineage
        and manifest.get("d1_lineage") == d1_lineage
        and manifest.get("behavior_random_seed") == BEHAVIOR_RANDOM_SEED
        and manifest.get("random_nonbase_probabilities") == list(RANDOM_NONBASE_PROBABILITIES)
        and manifest.get("baseline") == "current w=1, then raw unpenalized Q1 through terminal"
        and manifest.get("continuation")
        == "current candidate w, then raw unpenalized Q1 through terminal"
    )
    if not valid:
        raise RuntimeError(f"D2 manifest contract mismatch: {manifest_path}")


def main() -> None:
    args = parse_args()
    protocol = load_protocol()
    rows = protocol_rows(protocol)
    ids = read_ids(args.scene_ids)
    expected_rows = len(ids) * len(DIFFUSION_SEEDS) * NUM_STEPS * len(ACTION_VALUES)
    expected_groups = len(ids) * len(DIFFUSION_SEEDS) * NUM_STEPS
    d1_lineage = validate_d1_lineage(args.d1)
    q1_lineage = load_q1_lineage(args.q1_dir, args.d1)
    manifest_path = args.replay.with_suffix(".manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_manifest(
        manifest,
        manifest_path,
        args,
        ids,
        expected_rows,
        expected_groups,
        q1_lineage,
        d1_lineage,
    )

    from coc_cfg_alpasim._vendor.q2b04.q_policy import QEnsemblePolicy

    # Tiny Q heads are substantially slower with the host's large default
    # intra-op thread pool; one thread keeps this exhaustive 2,400-group audit
    # deterministic and avoids oversubscription.
    torch.set_num_threads(1)
    policy = QEnsemblePolicy(
        [Path(path) for path in q1_lineage["checkpoint_paths"]],
        device="cpu",
        action_penalty=0.0,
    )
    scales = load_reward_scales()
    errors: list[str] = []
    command_scene_counts = Counter(rows[scene_id]["command"] for scene_id in ids)
    greedy_actions: list[float] = []
    behavior_actions: list[float] = []
    behavior_different_from_greedy = 0
    state_equal_to_d1 = 0
    with (
        np.load(args.replay, allow_pickle=False) as data,
        np.load(args.d1, allow_pickle=False) as d1,
    ):
        if not set(ARRAY_KEYS).issubset(data.files):
            raise RuntimeError(
                f"missing replay arrays: {sorted(set(ARRAY_KEYS) - set(data.files))}"
            )
        if data["state_features"].shape != (expected_rows, 293):
            errors.append(f"state shape={data['state_features'].shape}")
        if data["scene_features"].shape != (expected_rows, 1):
            errors.append(f"scene feature shape={data['scene_features'].shape}")
        if data["actions"].shape != (expected_rows, 1):
            errors.append(f"action shape={data['actions'].shape}")
        numeric = set(ARRAY_KEYS) - {"scene_ids", "q_commands", "nav_texts"}
        for key in numeric:
            if len(data[key]) != expected_rows or not np.isfinite(data[key]).all():
                errors.append(f"invalid numeric array={key}")
        if set(data["scene_ids"].astype(str)) != set(ids):
            errors.append("replay Scene membership mismatch")

        groups = group_rows(data)
        requested = set(ids)
        d1_groups = {key: value for key, value in group_rows(d1).items() if key[0] in requested}
        if len(groups) != expected_groups:
            errors.append(f"group count={len(groups)} expected={expected_groups}")
        if set(groups) != set(d1_groups):
            errors.append("D1 and D2 group keys differ")

        raw_ppl_by_scene: dict[str, float] = {}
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
            if not np.all(data["base_w"][index] == 1.0):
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

            scene_id, seed, step, episode = key
            raw_ppl = float(data["scene_features"][index[0], 0])
            raw_state = data["state_features"][index[0]]
            greedy = policy.select(raw_ppl, raw_state)[0]
            if greedy not in ACTION_VALUES:
                errors.append(f"{key}: Q1 selected unsupported action={greedy}")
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
            if step == 0 and not np.all(data["behavior_w"][index] == 1.0):
                errors.append(f"{key}: initial previous behavior is not w=1")

            if key in d1_groups:
                d1_index = d1_groups[key]
                state_equal_to_d1 += int(
                    np.array_equal(
                        data["state_features"][index[0]],
                        d1["state_features"][d1_index[0]],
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
            "schema": "nurec_gt_timed_command_coc_cfg_d2_validation_v1",
            "status": "valid" if not errors else "invalid",
            "validated_at": utc_now(),
            "replay": str(args.replay.resolve()),
            "replay_sha256": sha256(args.replay),
            "manifest_sha256": sha256(manifest_path),
            "scene_ids_sha256": sha256(args.scene_ids),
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
            "q1_lineage": q1_lineage,
            "d1_lineage": d1_lineage,
            "q1_greedy_action_distribution": distribution(greedy_actions),
            "behavior_action_distribution": distribution(behavior_actions),
            "behavior_different_from_greedy_groups": behavior_different_from_greedy,
            "deterministic_behavior_chain_verified": not any(
                "behavior_w" in error or "initial previous" in error for error in errors
            ),
            "groups_with_state_identical_to_d1": state_equal_to_d1,
            "errors": errors,
        }
    output = args.output or args.replay.with_suffix(".validation.json")
    atomic_json(output, report)
    print(json.dumps(report, indent=2), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
