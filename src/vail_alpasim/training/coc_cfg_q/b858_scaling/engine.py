"""Generic D1-D6 capture, Q training, and paired evaluation using frozen kernels."""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
import time
from collections import Counter
from copy import deepcopy

import plan as p


def api():
    p.environment()
    import numpy as np
    import torch
    from coc_cfg_alpasim._vendor.q2b04 import modeling
    from coc_cfg_alpasim._vendor.q2b04 import train as training
    from coc_cfg_alpasim._vendor.q2b04.data import load_scene
    from coc_cfg_alpasim._vendor.q2b04.q_policy import QEnsemblePolicy
    from coc_cfg_alpasim.pipeline import common, train_q1, train_q4
    from coc_cfg_alpasim.pipeline.state_adapter import make_command_state

    modeling.make_state = make_command_state
    training.regularized_target = train_q1.regularized_target
    return (
        np,
        torch,
        modeling,
        training,
        load_scene,
        QEnsemblePolicy,
        common,
        train_q1,
        train_q4,
    )


def atomic_npz(path, arrays, metadata=None):
    import numpy as np

    path = p.destination(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            **arrays,
            **({"metadata_json": np.asarray(json.dumps(metadata))} if metadata else {}),
        )
    os.replace(tmp, path)


def load_arrays(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files if k != "metadata_json"}


def checkpoint_info(root):
    _, torch, _, _, _, _, _, q1, _ = api()
    manifest = p.read(root / "experiment_manifest.json")
    valid = p.read(root / "validation.json")
    paths = [root / f"seed{i}.pt" for i in range(4)]
    hashes = [p.sha(x) for x in paths]
    if not (
        manifest["status"] == "complete"
        and valid["status"] == "valid"
        and valid["members"] == 4
        and manifest["checkpoint_sha256"] == hashes
        and valid["manifest_sha256"] == p.sha(root / "experiment_manifest.json")
        and manifest["target_contract"] == q1.TARGET_CONTRACT
        and manifest["inference"]["action_penalty"] == 0.0
    ):
        raise RuntimeError(f"Invalid teacher/checkpoint: {root}")
    for path in paths:
        c = torch.load(path, map_location="cpu", weights_only=False)
        if (
            c["target_meta"] != q1.TARGET_CONTRACT
            or c["decision_config"]["action_penalty"] != 0
        ):
            raise RuntimeError(f"Wrong target or double inference penalty: {path}")
    return {
        "root": str(root),
        "paths": list(map(str, paths)),
        "checkpoint_sha256": hashes,
        "manifest_sha256": p.sha(root / "experiment_manifest.json"),
        "validation_sha256": p.sha(root / "validation.json"),
    }


def scales():
    return p.read(p.OLD_WORK / "outputs/reward_scales.json")["scales_m"]


def capture_kernel(stage):
    # D5/D6 extend D4's generic policy kernel; the actual teacher is passed explicitly.
    return importlib.import_module(f"coc_cfg_alpasim.pipeline.capture_d{min(stage, 4)}")


def check_arrays(arrays, row, record, policy, stage, common):
    import numpy as np
    from coc_cfg_alpasim.pipeline.capture_d1 import ARRAY_KEYS

    assert set(arrays) == set(ARRAY_KEYS)
    assert arrays["state_features"].shape == (140, 293)
    assert arrays["scene_features"].shape == (140, 1)
    for name, array in arrays.items():
        assert len(array) == 140, name
        if array.dtype.kind not in "US":
            assert np.isfinite(array).all(), name
    assert np.all(arrays["scene_ids"] == row["scene_id"])
    assert np.all(arrays["q_commands"] == row["command"])
    assert np.all(arrays["nav_texts"] == row["nav_text"])
    assert np.all(arrays["scene_features"] == np.float32(record["perplexity"]))
    np.testing.assert_array_equal(arrays["actions"][:, 0], np.tile(p.ACTIONS, 20))
    np.testing.assert_array_equal(arrays["seed"], np.repeat([42, 123], 70))
    np.testing.assert_array_equal(
        arrays["step_idx"], np.tile(np.repeat(np.arange(10), 7), 2)
    )
    assert np.all(
        arrays["state_features"][:, :3]
        == np.asarray(common.COMMAND_ONE_HOT[row["command"]])
    )
    kernel = capture_kernel(stage)
    invariants = (
        "scene_features",
        "state_features",
        "base_rfs",
        "base_w",
        "behavior_w",
        "base_trajectory_20",
    )
    for seed_i, seed in enumerate((42, 123)):
        previous = 1.0
        for step in range(10):
            k = seed_i * 70 + step * 7
            for name in invariants:
                assert np.all(arrays[name][k : k + 7] == arrays[name][k]), (name, step)
            assert np.all(arrays["behavior_w"][k : k + 7] == np.float32(previous))
            assert np.all(arrays["base_w"][k : k + 7] == 1)
            if stage == 1:
                previous = kernel.choose_behavior(
                    row["scene_id"], row["command"], seed, step
                )
            else:
                greedy = policy.select(
                    float(record["perplexity"]), arrays["state_features"][k]
                )[0]
                previous = kernel.choose_behavior(
                    row["scene_id"], row["command"], seed, step, greedy
                )
    with np.load(row["npz"], allow_pickle=False) as src:
        gt = src["gt_trajectory_20"]
    for prefix, reward_name in (("candidate", "q_rfs"), ("base", "base_rfs")):
        predictions = arrays[f"{prefix}_trajectory_20"]
        assert predictions.shape == (140, 20, 2)
        reconstructed = np.zeros(140)
        metrics = [common.raw_trajectory_metrics(x, gt) for x in predictions]
        for name, weight in common.REWARD_WEIGHTS.items():
            values = np.asarray([m[f"{name}_m"] for m in metrics])
            np.testing.assert_allclose(
                values, arrays[f"{prefix}_{name}"], rtol=1e-5, atol=1e-6
            )
            reconstructed -= weight * values / scales()[name]
        np.testing.assert_allclose(
            reconstructed, arrays[reward_name], rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            -reconstructed, arrays[f"{prefix}_cost"], rtol=1e-5, atol=1e-6
        )
    base = arrays["actions"][:, 0] == 1
    assert np.all(arrays["advantage"][base] == 0)
    np.testing.assert_array_equal(
        arrays["candidate_trajectory_20"][base], arrays["base_trajectory_20"][base]
    )
    np.testing.assert_allclose(
        arrays["advantage"], arrays["q_rfs"] - arrays["base_rfs"], atol=2e-6
    )


def capture(arm, stage, smoke=False):
    np, torch, modeling, _, load_scene, Policy, common, _, _ = api()
    plan = p.read(p.ROOT / "plan.json")
    ids = plan["pools"][arm]
    if smoke:
        ids = [
            next(x for x in ids if plan["rows"][x]["command"] == c) for c in p.COMMANDS
        ]
    teacher = checkpoint_info(p.checkpoint(arm, stage - 1)) if stage > 1 else None
    contract = {
        "schema": "jm_scaling_replay_piece_v1",
        "stage": stage,
        "teacher": teacher,
        "plan_sha256": p.sha(p.ROOT / "plan.json"),
        "source_contract_sha256": p.sha(p.ROOT / "source_contract.json"),
        "reward_scales_sha256": p.sha(p.OLD_WORK / "outputs/reward_scales.json"),
        "kernel_stage": min(stage, 4),
        "inference_penalty": 0.0,
    }
    base = (
        p.ROOT / "runs" / arm / f"d{stage}_pieces"
        if stage > 1
        else p.ROOT / "runs/shared_d1"
    )
    if smoke:
        base = p.ROOT / "runs/smoke_pieces"
    output = p.replay(arm, stage) if not smoke else p.ROOT / "runs/smoke.npz"
    p.immutable(output.with_suffix(".contract.json"), {**contract, "scene_ids": ids})
    old_arrays = load_arrays(p.replay("base120", 1)) if stage == 1 else None
    old_rows = (
        p.read(p.OLD_WORK / "outputs/protocol.json")["train_scenes"]
        if stage == 1
        else []
    )
    old_rows = {x["scene_id"]: x for x in old_rows}
    policy = None
    model = None
    if stage > 1:
        from torchao.quantization.utils import recommended_inductor_config_setter

        recommended_inductor_config_setter()
        policy = Policy(teacher["paths"], device="cuda:0", action_penalty=0.0)
    collected = []
    for i, sid in enumerate(ids, 1):
        row = plan["rows"][sid]
        record = p.verify_w8(row)
        binding = {**contract, "scene": row}
        target = base / f"{sid}.npz"
        if target.exists():
            with np.load(target, allow_pickle=False) as archive:
                meta = json.loads(str(archive["metadata_json"].item()))
            if meta["contract"] != binding:
                raise RuntimeError(
                    f"Refusing to reuse/overwrite mismatched piece {target}"
                )
            arrays = load_arrays(target)
        elif stage == 1 and sid in old_rows:
            old = old_rows[sid]
            assert (
                old["npz_sha256"] == row["npz_sha256"]
                and old["coc_record_sha256"] == row["coc_sha256"]
            )
            arrays = {
                k: v[old_arrays["scene_ids"] == sid] for k, v in old_arrays.items()
            }
            meta = {
                "status": "complete",
                "contract": binding,
                "reuse": str(p.replay("base120", 1)),
            }
        else:
            if model is None:
                model, processor, helper, placement = common.load_model()
            started = time.monotonic()
            scene = load_scene(row["npz"])
            if scene.command != row["command"] or scene.scene_id != sid:
                raise RuntimeError("Scene identity mismatch")
            inp, audit = common.build_command_model_input(
                scene, row["nav_text"], processor, helper, model.tokenizer, "cuda:0"
            )
            common.validate_runtime_prompt(record, audit)
            context = modeling.prepare_forced_coc(
                model, inp, record["coc_text"].strip(), "cuda:0"
            )
            args = (
                scene,
                context,
                float(record["perplexity"]),
                row["nav_text"],
                row["command"],
                scales(),
            )
            with torch.inference_mode():
                arrays = capture_kernel(stage).capture_scene(
                    *args, *([policy] if stage > 1 else [])
                )
            meta = {
                "status": "complete",
                "contract": binding,
                "placement": placement,
                "prompt_audit": audit,
                "elapsed_s": time.monotonic() - started,
            }
            del context, inp, scene
        check_arrays(arrays, row, record, policy, stage, common)
        if not target.exists():
            atomic_npz(target, arrays, meta)
        collected.append(arrays)
        progress = {
            "status": "running",
            "arm": arm,
            "stage": stage,
            "complete": i,
            "requested": len(ids),
            "last_scene": sid,
            "updated_at_unix": time.time(),
        }
        p.write(output.with_suffix(".progress.json"), progress)
        print(f"{arm} D{stage}: {i}/{len(ids)} {sid}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    merged = {k: np.concatenate([x[k] for x in collected]) for k in collected[0]}
    if output.exists():
        previous = load_arrays(output)
        for k, value in merged.items():
            np.testing.assert_array_equal(previous[k], value)
    else:
        atomic_npz(output, merged)
    manifest = {
        "status": "complete",
        "stage": stage,
        "arm": arm,
        "scenes": len(ids),
        "rows": len(ids) * 140,
        "sha256": p.sha(output),
        "contract": contract,
        "piece_sha256": {x: p.sha(base / f"{x}.npz") for x in ids},
    }
    p.immutable(output.with_suffix(".manifest.json"), manifest)
    p.immutable(
        output.with_suffix(".validation.json"),
        {
            "status": "valid",
            "errors": [],
            "replay_sha256": p.sha(output),
            "manifest_sha256": p.sha(output.with_suffix(".manifest.json")),
            "rows": len(ids) * 140,
            "groups": len(ids) * 20,
            "scenes": len(ids),
            "trajectory_metrics_recomputed": True,
            "behavior_chain_verified_on_collection_gpu": True,
            "piece_aggregate_bit_exact": True,
        },
    )


def selection(evaluated, weights):
    import numpy as np

    mass = sum(weights[k] * v["val_decision"]["groups"] for k, v in evaluated.items())
    advantage = (
        sum(
            weights[k]
            * v["val_decision"]["groups"]
            * v["val_decision"]["chosen_mean_advantage"]
            for k, v in evaluated.items()
        )
        / mass
    )
    harmful = (
        sum(
            weights[k] * v["val_decision"]["harmful_groups"]
            for k, v in evaluated.items()
        )
        / mass
    )
    depart = (
        sum(
            weights[k] * v["val_decision"]["anchor_departure_groups"]
            for k, v in evaluated.items()
        )
        / mass
    )
    rmse = np.sqrt(
        sum(
            weights[k] * v["val_decision"]["groups"] * v["val_rmse"] ** 2
            for k, v in evaluated.items()
        )
        / mass
    )
    return (float(advantage), -float(harmful), -float(rmse), -float(depart))


def train_member(arm, stage, index, loaded, contract, epochs=180, device="cuda:0"):
    np, torch, _, training, _, _, _, q1, q4 = api()
    plan = p.read(p.ROOT / "plan.json")
    split = {k: plan["members"][arm][index][k] for k in ("train_scenes", "val_scenes")}
    seed = p.SEEDS[index]
    teacher = None
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if stage > 1:
        teacher = torch.load(
            p.checkpoint(arm, stage - 1) / f"seed{index}.pt",
            map_location="cpu",
            weights_only=False,
        )
        if any(teacher["split"][k] != split[k] for k in split):
            raise RuntimeError("Parent member split changed")
        norm, config = (
            deepcopy(teacher["normalization"]),
            deepcopy(teacher["model_config"]),
        )
    else:
        template = torch.load(
            p.checkpoint("base120", 1) / f"seed{index}.pt",
            map_location="cpu",
            weights_only=False,
        )
        norm, config = (
            deepcopy(template["normalization"]),
            deepcopy(template["model_config"]),
        )
        d1 = loaded[0]
        mask = np.isin(d1["scene_ids"], split["train_scenes"])
        for key in ("scene", "state", "action"):
            norm[f"{key}_mean"], norm[f"{key}_std"] = training._normalization(
                d1[key][mask]
            )
        norm["target_mean"] = float(d1["target"][mask].mean())
        norm["target_std"] = max(float(d1["target"][mask].std()), 1e-6)
        norm["target_meta"] = q1.TARGET_CONTRACT
    model = training.QNet(**config).to(device)
    if teacher:
        model.load_state_dict(teacher["model_state"], strict=True)
        # Match the continuation trainer's seed placement after loading its teacher.
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    train_groups, val_groups = [], []
    for data in loaded:
        training._tensorize(data, norm, torch.device(device))
        data["normalization"] = norm
        tr, va = set(split["train_scenes"]), set(split["val_scenes"])
        train_groups.append(
            [g for g in data["groups"] if data["scene_ids"][g[0]] in tr]
        )
        val_groups.append([g for g in data["groups"] if data["scene_ids"][g[0]] in va])
    assert {len(x) for x in train_groups} == {len(split["train_scenes"]) * 20}
    assert {len(x) for x in val_groups} == {len(split["val_scenes"]) * 20}
    weights = p.stage_weights(stage)

    def evaluate(epoch, loss):
        values = {
            f"d{i + 1}": q4.stage_eval(training, model, data, tr, va)
            for i, (data, tr, va) in enumerate(
                zip(loaded, train_groups, val_groups, strict=True)
            )
        }
        key = selection(values, weights)
        return key, {"epoch": epoch, "loss": loss, "key": list(key), "stages": values}

    history = []
    if teacher:
        best_key, initial = evaluate(0, None)
        best_epoch, best_state = 0, deepcopy(model.state_dict())
        history.append(initial)
    else:
        best_key, best_epoch, best_state = None, None, None
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00045, weight_decay=0.0005)
    rng = np.random.default_rng(seed)
    start_time = time.monotonic()
    for epoch in range(1, epochs + 1):
        orders = [rng.permutation(len(g)) for g in train_groups]
        losses = []
        model.train()
        for start in range(0, len(orders[0]), 64):
            parts = [
                training._batch_loss(
                    model, data, [groups[j] for j in order[start : start + 64]]
                )
                for data, groups, order in zip(
                    loaded, train_groups, orders, strict=True
                )
            ]
            loss = sum(
                weight * part
                for weight, part in zip(weights.values(), parts, strict=True)
            )
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.item()))
        key, row = evaluate(epoch, float(np.mean(losses)))
        history.append(row)
        if best_key is None or key > best_key:
            best_key, best_epoch, best_state = key, epoch, deepcopy(model.state_dict())
        if epoch % 10 == 0:
            print(
                f"{arm} Q{stage} member{index}: epoch {epoch}/{epochs}, best={best_epoch}, key={best_key}",
                flush=True,
            )
            p.write(
                p.ROOT / "runs" / arm / f"q{stage}_progress.json",
                {
                    "member": index,
                    "epoch": epoch,
                    "best_epoch": best_epoch,
                    "elapsed_s": time.monotonic() - start_time,
                },
            )
    model.load_state_dict(best_state, strict=True)
    final_key, _ = evaluate(best_epoch, None)
    np.testing.assert_allclose(final_key, best_key, atol=1e-7, rtol=1e-6)
    # Store final member validation action distributions, separated by command.
    distributions = {}
    for i, data in enumerate(loaded, 1):
        pred = training._predict_all(model, data)
        count = {c: Counter() for c in p.COMMANDS}
        for g in val_groups[i - 1]:
            chosen = int(g[int(np.argmax(pred[g]))])
            command = plan["rows"][str(data["scene_ids"][chosen])]["command"]
            count[command][str(float(data["action"][chosen, 0]))] += 1
        distributions[f"d{i}"] = {c: dict(v) for c, v in count.items()}
    result = {
        "model_state": model.state_dict(),
        "normalization": norm,
        "model_config": config,
        "split": split,
        "target_meta": q1.TARGET_CONTRACT,
        "decision_config": {"action_penalty": 0.0, "anchor_weight": 0.5},
        "train_config": {
            "epochs": epochs,
            "seed": seed,
            "group_batch_size_per_replay": 64,
            "lr": 0.00045,
            "weight_decay": 0.0005,
            "stage_weights": weights,
            "aggregation": "sum of separately mean-reduced stage losses",
        },
        "experiment_contract": {
            "stage": f"q{stage}",
            "arm": arm,
            "target_contract": q1.TARGET_CONTRACT,
            "inference_action_penalty": 0.0,
            "contract": contract,
        },
    }
    output = p.destination(p.checkpoint(arm, stage) / f"seed{index}.pt")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise RuntimeError(f"Refusing to overwrite checkpoint {output}")
    tmp = output.with_suffix(".pt.tmp")
    torch.save(result, tmp)
    os.replace(tmp, output)
    summary = {
        "member": index,
        "seed": seed,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_key": list(best_key),
        "history": history,
        "stage_weights": weights,
        "contract": contract,
        "checkpoint_sha256": p.sha(output),
        "validation_action_counts": distributions,
        "elapsed_s": time.monotonic() - start_time,
        "optimizer_updates": epochs * math_ceil_div(len(train_groups[0]), 64),
    }
    p.write(output.with_name(f"seed{index}_train_summary.json"), summary)
    return summary


def math_ceil_div(n, d):
    return (n + d - 1) // d


def train(arm, stage):
    _, torch, _, training, _, _, common, q1, _ = api()
    common.verify_gpu_contract()
    out = p.checkpoint(arm, stage)
    paths = [p.replay(arm, s) for s in range(1, stage + 1)]
    ids = p.read(p.ROOT / "plan.json")["pools"][arm]
    for path in paths:
        validation = p.read(path.with_suffix(".validation.json"))
        assert validation["status"] == "valid" and validation["replay_sha256"] == p.sha(
            path
        )
    parent = checkpoint_info(p.checkpoint(arm, stage - 1)) if stage > 1 else None
    contract = {
        "plan_sha256": p.sha(p.ROOT / "plan.json"),
        "source_contract_sha256": p.sha(p.ROOT / "source_contract.json"),
        "arm": arm,
        "stage": stage,
        "parent": parent,
        "stage_weights": p.stage_weights(stage),
        "replay_sha256": {str(i + 1): p.sha(path) for i, path in enumerate(paths)},
    }
    p.immutable(out / "training_contract.json", contract)
    loaded = [training._load_replay(path) for path in paths]
    for data in loaded:
        assert list(dict.fromkeys(data["scene_ids"])) == ids
        assert len(data["groups"]) == len(ids) * 20
    summaries = []
    for index in range(4):
        target = out / f"seed{index}.pt"
        summary = out / f"seed{index}_train_summary.json"
        if target.exists():
            saved = p.read(
                summary
            )  # A partial write is an explicit failure, never a silent skip.
            assert saved["contract"] == contract and saved[
                "checkpoint_sha256"
            ] == p.sha(target)
            summaries.append(saved)
        else:
            summaries.append(train_member(arm, stage, index, loaded, contract))
    paths = [out / f"seed{i}.pt" for i in range(4)]
    hashes = [p.sha(x) for x in paths]
    manifest = {
        "schema": "jm_scaling_q_ensemble_v1",
        "status": "complete",
        "stage": f"q{stage}",
        "arm": arm,
        "members": 4,
        "epochs": 180,
        "checkpoint_paths": list(map(str, paths)),
        "checkpoint_sha256": hashes,
        "target_contract": q1.TARGET_CONTRACT,
        "inference": {"action_penalty": 0.0},
        "contract": contract,
        "member_results": [
            {
                k: s[k]
                for k in (
                    "member",
                    "best_epoch",
                    "best_key",
                    "elapsed_s",
                    "optimizer_updates",
                )
            }
            for s in summaries
        ],
    }
    for i, path in enumerate(paths):
        c = torch.load(path, map_location="cpu", weights_only=False)
        assert all(torch.isfinite(v).all() for v in c["model_state"].values())
        assert c["experiment_contract"]["contract"] == contract
        assert c["normalization"]["scene_feature_mode"] == "raw_perplexity"
        if parent:
            from coc_cfg_alpasim.pipeline.train_q2 import normalization_equal

            t = torch.load(parent["paths"][i], map_location="cpu", weights_only=False)
            assert (
                normalization_equal(c["normalization"], t["normalization"])
                and c["model_config"] == t["model_config"]
            )
    p.immutable(out / "experiment_manifest.json", manifest)
    p.immutable(
        out / "validation.json",
        {
            "status": "valid",
            "members": 4,
            "errors": [],
            "manifest_sha256": p.sha(out / "experiment_manifest.json"),
            "target_contract": q1.TARGET_CONTRACT,
            "inference_action_penalty": 0.0,
            "checkpoint_sha256": hashes,
        },
    )
    checkpoint_info(out)


def load_backbone(backbone, common, modeling):
    if backbone == "w8":
        return common.load_model()
    import torch
    from alpamayo1_5 import helper
    from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
    from alpasim_jm.alpamayo15_prequantized_w8 import PROCESSOR_ASSET_RELATIVE_PATH
    from transformers import AutoProcessor

    placement = common.verify_gpu_contract()
    reference = p.read(p.ROOT / "bf16_reference.json")
    assert p.sha(p.SNAPSHOT / "config.json") == reference["snapshot_config_sha256"]
    assert (
        p.sha(p.SNAPSHOT / "model.safetensors.index.json")
        == reference["snapshot_index_sha256"]
    )
    model = Alpamayo1_5.from_pretrained(
        str(p.SNAPSHOT),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).to("cuda:0")
    model.eval().requires_grad_(False)
    assert not getattr(model.config, "quantization_config", None)
    assert all(
        x.dtype == torch.bfloat16 and x.device.type == "cuda" and x.device.index == 0
        for x in model.parameters()
        if x.is_floating_point()
    )
    processor = AutoProcessor.from_pretrained(
        str(
            p.JM
            / "artifacts/alpamayo15_w8_bf16_lm_head_prequantized"
            / PROCESSOR_ASSET_RELATIVE_PATH
        ),
        min_pixels=helper.MIN_PIXELS,
        max_pixels=helper.MAX_PIXELS,
        local_files_only=True,
    )
    processor.tokenizer = model.tokenizer
    placement.update(
        backbone="bf16",
        snapshot=str(p.SNAPSHOT),
        revision=p.MODEL_REVISION,
        quantization="none",
        attention="sdpa",
        processor_assets="same pinned model revision as W8",
    )
    return model, processor, helper, placement


def bf16_coc():
    np, torch, modeling, _, load_scene, _, common, _, _ = api()
    plan = p.read(p.ROOT / "plan.json")
    model, processor, helper, placement = load_backbone("bf16", common, modeling)
    for i, sid in enumerate(plan["eval2604"], 1):
        row = plan["rows"][sid]
        target = p.ROOT / "runs/bf16_coc" / f"{sid}.json"
        binding = {
            "scene": row,
            "source_contract_sha256": p.sha(p.ROOT / "source_contract.json"),
            "revision": p.MODEL_REVISION,
        }
        if target.exists():
            record = p.read(target)
            assert record["binding"] == binding and record["status"] == "complete"
            continue
        p.verify_w8(row)
        scene = load_scene(row["npz"])
        inp, audit = common.build_command_model_input(
            scene, row["nav_text"], processor, helper, model.tokenizer, "cuda:0"
        )
        attempts = []
        for seed in (42, 123, 1042, 2042, 3042):
            text, ppl, extra = modeling.generate_coc(
                model, inp, seed=seed, top_p=0.8, temperature=0.8, max_tokens=128
            )
            ok = bool(text.strip()) and ppl is not None and np.isfinite(ppl) and ppl > 0
            attempts.append({"seed": seed, "valid": bool(ok)})
            if ok:
                break
        if not ok:
            raise RuntimeError(f"Empty/nonfinite BF16 CoC/PPL: {sid}")
        p.write(
            target,
            {
                "status": "complete",
                "scene_id": sid,
                "command": row["nav_text"],
                "q_command": row["command"],
                "coc_text": text,
                "perplexity": float(ppl),
                "same_generation_coc_and_ppl": True,
                "prompt_audit": audit,
                "binding": binding,
                "placement": placement,
                "generation": {
                    "seed": seed,
                    "top_p": 0.8,
                    "temperature": 0.8,
                    "max_tokens": 128,
                    "extra": {
                        k: v
                        for k, v in extra.items()
                        if isinstance(v, (str, int, float, bool, type(None)))
                    },
                },
                "attempts": attempts,
            },
        )
        print(f"BF16 CoC {i}/400", flush=True)
        del inp, scene
        gc.collect()
        torch.cuda.empty_cache()
    p.write(
        p.ROOT / "runs/bf16_coc/validation.json",
        {
            "status": "valid",
            "complete": 400,
            "records_sha256": {
                x: p.sha(p.ROOT / "runs/bf16_coc" / f"{x}.json")
                for x in plan["eval2604"]
            },
        },
    )


def eval_policies(backbone, arm):
    if arm == "fixed":
        return {f"fixed_{w:g}": (None, w) for w in p.FIXED}
    if backbone == "bf16":
        return {"bf16_q3": (p.BF / "outputs/checkpoints/q3_anchor0p5_lambda0p01", None)}
    return {f"{arm}_q{s}": (p.checkpoint(arm, s), None) for s in range(1, 7)}


def evaluate(backbone, arm):
    np, torch, modeling, _, load_scene, Policy, common, _, _ = api()
    plan = p.read(p.ROOT / "plan.json")
    configs = eval_policies(backbone, arm)
    lineage = {
        name: checkpoint_info(root) if root else {"fixed_weight": w}
        for name, (root, w) in configs.items()
    }
    out = p.ROOT / "runs/eval" / backbone / arm
    binding = {
        "plan_sha256": p.sha(p.ROOT / "plan.json"),
        "source_contract_sha256": p.sha(p.ROOT / "source_contract.json"),
        "backbone": backbone,
        "policies": lineage,
        "seeds": [42, 123],
        "steps": 10,
    }
    p.immutable(out / "contract.json", binding)
    policies, model = {}, None
    for i, sid in enumerate(plan["eval_ids"], 1):
        row = plan["rows"][sid]
        if backbone == "w8":
            record = p.verify_w8(row)
            record_hash = row["coc_sha256"]
        else:
            path = (
                p.SOURCES["2601"][0] / "coc"
                if row["release"] == "2601"
                else p.ROOT / "runs/bf16_coc"
            ) / f"{sid}.json"
            record, record_hash = p.read(path), p.sha(path)
            if row["release"] == "2601":
                reference = p.read(p.ROOT / "bf16_reference.json")["records"][sid]
                assert (
                    record_hash == reference["sha256"]
                    and str(path) == reference["path"]
                )
            if p.sha(row["npz"]) != row["npz_sha256"]:
                raise RuntimeError("BF16 evaluation image changed")
            assert (
                record.get("same_generation_coc_and_ppl") is True
                and record["coc_text"].strip()
            )
        target = out / "scenes" / f"{sid}.json"
        scene_binding = {"contract": binding, "scene": row, "coc_sha256": record_hash}
        if target.exists():
            saved = p.read(target)
            if saved["binding"] != scene_binding or saved["status"] != "complete":
                raise RuntimeError(f"Mismatched cached evaluation {target}")
            continue
        if model is None:
            model, processor, helper, placement = load_backbone(
                backbone, common, modeling
            )
            policies = {
                name: Policy(info["paths"], device="cuda:0", action_penalty=0.0)
                for name, info in lineage.items()
                if "paths" in info
            }
        scene = load_scene(row["npz"])
        inp, audit = common.build_command_model_input(
            scene, row["nav_text"], processor, helper, model.tokenizer, "cuda:0"
        )
        common.validate_runtime_prompt(record, audit)
        context = modeling.prepare_forced_coc(
            model, inp, record["coc_text"].strip(), "cuda:0"
        )
        results = {}
        for name, (_, fixed) in configs.items():
            rollouts = []
            for seed in (42, 123):
                with torch.inference_mode():
                    action, guidance = modeling.sample_with_policy(
                        context,
                        row["command"],
                        float(record["perplexity"]),
                        policy=policies.get(name),
                        seed=seed,
                        steps=10,
                        fixed_weight=1.0 if fixed is None else fixed,
                    )
                    reward, trajectory, metrics = common.trajectory_reward(
                        context, action, scene.gt_trajectory_20, scales()
                    )
                assert (
                    trajectory.shape == (20, 2)
                    and np.isfinite(trajectory).all()
                    and np.isfinite(reward)
                )
                if fixed is None:
                    for g in guidance:
                        assert g["weight"] == float(
                            p.ACTIONS[int(np.argmax(g["score"]))]
                        )
                        np.testing.assert_allclose(
                            g["score"], g["q_mean"], rtol=0, atol=1e-7
                        )
                else:
                    assert all(g["weight"] == fixed for g in guidance)
                rollouts.append(
                    {
                        "seed": seed,
                        "reward": reward,
                        "metrics": metrics,
                        "trajectory_4hz_xy_m": trajectory.tolist(),
                        "selected_weights": [g["weight"] for g in guidance],
                        "guidance": guidance,
                    }
                )
            results[name] = rollouts
        p.write(
            target,
            {
                "status": "complete",
                "scene_id": sid,
                "binding": scene_binding,
                "command": row["command"],
                "release": row["release"],
                "coc_text": record["coc_text"],
                "perplexity": float(record["perplexity"]),
                "gt": scene.gt_trajectory_20.tolist(),
                "conditions": results,
                "placement": placement,
            },
        )
        print(f"Eval {backbone}/{arm} {i}/758 {sid}", flush=True)
        p.write(
            out / "progress.json",
            {"complete": i, "requested": 758, "updated_at_unix": time.time()},
        )
        del context, inp, scene
        gc.collect()
        torch.cuda.empty_cache()
    # Recompute every saved metric before marking a comparison complete.
    for sid in plan["eval_ids"]:
        row = p.read(out / "scenes" / f"{sid}.json")
        assert set(row["conditions"]) == set(configs)
        for values in row["conditions"].values():
            assert [r["seed"] for r in values] == [42, 123]
            for r in values:
                metrics = common.raw_trajectory_metrics(
                    np.asarray(r["trajectory_4hz_xy_m"]), np.asarray(row["gt"])
                )
                cost = 0.0
                for key, weight in common.REWARD_WEIGHTS.items():
                    np.testing.assert_allclose(
                        r["metrics"][f"{key}_m"],
                        metrics[f"{key}_m"],
                        atol=2e-5,
                        rtol=1e-5,
                    )
                    cost += weight * metrics[f"{key}_m"] / scales()[key]
                np.testing.assert_allclose(r["reward"], -cost, atol=2e-5, rtol=1e-5)
    p.immutable(
        out / "validation.json",
        {
            "status": "valid",
            "scenes": 758,
            "policies": list(configs),
            "trajectory_metrics_recomputed": True,
            "contract_sha256": p.sha(out / "contract.json"),
            "scene_sha256": {
                x: p.sha(out / "scenes" / f"{x}.json") for x in plan["eval_ids"]
            },
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command", choices=("capture", "train", "evaluate", "bf16-coc", "smoke")
    )
    parser.add_argument("--arm", default="base120")
    parser.add_argument("--stage", type=int, default=5, choices=range(1, 7))
    parser.add_argument("--backbone", default="w8", choices=("w8", "bf16"))
    args = parser.parse_args()
    p.environment()
    p.check_frozen()
    if args.command == "capture":
        capture(args.arm, args.stage)
    elif args.command == "train":
        train(args.arm, args.stage)
    elif args.command == "evaluate":
        evaluate(args.backbone, args.arm)
    elif args.command == "bf16-coc":
        bf16_coc()
    else:
        capture("base120", 5, smoke=True)


if __name__ == "__main__":
    main()
