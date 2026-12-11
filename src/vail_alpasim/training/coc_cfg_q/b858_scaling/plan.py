"""Frozen inputs, nested splits, and write boundaries for the scaling queue."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
JM = ROOT.parents[1]
REPO = JM.parents[1]
OLD = JM / "experiments/0911_w8_coc_cfg_train120"
OLD_WORK = OLD / "runs/train"
BF = JM / "experiments/0903_nurec_2601_gt_timed_coc_cfg_ade"
CL = JM / "experiments/0914_w8_trained_q3_2604_test40"
GPU = "<GPU_UUID>"
ARTIFACT_SHA = "d14a050fd8b8190d1b9020121393bae89dd7653d110e9ea66c7fa40a187ef89c"
MODEL_REVISION = "7aba8293c09993f2e125c6819df05d7fa3e873ea"
SNAPSHOT = (
    Path(
        "<HF_HOME>/hub/models--nvidia--Alpamayo-1.5-10B/snapshots"
    )
    / MODEL_REVISION
)
SOURCES = {
    "2601": (JM / "nurec_openloop_916/outputs_0909", OLD / "inputs/coc"),
    "2604": (
        JM / "nurec_openloop_2604/outputs_0914_actorfix_all",
        JM / "experiments/0914_nurec_2604_w8_coc_ppl/inputs/coc",
    ),
}
COMMANDS = ("Go Straight", "Turn Left", "Turn Right")
ACTIONS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
FIXED = (0.0, *ACTIONS)
SEEDS = (42, 1042, 2042, 3042)
ARMS = ("base120", "A558", "B858", "C1566")


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def destination(path):
    path = Path(path).resolve()
    path.relative_to(ROOT)
    return path


def write(path, value):
    path = destination(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n"
    )
    os.replace(tmp, path)


def immutable(path, value):
    if Path(path).exists():
        if read(path) != value:
            raise RuntimeError(f"Frozen record changed: {path}")
    else:
        write(path, value)


def ids(path):
    return [
        x.strip()
        for x in Path(path).read_text().splitlines()
        if x.strip() and not x.lstrip().startswith("#")
    ]


def clip(scene_id):
    return scene_id.removeprefix("clipgt-").split("_")[0]


def ordered(values, label, seed=260915):
    return sorted(
        values, key=lambda x: hashlib.sha256(f"{seed}:{label}:{x}".encode()).hexdigest()
    )


def pick(values, rows, quota, label, seed=260915):
    result = []
    for command, count in zip(COMMANDS, quota, strict=True):
        options = ordered(
            [x for x in values if rows[x]["command"] == command], label, seed
        )
        if len(options) < count:
            raise ValueError(f"Insufficient {command}: {len(options)} < {count}")
        result.extend(options[:count])
    return result


def environment():
    sys.dont_write_bytecode = True
    env = os.environ.copy()
    paths = [str(ROOT), str(OLD / "code/src"), str(JM), str(JM / ".offline-packages")]
    env.update(
        CUDA_VISIBLE_DEVICES=GPU,
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        COC_CFG_CONFIG=str(OLD / "configs/train.json"),
        PYTHONPATH=os.pathsep.join(paths),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        UV_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        JM_ADAPTIVE_CACHE="0",
        JM_ADAPTIVE_IMAGE_PREWARM="0",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
    )
    for key in (
        "HF_HOME",
        "TORCH_HOME",
        "XDG_CACHE_HOME",
        "MPLCONFIGDIR",
        "TRITON_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "TORCH_EXTENSIONS_DIR",
        "CUDA_CACHE_PATH",
        "TMPDIR",
        "UV_CACHE_DIR",
    ):
        p = ROOT / "runs/cache" / key.lower()
        p.mkdir(parents=True, exist_ok=True)
        env[key] = str(p)
    os.environ.update(env)
    for p in reversed(paths):
        if p not in sys.path:
            sys.path.insert(0, p)
    return env


def checkpoint(arm, stage):
    base = (
        OLD_WORK / "outputs" if arm == "base120" and stage <= 4 else ROOT / "runs" / arm
    )
    return base / "checkpoints" / f"q{stage}_anchor0p5_lambda0p01"


def replay(arm, stage):
    name = "d1" if stage == 1 else f"d{stage}_q{stage - 1}_anchor0p5_lambda0p01"
    if arm == "base120" and stage <= 4:
        return OLD_WORK / "outputs/replay" / f"{name}.npz"
    return ROOT / "runs" / arm / "replay" / f"{name}.npz"


def stage_weights(stage):
    # Exact decimal literals also reproduce the historical D3/D4 weights.
    return {f"d{i}": round(0.4 ** (stage - i), 8) for i in range(1, stage + 1)}


def verify_w8(row, check_image=True):
    record = read(row["coc"])
    if not (
        record.get("status") == "complete"
        and record.get("scene_id") == row["scene_id"]
        and record.get("same_generation_coc_and_ppl") is True
        and record.get("model_contract", {}).get("artifact_manifest_sha256")
        == ARTIFACT_SHA
        and record.get("source_scene", {}).get("npz_sha256") == row["npz_sha256"]
        and record.get("command") == row["nav_text"]
        and record.get("q_command") == row["command"]
        and str(record.get("coc_text", "")).strip()
        and math.isfinite(float(record["perplexity"]))
        and float(record["perplexity"]) > 0
    ):
        raise RuntimeError(f"Scene/CoC contract mismatch: {row['scene_id']}")
    if sha(row["coc"]) != row["coc_sha256"]:
        raise RuntimeError(f"CoC changed: {row['scene_id']}")
    if check_image and sha(row["npz"]) != row["npz_sha256"]:
        raise RuntimeError(f"NPZ changed: {row['scene_id']}")
    return record


def prepare():
    rows, release_ids = {}, {}
    for release, (source, coc_root) in SOURCES.items():
        release_ids[release] = []
        for r in read(source / "manifest.json")["scenes"]:
            sid = r["scene_id"]
            if sid in rows:
                # 26.04 UUID overlap is deliberately omitted, even with a new snapshot suffix.
                continue
            if release == "2604" and clip(sid) in {
                clip(x) for x in release_ids["2601"]
            }:
                continue
            coc = coc_root / f"{sid}.json"
            row = {
                "scene_id": sid,
                "clip_id": clip(sid),
                "release": release,
                "command": r["command"],
                "nav_text": r["nav_text"],
                "npz": str(source / "scenes" / f"{sid}.npz"),
                "npz_sha256": r["npz_sha256"],
                "coc": str(coc),
                "coc_sha256": sha(coc),
            }
            rows[sid] = row
            release_ids[release].append(sid)
    old_ids = ids(OLD_WORK / "splits/train120.txt")
    eval01 = ids(OLD_WORK / "splits/eval358.txt")
    reserve = ids(OLD_WORK / "splits/reserve438.txt")
    closed = {clip(x) for x in ids(JM / "scenes/scene_ids_2604_tmp_test_40.txt")}
    eligible04 = [x for x in release_ids["2604"] if clip(x) not in closed]
    if len(eligible04) != 1408 or len(reserve) != 438:
        raise RuntimeError(
            "Previously audited 26.04 eligibility or reserve counts changed"
        )
    eval04 = pick(eligible04, rows, (320, 40, 40), "eval400")
    add_c = sorted(set(eligible04) - set(eval04))
    add_b = pick(add_c, rows, (250, 26, 24), "B300")
    add_rest = sorted(set(add_c) - set(add_b))
    pools = {
        "base120": old_ids,
        "A558": old_ids + reserve,
        "B858": old_ids + reserve + add_b,
        "C1566": old_ids + reserve + add_b + add_rest,
    }
    old_members = read(checkpoint("base120", 4) / "experiment_manifest.json")[
        "member_split"
    ]["members"]
    members = {arm: [] for arm in ARMS}
    for index, seed in enumerate(SEEDS):
        old = old_members[index]
        train = list(old["train_scene_ids"])
        val = list(
            old["validation_scene_ids"]
            if "validation_scene_ids" in old
            else old["val_scene_ids"]
        )
        for arm, added, quota in (
            ("base120", [], (0, 0, 0)),
            ("A558", reserve, (328, 0, 0)),
            ("B858", add_b, (188, 19, 18)),
            ("C1566", add_rest, (441, 48, 42)),
        ):
            chosen = pick(added, rows, quota, f"member-{arm}", seed)
            train += chosen
            val += sorted(set(added) - set(chosen))
            assert set(train).isdisjoint(val) and set(train) | set(val) == set(
                pools[arm]
            )
            members[arm].append(
                {
                    "member_index": index,
                    "seed": seed,
                    "train_scenes": sorted(train),
                    "val_scenes": sorted(val),
                }
            )
    eval_ids = eval01 + eval04
    selected = set(pools["C1566"]) | set(eval_ids)
    assert len(eval_ids) == 758 and len(selected) == 2324
    assert len({clip(x) for x in selected}) == len(selected)
    for arm in ARMS:
        assert set(pools[arm]).isdisjoint(eval_ids)
        assert {clip(x) for x in pools[arm]}.isdisjoint(closed)
    expected = {
        "base120": (120, 90, 30),
        "A558": (558, 418, 140),
        "B858": (858, 643, 215),
        "C1566": (1566, 1174, 392),
    }
    for arm, (n, tr, va) in expected.items():
        assert len(pools[arm]) == n
        assert all(
            len(m["train_scenes"]) == tr and len(m["val_scenes"]) == va
            for m in members[arm]
        )
    value = {
        "schema": "jm_coc_cfg_scaling_plan_v1",
        "rows": {x: rows[x] for x in sorted(selected)},
        "pools": pools,
        "members": members,
        "eval_ids": eval_ids,
        "eval2601": eval01,
        "eval2604": eval04,
        "closed_clips": sorted(closed),
        "excluded_cross_release_clips": 159,
        "counts": {
            a: dict(Counter(rows[x]["command"] for x in v)) for a, v in pools.items()
        },
        "fixed_weights": FIXED,
        "diffusion_seeds": [42, 123],
        "ensemble_seeds": SEEDS,
        "epochs": 180,
        "optimizer": {"name": "AdamW", "lr": 0.00045, "weight_decay": 0.0005},
        "anchor": 0.5,
        "penalty_lambda": 0.01,
        "inference_penalty": 0.0,
        "replay_weights": {str(s): stage_weights(s) for s in range(1, 7)},
        "selection": [
            "max Eval758 scene-mean reward",
            "min ADE5",
            "min FDE5",
            "earlier Q",
        ],
        "eval_role": "comparison_and_model_selection; not untouched confirmatory test",
        "data_versions": "26.01 original actor filtering;26.04 actorfix_all; no re-rendering",
        "closedloop": {"scenes": 40, "cache_n": [32, 1], "backbone": "W8_JM"},
    }
    # JSON roundtrip makes tuple/list equality stable across resumed invocations.
    value = json.loads(json.dumps(value))
    immutable(ROOT / "plan.json", value)
    for i, sid in enumerate(sorted(selected), 1):
        verify_w8(rows[sid])
        if i % 100 == 0:
            print(f"input verification {i}/{len(selected)}", flush=True)
    immutable(
        ROOT / "inputs_validation.json",
        {
            "status": "valid",
            "scenes": len(selected),
            "plan_sha256": sha(ROOT / "plan.json"),
            "errors": [],
        },
    )
    print(json.dumps({"counts": value["counts"], "eval": len(eval_ids)}), flush=True)


def frozen_files():
    result = (
        list(ROOT.glob("*.py"))
        + list((ROOT / "closed_runtime").glob("*.py"))
        + [
            ROOT / "plan.json",
            ROOT / "inputs_validation.json",
            ROOT / "bf16_reference.json",
        ]
    )
    # Pin the implementation actually reused; never edit the historical copy.
    result += list((OLD / "code/src").rglob("*.py"))
    result += list((JM / "alpasim_jm").rglob("*.py"))
    result += list((JM / "w8_bf16_lm_head_bundle/runtime").rglob("*.py"))
    result += [
        OLD / "configs/train.json",
        OLD_WORK / "outputs/protocol.json",
        OLD_WORK / "outputs/reward_scales.json",
    ]
    result += list((OLD_WORK / "splits").glob("*.txt"))
    for stage in range(1, 5):
        result += list(checkpoint("base120", stage).glob("*.pt"))
        result += [
            checkpoint("base120", stage) / "experiment_manifest.json",
            checkpoint("base120", stage) / "validation.json",
            replay("base120", stage),
        ]
    result += list((BF / "outputs/checkpoints/q3_anchor0p5_lambda0p01").glob("*.pt"))
    result += list(CL.glob("*.py"))
    # Recursive dependencies of the preserved closed-loop runner.
    for name in (
        "0902_simforge_d15_2604_test40_closedloop",
        "0902_alpamayo15_w8_cacheless_2604_test40_closedloop",
        "0831_nurec_2604_nav_cfg_closedloop_video",
        "0907_alpamayo15_w8_jm_q3_2604_test40_closedloop",
    ):
        result += list((JM / "experiments" / name).glob("*.py"))
    return sorted(set(result))


def prepare_bf16_reference():
    plan = read(ROOT / "plan.json")
    records = {}
    for sid in plan["eval2601"]:
        path = SOURCES["2601"][0] / "coc" / f"{sid}.json"
        record = read(path)
        assert (
            record["model_revision"] == MODEL_REVISION
            and record["quantization"] == "none"
        )
        assert (
            record["dtype"] == "bfloat16"
            and record["same_generation_coc_and_ppl"] is True
        )
        assert record["source_scene"]["npz_sha256"] == plan["rows"][sid]["npz_sha256"]
        assert record["command"] == plan["rows"][sid]["nav_text"]
        records[sid] = {"path": str(path), "sha256": sha(path)}
    immutable(
        ROOT / "bf16_reference.json",
        {
            "status": "valid",
            "records": records,
            "revision": MODEL_REVISION,
            "snapshot": str(SNAPSHOT),
            "snapshot_config_sha256": sha(SNAPSHOT / "config.json"),
            "snapshot_index_sha256": sha(SNAPSHOT / "model.safetensors.index.json"),
        },
    )


def freeze():
    immutable(ROOT / "source_contract.json", {str(p): sha(p) for p in frozen_files()})


def check_frozen():
    for name, expected in read(ROOT / "source_contract.json").items():
        if sha(name) != expected:
            raise RuntimeError(f"Frozen source/input changed: {name}")


if __name__ == "__main__":
    environment()
    prepare()
