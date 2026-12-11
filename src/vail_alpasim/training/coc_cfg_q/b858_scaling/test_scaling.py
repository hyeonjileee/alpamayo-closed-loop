"""CPU contracts and numerical regression before scheduling the GPU queue."""

import ast
from pathlib import Path
from tempfile import TemporaryDirectory

import plan as p
import pytest


def test_python_sources_parse():
    for path in p.ROOT.rglob("*.py"):
        ast.parse(path.read_text(), filename=str(path))


def test_nested_splits_and_clip_firewall():
    plan = p.read(p.ROOT / "plan.json")
    eval_clips = {p.clip(x) for x in plan["eval_ids"]}
    assert len(eval_clips) == 758
    expected = [(120, 90, 30), (558, 418, 140), (858, 643, 215), (1566, 1174, 392)]
    for a, (size, tr, va) in zip(p.ARMS, expected, strict=True):
        pool = plan["pools"][a]
        assert len(pool) == size and {p.clip(x) for x in pool}.isdisjoint(eval_clips)
        assert {p.clip(x) for x in pool}.isdisjoint(plan["closed_clips"])
        for member in plan["members"][a]:
            assert len(member["train_scenes"]) == tr and len(member["val_scenes"]) == va
            assert set(member["train_scenes"]).isdisjoint(member["val_scenes"])
            assert set(member["train_scenes"]) | set(member["val_scenes"]) == set(pool)
    for small, large in zip(p.ARMS[:-1], p.ARMS[1:], strict=True):
        for m in range(4):
            for key in ("train_scenes", "val_scenes"):
                assert set(plan["members"][small][m][key]) < set(
                    plan["members"][large][m][key]
                )


def test_weights_penalty_and_selection_regression():
    import engine

    np, _, _, _, _, _, _, q1, q4 = engine.api()
    assert p.stage_weights(4) == q4.STAGE_WEIGHTS
    assert p.stage_weights(6) == {
        "d1": 0.01024,
        "d2": 0.0256,
        "d3": 0.064,
        "d4": 0.16,
        "d5": 0.4,
        "d6": 1,
    }
    assert p.FIXED == (0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2)
    y = q1.regularized_target(np.zeros(7), np.asarray(p.ACTIONS), np.ones(7))
    assert y[3] == 0 and y[1] > 0
    rng = np.random.default_rng(42)
    for _ in range(20):
        e = {
            f"d{i}": {
                "val_rmse": float(rng.random()),
                "val_decision": {
                    "groups": 600,
                    "chosen_mean_advantage": float(rng.normal()),
                    "harmful_groups": 42,
                    "anchor_departure_groups": 300,
                },
            }
            for i in range(1, 5)
        }
        original = q4.selection_key(
            q4.mixed_decision({k: v["val_decision"] for k, v in e.items()}),
            q4.mixed_rmse(e),
        )
        np.testing.assert_allclose(
            engine.selection(e, p.stage_weights(4)), original, atol=1e-14
        )


def test_output_boundary():
    with pytest.raises(ValueError):
        p.destination(p.OLD / "should-not-write.json")
    with pytest.raises(ValueError):
        p.destination(p.ROOT / "../escape.json")


def test_d1_metric_and_corruption_checks():
    import engine

    _, _, _, _, _, _, common, _, _ = engine.api()
    plan = p.read(p.ROOT / "plan.json")
    sid = plan["pools"]["base120"][0]
    data = engine.load_arrays(p.replay("base120", 1))
    arrays = {k: v[data["scene_ids"] == sid] for k, v in data.items()}
    row = plan["rows"][sid]
    engine.check_arrays(arrays, row, p.read(row["coc"]), None, 1, common)
    arrays["advantage"][0] += 1
    with pytest.raises(AssertionError):
        engine.check_arrays(arrays, row, p.read(row["coc"]), None, 1, common)


def test_q4_two_epoch_numerical_regression(monkeypatch):
    """Identical D1-D4, teacher, seed and update loop must reproduce historical Q4."""
    import engine

    np, torch, _, training, _, _, _, _, q4 = engine.api()
    torch.set_num_threads(1)
    parent = p.checkpoint("base120", 3)
    paths = tuple(p.replay("base120", s) for s in range(1, 5))
    test_root = p.ROOT / "runs/tests"
    test_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=test_root) as tmp:
        tmp = Path(tmp)
        original_checkpoint = p.checkpoint
        monkeypatch.setattr(
            p,
            "checkpoint",
            lambda arm, stage: (
                tmp / "new" if stage == 4 else original_checkpoint(arm, stage)
            ),
        )
        monkeypatch.setattr(q4, "atomic_json", p.write)
        contract = {"test_only": True}
        old = q4.train_member(
            training,
            paths,
            parent / "seed0.pt",
            tmp / "old/seed0.pt",
            42,
            2,
            "cpu",
            contract,
        )
        loaded = [training._load_replay(path) for path in paths]
        new = engine.train_member(
            "base120", 4, 0, loaded, contract, epochs=2, device="cpu"
        )
        assert old["best_epoch"] == new["best_epoch"]
        np.testing.assert_allclose(old["best_key"], new["best_key"], atol=1e-12)
        for a, b in zip(old["history"], new["history"], strict=True):
            assert a["epoch"] == b["epoch"]
            if a["loss"] is not None:
                np.testing.assert_allclose(a["loss"], b["loss"], rtol=0, atol=1e-12)
        c1 = torch.load(tmp / "old/seed0.pt", map_location="cpu", weights_only=False)
        c2 = torch.load(tmp / "new/seed0.pt", map_location="cpu", weights_only=False)
        for key in c1["model_state"]:
            torch.testing.assert_close(
                c1["model_state"][key], c2["model_state"][key], rtol=0, atol=0
            )


def test_queue_covers_all_approved_stages():
    import pipeline

    stages = pipeline.stages()
    names = [s["name"] for s in stages]
    assert len(names) == len(set(names))
    for arm in p.ARMS:
        for stage in range(5 if arm == "base120" else 1, 7):
            for task in ("capture", "train"):
                assert f"{arm}_{task}_{stage}" in names
        assert f"eval_w8_{arm}" in names
        for n in (1, 32):
            assert f"closed_{arm}_n{n}_40" in names
    assert (
        "bf16_coc400" in names
        and "eval_w8_fixed" in names
        and "eval_bf16_fixed" in names
    )
