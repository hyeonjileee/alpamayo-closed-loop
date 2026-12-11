"""Run each Eval758-selected W8 ensemble on unchanged closed-loop40 N32/N1."""

import argparse
import json
import subprocess

import plan as p


def run(arm, cache_n, count):
    import engine

    env = p.environment()
    p.check_frozen()
    selected = p.read(p.ROOT / "runs/selected.json")
    assert selected["comparison_sha256"] == p.sha(p.ROOT / "runs/comparison.json")
    model = selected["models"][arm]
    stage = model["stage"]
    expected = p.checkpoint(arm, stage)
    assert str(expected) == model["checkpoint_root"]
    lineage = engine.checkpoint_info(expected)
    env["JM_SCALING_Q_ROOT"] = str(expected)
    tag = f"{arm}_q{stage}_n{cache_n}_{count}"
    base = p.ROOT / "closed_runtime/runs"
    marker = p.ROOT / "runs/closedloop" / f"{arm}_n{cache_n}_{count}.json"
    binding = {
        "arm": arm,
        "actual_q_stage": stage,
        "teacher": lineage,
        "cache_n": cache_n,
        "requested": count,
        "selection_sha256": p.sha(p.ROOT / "runs/selected.json"),
        "legacy_driver_condition_key": "q3",
        "legacy_key_is_not_actual_stage": True,
        "backbone": "W8_JM",
    }
    if marker.exists():
        value = p.read(marker)
        assert value["binding"] == binding and value["status"] == "valid"
        assert p.sha(value["result"]) == value["result_sha256"]
        return
    attempt = 0
    while (base / f"{tag}_attempt{attempt}" / "manifest.json").exists():
        existing = base / f"{tag}_attempt{attempt}" / "RESULT.json"
        if existing.exists():
            break
        attempt += 1  # Preserve any incomplete rollout; never overwrite it.
    run_dir = base / f"{tag}_attempt{attempt}"
    p.immutable(run_dir / "scaling_selection.json", binding)
    result = run_dir / "RESULT.json"
    if not result.exists():
        index = p.ARMS.index(arm) * 4 + (0 if cache_n == 32 else 2) + (count == 40)
        cmd = [
            str(p.REPO / ".venv/bin/python"),
            str(p.ROOT / "closed_runtime/run_eval.py"),
            "--condition",
            "q3",
            "--cache-n",
            str(cache_n),
            "--scenes",
            str(count),
            "--run-dir",
            str(run_dir),
            "--run-id",
            tag,
            "--driver-port-base",
            str(37000 + index * 10),
            "--wizard-baseport",
            str(54000 + index * 100),
        ]
        subprocess.run([*cmd, "--preflight"], cwd=p.REPO, env=env, check=True)
        subprocess.run(cmd, cwd=p.REPO, env=env, check=True)
    report = p.read(result)
    assert (
        report["status"] == "valid"
        and report["requested"] == count
        and report["action_cache_n"] == cache_n
    )
    p.immutable(
        marker,
        {
            "status": "valid",
            "binding": binding,
            "result": str(result),
            "result_sha256": p.sha(result),
        },
    )
    print(json.dumps({"closedloop_complete": tag, "result": str(result)}), flush=True)


def analyze():
    import numpy as np

    records = {}
    for arm in p.ARMS:
        for n in (32, 1):
            marker = p.read(p.ROOT / "runs/closedloop" / f"{arm}_n{n}_40.json")
            assert (
                marker["status"] == "valid"
                and p.sha(marker["result"]) == marker["result_sha256"]
            )
            records[f"{arm}_n{n}"] = {
                "selection": marker["binding"],
                "result": p.read(marker["result"]),
                "source": marker["result"],
                "sha256": marker["result_sha256"],
            }
    # Preserve historical native-CoC Q3-on-W8 references. Stock/no-command rows are not matched baselines.
    previous = p.CL / "runs/comparison.json"
    contrasts = {}
    table = []
    for key, value in records.items():
        n = value["selection"]["cache_n"]
        historical = p.read(p.CL / "runs" / f"q3_n{n}_full_seed42_40scene/RESULT.json")
        current = value["result"]
        a = {r["scene_id"]: float(r["score"]) for r in current["rows"]}
        b = {r["scene_id"]: float(r["score"]) for r in historical["rows"]}
        assert a.keys() == b.keys() and len(a) == 40
        delta = np.asarray([a[s] - b[s] for s in sorted(a)])
        rng = np.random.default_rng(260915)
        boot = delta[rng.integers(0, 40, (5000, 40))].mean(1)
        contrasts[key] = {
            "reference": f"historical W8 Q3 N{n}",
            "mean_score_delta": float(delta.mean()),
            "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
            "wins": int((delta > 0).sum()),
            "losses": int((delta < 0).sum()),
            "ties": int((delta == 0).sum()),
        }
        table.append((key, current["all"]))
    result = {
        "status": "complete",
        "conditions": records,
        "historical_reference": p.read(previous),
        "paired_contrasts": contrasts,
        "historical_reference_path": str(previous),
        "historical_reference_sha256": p.sha(previous),
        "interpretation": "Compare only equal cache_n. All fresh runs use W8 with current online CoC/PPL; no offline CoC.",
        "evaluation_role": "previously observed closedloop40 comparison benchmark",
    }
    p.write(p.ROOT / "runs/closedloop_comparison.json", result)
    lines = [
        "# Selected scaling policies — closed-loop40",
        "",
        "All inference backbones are JM W8. Compare N1 with N1 and N32 with N32.",
        "",
        "| Policy | Mean score | Pass | Offroad | Collision | Progress |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, value in table:
        lines.append(
            f"| {name} | {value['score_mean']:.6f} | {value['passed']} | {value['offroad']} | {value['collision_at_fault']} | {value['progress_score_mean']:.6f} |"
        )
    p.destination(p.ROOT / "runs/closedloop_comparison.md").write_text(
        "\n".join(lines) + "\n"
    )
    print("Closed-loop comparison complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=p.ARMS)
    parser.add_argument("--cache-n", type=int, choices=(1, 32))
    parser.add_argument("--scenes", type=int, choices=(1, 40))
    parser.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    if args.analyze:
        analyze()
    else:
        run(args.arm, args.cache_n, args.scenes)
