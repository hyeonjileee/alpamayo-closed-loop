"""All-stage paired Eval758 comparisons; this set explicitly selects the best Q."""

import json
from collections import Counter

import plan as p

METRICS = ("reward", "ade3_m", "ade5_m", "fde3_m", "fde5_m")


def main():
    p.environment()
    import numpy as np

    plan = p.read(p.ROOT / "plan.json")
    ids = plan["eval_ids"]
    arrays, action_counts, per_step = {}, {}, {}
    paths = [("w8", arm) for arm in (*p.ARMS, "fixed")] + [
        ("bf16", "q3"),
        ("bf16", "fixed"),
    ]
    for backbone, arm in paths:
        root = p.ROOT / "runs/eval" / backbone / arm
        valid = p.read(root / "validation.json")
        assert valid["status"] == "valid" and valid["scenes"] == 758
        for i, sid in enumerate(ids):
            path = root / "scenes" / f"{sid}.json"
            assert valid["scene_sha256"][sid] == p.sha(path)
            row = p.read(path)
            for name, values in row["conditions"].items():
                key = f"{backbone}/{name}"
                if key not in arrays:
                    arrays[key] = np.zeros((758, 5))
                    action_counts[key] = {c: Counter() for c in p.COMMANDS}
                    per_step[key] = [Counter() for _ in range(10)]
                arrays[key][i] = np.mean(
                    [
                        [v["reward"], *[v["metrics"][m] for m in METRICS[1:]]]
                        for v in values
                    ],
                    axis=0,
                )
                for value in values:
                    action_counts[key][row["command"]].update(
                        map(str, value["selected_weights"])
                    )
                    for step, weight in enumerate(value["selected_weights"]):
                        per_step[key][step][str(weight)] += 1
    commands = np.asarray([plan["rows"][i]["command"] for i in ids])
    releases = np.asarray([plan["rows"][i]["release"] for i in ids])
    strata = [np.flatnonzero(commands == c) for c in p.COMMANDS]

    def summary(data):
        by_command = {
            c: dict(zip(METRICS, data[commands == c].mean(0).tolist(), strict=True))
            for c in p.COMMANDS
        }
        return {
            "mean": dict(zip(METRICS, data.mean(0).tolist(), strict=True)),
            "command": by_command,
            "macro": dict(
                zip(
                    METRICS,
                    np.mean([data[s].mean(0) for s in strata], axis=0).tolist(),
                    strict=True,
                )
            ),
            "release": {
                r: dict(zip(METRICS, data[releases == r].mean(0).tolist(), strict=True))
                for r in ("2601", "2604")
            },
            "release_command": {
                r: {
                    c: dict(
                        zip(
                            METRICS,
                            data[(releases == r) & (commands == c)].mean(0).tolist(),
                            strict=True,
                        )
                    )
                    for c in p.COMMANDS
                }
                for r in ("2601", "2604")
            },
        }

    def interval(delta):
        # Same predeclared stratified paired bootstrap for every contrast.
        rng = np.random.default_rng(260915)
        samples = []
        for _ in range(20):
            index = np.concatenate(
                [rng.choice(s, (250, len(s)), replace=True) for s in strata], axis=1
            )
            samples.append(delta[index].mean(1))
        lo, hi = np.quantile(np.concatenate(samples), [0.025, 0.975], axis=0)
        return {
            m: [float(a), float(b)] for m, a, b in zip(METRICS, lo, hi, strict=True)
        }

    summaries = {name: summary(data) for name, data in arrays.items()}
    best = {}
    for arm in p.ARMS:
        stage = max(
            range(1, 7),
            key=lambda s: (
                arrays[f"w8/{arm}_q{s}"][:, 0].mean(),
                -arrays[f"w8/{arm}_q{s}"][:, 2].mean(),
                -arrays[f"w8/{arm}_q{s}"][:, 4].mean(),
                -s,
            ),
        )
        best[arm] = {
            "stage": stage,
            "policy": f"w8/{arm}_q{stage}",
            "checkpoint_root": str(p.checkpoint(arm, stage)),
        }
    best_fixed = {
        b: max(
            (f"{b}/fixed_{w:g}" for w in p.FIXED), key=lambda k: arrays[k][:, 0].mean()
        )
        for b in ("w8", "bf16")
    }
    differences = {}
    for name, data in arrays.items():
        backbone = name.split("/")[0]
        refs = [f"{backbone}/fixed_1", f"{backbone}/fixed_0.5", best_fixed[backbone]]
        if backbone == "w8":
            refs.append("w8/base120_q3")
            if "/fixed_" not in name:
                stage = int(name.rsplit("_q", 1)[1])
                arm = name.split("/")[1].rsplit("_q", 1)[0]
                refs.append(f"w8/base120_q{stage}")
                if arm != "base120":
                    previous = p.ARMS[p.ARMS.index(arm) - 1]
                    refs.extend([f"w8/{previous}_q{stage}", best[previous]["policy"]])
        for reference in dict.fromkeys(refs):
            if reference == name:
                continue
            delta = data - arrays[reference]
            base = arrays[reference].mean(0)
            improvement = (
                delta.mean(0)
                * np.asarray([1, -1, -1, -1, -1])
                / np.maximum(np.abs(base), 1e-12)
                * 100
            )
            differences[f"{name} minus {reference}"] = {
                "delta": dict(zip(METRICS, delta.mean(0).tolist(), strict=True)),
                "delta_ci95": interval(delta),
                "improvement_percent": dict(
                    zip(METRICS, improvement.tolist(), strict=True)
                ),
            }
    result = {
        "status": "complete",
        "scenes": 758,
        "seeds": [42, 123],
        "selection": plan["selection"],
        "eval_role": plan["eval_role"],
        "metrics": summaries,
        "selected": best,
        "best_fixed": best_fixed,
        "contrasts": differences,
        "action_counts": {
            k: {c: dict(v) for c, v in counts.items()}
            for k, counts in action_counts.items()
        },
        "per_step_action_counts": {
            k: [dict(c) for c in v] for k, v in per_step.items()
        },
    }
    p.write(p.ROOT / "runs/comparison.json", result)
    p.write(
        p.ROOT / "runs/selected.json",
        {
            "status": "complete",
            "selection": plan["selection"],
            "models": best,
            "comparison_sha256": p.sha(p.ROOT / "runs/comparison.json"),
        },
    )
    lines = [
        "# Data scaling CoC-CFG — paired Eval758",
        "",
        "Eval is used for model comparison and selection, not untouched confirmation.",
        "",
        "| Policy | Reward ↑ | ADE3 ↓ | ADE5 ↓ | FDE3 ↓ | FDE5 ↓ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in summaries.items():
        lines.append(
            "| "
            + name
            + " | "
            + " | ".join(f"{row['mean'][m]:.6f}" for m in METRICS)
            + " |"
        )
    lines += ["", "## Selected stages", ""] + [
        f"- {arm}: Q{v['stage']}" for arm, v in best.items()
    ]
    lines += [
        "",
        "Full command/macro/release metrics, paired intervals and action counts: comparison.json.",
        "Same-stage comparisons must accompany best-stage comparisons. More data at 180 epochs also uses more updates.",
    ]
    path = p.destination(p.ROOT / "runs/comparison.md")
    path.write_text("\n".join(lines) + "\n")
    print(json.dumps(best), flush=True)


if __name__ == "__main__":
    main()
