#!/usr/bin/env python3
"""Rebuild the report tables from results/ (Python 3 standard library only, CPU, < 1 s).

Inputs  results/per_scene.csv   one row per (scene, model): passed, failure_type, failure_time_s, progress, score
        results/models.csv      model id -> label, stage order
        results/scenes.csv      scene -> driving situation (from the human (GT) path)
        results/runtime.csv     VRAM, latency and official wall clock (reported values with their source)
Outputs (--out, default out/tables)
        table_a_main.{md,csv}        Baseline / V1 / V2 and whether each pre-set criterion is met
        table_b_stages.{md,csv}      stage-by-stage changes from Baseline to V2
        table_b2_submissions.{md,csv} the three leaderboard submissions and their official wall clock
        table_c_situations.{md,csv}  failed scenes by driving situation
        tables.md                    all of the above in one file
--check  compare the outputs with results/tables/ (the committed copy the README quotes); exit 1 on any difference.
--per-scene PATH  use another per-scene file in the same format (scripts/reproduce.sh --full passes the re-run);
         model names, scene situations and runtime measurements still come from results/.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
FAILS = ("left_corridor_laterally", "offroad", "collision_at_fault")
FAIL_LABEL = {"left_corridor_laterally": "4 m deviation", "offroad": "Off-road", "collision_at_fault": "At-fault collision"}
STAGES = ["baseline", "v1", "replan_1.6s", "sft", "vail", "lola_lon", "safety_harness", "hil_dagger", "vail_pp"]
SITUATIONS = [("straight", "Straight"), ("gentle_curve", "Gentle curve"), ("swerve_or_lane_change", "Lane change / shift"),
              ("left_turn", "Left turn"), ("right_turn", "Right turn"), ("u_turn", "U-turn")]
VRAM_LIMIT_MIB = 16 * 1024
WALL_LIMIT_S = 14400.0


def load(per_scene: Path):
    per = defaultdict(dict)
    for r in csv.DictReader(open(per_scene)):
        per[r["model"]][r["scene_id"]] = r
    models = {r["model"]: r for r in csv.DictReader(open(R / "models.csv"))}
    scenes = {r["scene_id"]: r for r in csv.DictReader(open(R / "scenes.csv"))}
    rt = {(r["metric"], r["model"]): r for r in csv.DictReader(open(R / "runtime.csv"))}
    return per, models, scenes, rt


def stats(rows: dict) -> dict:
    vals = list(rows.values())
    n = len(vals)
    passed = sum(r["passed"] == "True" for r in vals)
    c = Counter(r["failure_type"] for r in vals if r["passed"] != "True")
    return {"n": n, "passed": passed, "failed": n - passed, "mean": sum(float(r["score"]) for r in vals) / n,
            "progress": mean_progress(vals), **{f: c.get(f, 0) for f in FAILS}}


def mean_progress(vals: list) -> float:
    p = [float(r["progress"]) for r in vals if r["progress"] != ""]  # score_run.py leaves it empty if not logged
    return sum(p) / len(p) if p else float("nan")


def md(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(header))) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def write(out: Path, name: str, title: str, header: list[str], rows: list[list], notes: list[str]) -> str:
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    text = f"### {title}\n\n" + md(header, rows) + ("\n" + "\n".join(f"- {n}" for n in notes) + "\n" if notes else "")
    (out / f"{name}.md").write_text(text)
    return text


def mib(v: str, unit: str) -> float:
    return float(v) * 1024 if unit == "GiB" else float(v)


def table_a(per, rt, out) -> str:
    S = {m: stats(per[m]) for m in ("baseline", "v1", "vail_pp")}
    b = S["baseline"]
    yes = lambda ok: "yes" if ok else "no"  # noqa: E731
    rows = [
        ["Passed scenes", b["passed"], S["v1"]["passed"], S["vail_pp"]["passed"], "> Baseline",
         yes(S["v1"]["passed"] > b["passed"]), yes(S["vail_pp"]["passed"] > b["passed"])],
        ["Failed scenes", b["failed"], S["v1"]["failed"], S["vail_pp"]["failed"], "< Baseline",
         yes(S["v1"]["failed"] < b["failed"]), yes(S["vail_pp"]["failed"] < b["failed"])],
        ["Mean scene score", f"{b['mean']:.4f}", f"{S['v1']['mean']:.4f}", f"{S['vail_pp']['mean']:.4f}",
         "> Baseline (3 decimals)", yes(round(S["v1"]["mean"], 3) > round(b["mean"], 3)),
         yes(round(S["vail_pp"]["mean"], 3) > round(b["mean"], 3))],
        ["Mean progress", f"{b['progress']:.4f}", f"{S['v1']['progress']:.4f}", f"{S['vail_pp']['progress']:.4f}",
         "diagnostic", "", ""],
    ]
    for f in FAILS:
        rows.append([f"{FAIL_LABEL[f]} scenes", b[f], S["v1"][f], S["vail_pp"][f], "diagnostic", "", ""])
    v = {m: rt[("vram_peak", m)] for m in ("baseline", "v1", "vail_pp")}
    vm = {m: mib(v[m]["value"], v[m]["unit"]) for m in v}
    fmt_v = lambda m: f"{vm[m]:,.0f} MiB ({vm[m] / 1024:.1f} GiB)"  # noqa: E731
    rows.append(["Peak VRAM", fmt_v("baseline"), fmt_v("v1"), fmt_v("vail_pp"), "<= 16 GiB (16,384 MiB)",
                 yes(vm["v1"] <= VRAM_LIMIT_MIB), yes(vm["vail_pp"] <= VRAM_LIMIT_MIB)])
    lat = {m: float(rt[("latency_per_call", m)]["value"]) for m in ("baseline", "v1", "vail_pp")}
    rows.append(["Latency per Drive call", f"{lat['baseline']:.2f} s", f"{lat['v1']:.2f} s", f"{lat['vail_pp']:.2f} s",
                 "<= Baseline", yes(lat["v1"] <= lat["baseline"]), yes(lat["vail_pp"] <= lat["baseline"])])
    wc = {m: float(rt[("wall_clock_987", m)]["value"]) for m in ("v1", "vail_pp")}
    rows.append(["Wall clock, 987 official rollouts", "over the limit (not submittable)", f"{wc['v1']:,.0f} s",
                 f"{wc['vail_pp']:,.0f} s", "<= 14,400 s", yes(wc["v1"] <= WALL_LIMIT_S), yes(wc["vail_pp"] <= WALL_LIMIT_S)])
    notes = ["eval 441 = NVIDIA nurec_curated_val, one rollout per scene, scorer AlpaSim PR #215 (commit 1b024f0).",
             "Scene score = min(progress / 0.8, 1), 0 for a failed scene. A scene fails on a 4 m lateral deviation from the "
             "human path, off-road, or an at-fault (front or lateral) collision.",
             "Mean progress = mean over the 441 scenes of the progress along the human path (a failed scene stops at the "
             "failure).",
             "Peak VRAM, latency and wall clock are reported measurements (results/runtime.csv lists the source of each); "
             "they are not recomputed here."]
    return write(out, "table_a_main", "Table A. Baseline, V1, V2 and the pre-set criteria",
                 ["eval 441", "Baseline", "V1", "V2", "Criterion", "V1 meets", "V2 meets"], rows, notes)


def table_b(per, models, out) -> str:
    rows, prev = [], None
    for m in STAGES:
        s = stats(per[m])
        d = "" if prev is None else f"{s['passed'] - prev:+d}"
        rows.append([models[m]["label"], s["passed"], d, s["failed"], f"{s['mean']:.4f}",
                     s["left_corridor_laterally"], s["offroad"], s["collision_at_fault"]])
        prev = s["passed"]
    notes = ["Each row adds one change to the row above. LoLa-DAgger (lateral) is the VAIL submission; "
             "the last row is the submitted V2 (VAIL++).",
             "Stage rows are 441-scene runs assembled from the training server's evaluation logs "
             "(reruns of infrastructure errors replace the failed attempt)."]
    return write(out, "table_b_stages", "Table B. Stage-by-stage changes (eval 441)",
                 ["Stage", "Passed", "Change", "Failed", "Mean score", "4 m deviation", "Off-road", "At-fault collision"],
                 rows, notes)


def table_b2(per, models, rt, out) -> str:
    rows = []
    for m in ("v1", "vail", "vail_plus", "vail_pp"):
        s = stats(per[m])
        rows.append([models[m]["label"], s["passed"], f"{s['mean']:.4f}",
                     f"{float(rt[('wall_clock_987', m)]['value']):,.0f} s"])
    return write(out, "table_b2_submissions", "Table B2. Leaderboard submissions",
                 ["Submission", "Passed (eval 441)", "Mean score (eval 441)", "Official wall clock (987 rollouts)"], rows,
                 ["Official wall clock comes from the PAI-AV evaluation (limit 14,400 s); eval 441 columns from results/."])


def table_c(per, scenes, out) -> str:
    rows = []
    for key, label in SITUATIONS:
        ids = [s for s, r in scenes.items() if r["situation"] == key]
        n = len(ids)
        cells = [f"{label} ({n})"]
        for m in ("baseline", "v1", "vail_pp"):
            k = sum(per[m][s]["passed"] != "True" for s in ids)
            cells.append(f"{k} ({100 * k / n:.0f} %)")
        c = Counter(per["vail_pp"][s]["failure_type"] for s in ids if per["vail_pp"][s]["passed"] != "True")
        cells += [c.get(f, 0) for f in FAILS]
        rows.append(cells)
    tot = ["All (441)"] + [f"{stats(per[m])['failed']}" for m in ("baseline", "v1", "vail_pp")]
    c = stats(per["vail_pp"])
    rows.append(tot + [c[f] for f in FAILS])
    notes = ["Situation from the human (GT) path: net yaw for turns (60-150 deg) and U-turns (>= 150 deg); "
             "straight paths split into straight, gentle curve and lane change / shift by their lateral shape "
             "(src/vail_alpasim/eval/scene_composition.py)."]
    return write(out, "table_c_situations", "Table C. Failed scenes by driving situation",
                 ["Situation (scenes)", "Baseline failed", "V1 failed", "V2 failed", "V2: 4 m deviation", "V2: off-road",
                  "V2: at-fault collision"], rows, notes)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "out/tables")
    ap.add_argument("--check", action="store_true", help="compare with results/tables/")
    ap.add_argument("--per-scene", type=Path, default=R / "per_scene.csv")
    a = ap.parse_args()
    if a.check and a.per_scene.resolve() != (R / "per_scene.csv").resolve():
        ap.error("--check compares with the committed tables, which come from results/per_scene.csv")
    a.out.mkdir(parents=True, exist_ok=True)
    per, models, scenes, rt = load(a.per_scene)
    for m in per:
        assert len(per[m]) == 441, f"{m}: {len(per[m])} scenes"
    have = lambda ms: all(m in per for m in ms)  # noqa: E731
    parts = [table_a(per, rt, a.out)]
    for name, needs, fn in (("table_b_stages", STAGES, lambda: table_b(per, models, a.out)),
                            ("table_b2_submissions", ("v1", "vail", "vail_plus", "vail_pp"),
                             lambda: table_b2(per, models, rt, a.out))):
        if have(needs):
            parts.append(fn())
        else:
            print(f"skip {name}: no per-scene results for {[m for m in needs if m not in per]}", file=sys.stderr)
    parts.append(table_c(per, scenes, a.out))
    (a.out / "tables.md").write_text("\n".join(parts))
    print("\n".join(parts))
    if a.check:
        exp = R / "tables"
        bad = [p.name for p in sorted(a.out.iterdir()) if p.is_file()
               and (not (exp / p.name).exists() or (exp / p.name).read_bytes() != p.read_bytes())]
        if bad:
            print(f"DIFFERENT from results/tables/: {bad}", file=sys.stderr)
            return 1
        print(f"all {sum(1 for p in a.out.iterdir() if p.is_file())} table files match results/tables/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
