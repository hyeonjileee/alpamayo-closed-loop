#!/usr/bin/env python3
"""AlpaSim run(s) -> per-scene rows in the format of results/per_scene.csv.

    python3 scripts/score_run.py --model vail_pp --scenes OUT/scenes.txt -o OUT/per_scene.csv RUN_DIR [RUN_DIR ...]

RUN_DIR is a `wizard.log_dir` of an AlpaSim run (scripts/run_eval.sh makes one per NuRec release). The score,
pass / fail and failure type come from RUN_DIR/aggregate/results-summary.json, written by the scorer of the AlpaSim
checkout that ran it (NVlabs/alpasim e2e_challenge @ 1b024f0 = PR #215). The failure time is recomputed from the
rollout's metrics.parquet with src/vail_alpasim/eval/scoring_events.py (needs pandas + pyarrow; without them the
column is left empty). One rollout per scene is expected; with more, the first is kept and a warning is printed.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLS = ["scene_id", "model", "passed", "failure_type", "failure_time_s", "progress", "score"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--model", required=True, help="model id as in results/models.csv (baseline, v1, vail_pp, ...)")
    ap.add_argument("--scenes", type=Path, help="scene list the runs must cover exactly")
    ap.add_argument("-o", "--out", type=Path, required=True)
    a = ap.parse_args()
    try:
        sys.path.insert(0, str(ROOT / "src"))
        from vail_alpasim.eval.scoring_events import official_events
    except ImportError as e:
        print(f"failure times left empty ({e})", file=sys.stderr)
        official_events = None

    first: dict[str, tuple[dict, Path]] = {}
    n = 0
    for run in a.runs:
        for r in json.loads((run / "aggregate/results-summary.json").read_text())["rollouts"]:
            n += 1
            first.setdefault(r["clipgt_id"], (r, run))
    if n != len(first):
        print(f"warning: {n} rollouts for {len(first)} scenes; keeping the first per scene", file=sys.stderr)
    if a.scenes:
        want = {l.strip() for l in open(a.scenes) if l.strip()}
        if set(first) != want:
            print(f"scene set differs from {a.scenes}: missing {len(want - set(first))}, extra {len(set(first) - want)}",
                  file=sys.stderr)
            return 1
    rows = []
    for s in sorted(first):
        r, run = first[s]
        passed = r["failure_reason"] is None
        t = ""
        if not passed and official_events is not None:
            p = run / "rollouts" / s / r["rollout_id"] / "metrics.parquet"
            if p.exists():
                ev = official_events(p)
                if ev["fail"] == r["failure_reason"] and ev["fail_us"] is not None:
                    t = f"{(ev['fail_us'] - ev['t0_us']) / 1e6:.1f}"
        pcr = (r.get("metrics") or {}).get("progress_clipped_rel")
        rows.append({"scene_id": s, "model": a.model, "passed": passed, "failure_type": r["failure_reason"] or "",
                     "failure_time_s": t, "progress": "" if pcr is None else f"{float(pcr):.4f}",
                     "score": f"{float(r['score']):.4f}"})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    ok = sum(r["passed"] for r in rows)
    print(f"{a.out}: {a.model} {len(rows)} scenes, passed {ok}, mean {sum(float(r['score']) for r in rows) / len(rows):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
