#!/usr/bin/env python3
"""Step 4-④: training manifest — baseline errors, CoC tags, weak categories, weights,
pilot subsets. CPU (alpasim venv). Inputs are the selected/tagged states and the
gen_coc.py outputs (CoC and the original model's Q3 plan per state).

Per state:
  baseline errors   original model (B858 Q3) plan vs GT at 1.6 / 3 / 5 s, longitudinal
                    and lateral along the GT heading (same as eval_openloop.py)
  wrong             err@1.6s > 0.5 m or |lat@5s| > 1.0 m or |lon@3s| > 1.0 m
  CoC tags          coc_lane_change (lane change / overtake / pass / move into a lane),
                    coc_nudge
  category          first match in this order (specific before broad), mapped to the
                    441 failure causes: L1 CoC lane change or nudge while the GT keeps its
                    lane (43) · L6 near_road_edge (18) · L34 turn/curve (12) ·
                    C lead_closing/lead_stopped/cut_in (13) · L2 gt_lane_change (3) ·
                    L5 highspeed_straight (19)

Weights (relative; train.py draws a fixed number of samples ∝ weight):
  every state 1; states that are both wrong and in a category get more, so that
  together they take half of all draws, split between categories by their 441
  failure counts; per-state weight clipped to [1, 20]. So states the model already
  handles keep at least half of the draws (the intent of "normal driving ≥ 50 %").

Subsets: split (train/val), pilot_scene (300 train scenes), pilot_val (1,000 val
states: 500 with a weak tag, 500 without).

    python build_manifest.py --states <SFT_ROOT>/states_all/states_map.parquet --out <SFT_ROOT>/manifest.parquet
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import data
from eval_openloop import WEAK_TAGS, errors

SHARE = {"L1": 43, "L6": 18, "L34": 12, "C": 13, "L2": 3, "L5": 19}
LANE_RE = re.compile(r"\b(lane change|change lanes?|changing lanes?|overtak\w*|pass(?:ing)? the|"
                     r"(?:move|merge|shift)\w* (?:in)?to the (?:left|right) lane)\b", re.I)
NUDGE_RE = re.compile(r"\bnudg\w*", re.I)


def scene_rows(scene: str, rows: list[dict], coc_dir: str, slack: int) -> list[dict]:
    table = data.coc_table(Path(coc_dir), scene)
    if not table:
        return []
    z = data.load_pack(rows[0]["pack"])
    out = []
    for r in rows:
        c = table.get(int(r["t0_us"]))
        if c is None:
            continue
        t0 = int(r["t0_us"])
        fx, fr = data.future_label(z, t0, slack)
        ego = data._ego_traj(z, t0, slack)
        pose0 = ego.interpolate(np.array([t0], np.uint64)).last_pose
        h = np.asarray(ego.interpolate(np.array([t0 - 100_000, t0], np.uint64)).transform(pose0.inverse()).positions)
        v0 = float(np.linalg.norm(h[1, :2] - h[0, :2]) / 0.1)
        accel = 2 * (float(np.linalg.norm(fx[15, :2])) - v0 * 1.6) / 1.6 ** 2  # mean GT accel over the first 1.6 s
        out.append({**r, "coc": c["coc"], "ppl": c["ppl"], "v0": v0, "accel_1p6": accel,
                    **errors(np.asarray(c["pred_xyz"]), fx, fr)})
    return out


def category(tags: set[str]) -> str:
    if ("coc_lane_change" in tags or "coc_nudge" in tags) and "gt_lane_change" not in tags:
        return "L1"
    for cat, members in (("L6", {"near_road_edge"}), ("L34", {"turn", "curve"}),
                         ("C", {"lead_closing", "lead_stopped", "cut_in"}), ("L2", {"gt_lane_change"}),
                         ("L5", {"highspeed_straight"})):
        if tags & members:
            return cat
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", type=Path, required=True)
    ap.add_argument("--coc-dir", type=Path, default=Path("<SFT_ROOT>/coc"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--weak-share", type=float, default=0.5)
    ap.add_argument("--max-weight", type=float, default=20.0)
    ap.add_argument("--pilot-scenes", type=int, default=300)
    ap.add_argument("--pilot-val", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261005)
    ap.add_argument("--no-accel-balance", action="store_true")
    args = ap.parse_args()
    slack = int((args.coc_dir / "POSE_SLACK").read_text().strip() or 0)

    st = pd.read_parquet(args.states)
    groups = {s: g.to_dict("records") for s, g in st.groupby("scene_id")}
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for res in ex.map(scene_rows, groups.keys(), groups.values(), [str(args.coc_dir)] * len(groups),
                          [slack] * len(groups)):
            rows += res
    m = pd.DataFrame(rows)
    coc_tags = [",".join([t for t, rx in (("coc_lane_change", LANE_RE), ("coc_nudge", NUDGE_RE)) if rx.search(c)])
                for c in m.coc]
    m["tags"] = [",".join(x for x in (a.split(",") + b.split(",")) if x) for a, b in zip(m.tags.fillna(""), coc_tags)]
    m["category"] = [category(set(t.split(","))) for t in m.tags]
    m["wrong"] = (m["err_1.6s"] > 0.5) | (m["lat_5s"].abs() > 1.0) | (m["lon_3s"].abs() > 1.0)

    m["weight"] = 1.0
    tr = m.split == "train"
    weak = tr & m.wrong & (m.category != "")
    base_mass = float((tr & ~weak).sum())
    total_share = sum(SHARE.values())
    realized = {}
    for cat, share in SHARE.items():
        idx = weak & (m.category == cat)
        n = int(idx.sum())
        if n == 0:
            realized[cat] = {"n": 0}
            continue
        want = args.weak_share / (1 - args.weak_share) * base_mass * share / total_share
        w = float(np.clip(want / n, 1.0, args.max_weight))
        m.loc[idx, "weight"] = w
        realized[cat] = {"n": n, "weight": round(w, 2)}
    # D57: the category boosts must not change how often the model sees braking vs
    # cruising vs accelerating. The first pilot drew -0.13 m/s^2 on average against
    # -0.03 in validation and learned to plan ~0.1 m slower over 1.6 s. Rescale the
    # weights so the weighted share of each GT-acceleration bin equals its plain share.
    edges = [-np.inf, -1.5, -0.5, 0.5, 1.5, np.inf]
    m["accel_bin"] = pd.cut(m["accel_1p6"], edges, labels=False)
    accel_fix = {}
    if not args.no_accel_balance:
        for b in range(len(edges) - 1):
            idx = tr & (m.accel_bin == b)
            plain = idx.sum() / tr.sum()
            weighted = m.loc[idx, "weight"].sum() / m.loc[tr, "weight"].sum()
            f = float(plain / weighted) if weighted > 0 else 1.0
            m.loc[idx, "weight"] *= f
            accel_fix[int(b)] = round(f, 3)
    mass = m.loc[tr, "weight"].sum()
    for cat in SHARE:
        if realized[cat].get("n"):
            realized[cat]["draw_share"] = round(float(m.loc[weak & (m.category == cat), "weight"].sum() / mass), 4)

    rng = np.random.default_rng(args.seed)
    train_scenes = sorted(m.loc[tr, "scene_id"].unique())
    pilot = set(rng.choice(train_scenes, size=min(args.pilot_scenes, len(train_scenes)), replace=False))
    m["pilot_scene"] = m.scene_id.isin(pilot) & tr
    va = m.split == "val"
    has_weak = m.tags.apply(lambda t: any(w in t.split(",") for w in WEAK_TAGS))
    half = args.pilot_val // 2
    pv = []
    for mask in (va & has_weak, va & ~has_weak):
        ids = np.flatnonzero(mask.to_numpy())
        pv += list(rng.choice(ids, size=min(half, len(ids)), replace=False))
    m["pilot_val"] = False
    m.loc[m.index[pv], "pilot_val"] = True
    m.to_parquet(args.out, index=False)

    summary = {
        "states": len(m), "scenes": int(m.scene_id.nunique()), "by_split": m.split.value_counts().to_dict(),
        "wrong_frac_train": round(float(m.loc[tr, "wrong"].mean()), 3),
        "baseline_train": {h: round(float(m.loc[tr, f"err_{h}"].mean()), 3) for h in ("1.6s", "3s", "5s")},
        "category_counts_train": m.loc[tr, "category"].replace("", "none").value_counts().to_dict(),
        "weak_categories": realized,
        "draw_share_not_weak": round(float(m.loc[tr & ~weak, "weight"].sum() / mass), 3),
        "coc_tags": {t: int(m.tags.str.split(",").apply(lambda xs: t in xs).sum()) for t in ("coc_lane_change", "coc_nudge")},
        "pilot_scene_states": int(m.pilot_scene.sum()), "pilot_val_states": int(m.pilot_val.sum()),
        "accel_balance_factors": accel_fix,
        "mean_accel": {"train_plain": round(float(m.loc[tr, "accel_1p6"].mean()), 3),
                       "train_weighted": round(float(np.average(m.loc[tr, "accel_1p6"], weights=m.loc[tr, "weight"])), 3),
                       "val": round(float(m.loc[m.split == "val", "accel_1p6"].mean()), 3)},
        "pose_slack_us": slack,
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
