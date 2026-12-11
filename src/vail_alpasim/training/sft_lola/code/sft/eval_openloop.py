#!/usr/bin/env python3
"""Open-loop evaluation of a LoRA checkpoint (or the original model) on validation
states, with the submission's own inference: the stored CoC (the VLM is frozen, so
the deployed model regenerates exactly this CoC), forced-CoC prefill, Q3 CFG with
diffusion seed 42, action_to_traj. Runs inside the image, one process per GPU.

Errors are measured at 1.6 s (one N=16 replan cycle; the main metric), 3 s and 5 s:
the plan point and the GT point at the same time, split along the GT heading at that
time into longitudinal (ahead/behind = speed and progress) and lateral (sideways).

    python eval_openloop.py --manifest M.parquet --subset pilot_val --lora <SFT_ROOT>/runs/x/lora_final.pt \
        --rank 16 --out <SFT_ROOT>/eval/x.parquet [--worker 0 --nworkers 4]
    python eval_openloop.py --summarize <SFT_ROOT>/eval/x.parquet [--baseline <SFT_ROOT>/eval/base.parquet]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HORIZONS = {"1.6s": 15, "3s": 29, "5s": 49}
WEAK_TAGS = ("coc_lane_change", "gt_lane_change", "highspeed_straight", "near_road_edge", "turn", "curve",
             "lead_closing", "lead_stopped", "cut_in")


def path_dev(pred_xy: np.ndarray, fut_xyz: np.ndarray, fut_rot: np.ndarray, k: int) -> float:
    """Largest distance of plan points 0..k from the human's PATH (not the time-aligned point), so a plan that is only
    late or early along the same path scores ~0 (D153, 10-14). The path is the current position + the 64 future points,
    extended 20 m backward along the current heading and 20 m forward along the final heading (a standing human gives a
    line, not a point, so creeping straight ahead is not counted as lateral)."""
    h_end = np.arctan2(fut_rot[-1, 1, 0], fut_rot[-1, 0, 0])
    pts = np.vstack([[-20.0, 0.0], [0.0, 0.0], fut_xyz[:, :2],
                     fut_xyz[-1, :2] + 20.0 * np.array([np.cos(h_end), np.sin(h_end)])])
    a, b = pts[:-1], pts[1:]
    ab = b - a
    q = pred_xy[: k + 1, None, :]
    t = np.clip(((q - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-9), 0.0, 1.0)
    d = np.linalg.norm(a + t[..., None] * ab - q, axis=-1).min(axis=1)
    return float(d.max())


def errors(pred_xyz: np.ndarray, fut_xyz: np.ndarray, fut_rot: np.ndarray) -> dict:
    out = {}
    for name, k in HORIZONS.items():
        out[f"pathdev_{name}"] = path_dev(pred_xyz[:, :2], fut_xyz, fut_rot, k)
    for name, k in HORIZONS.items():
        d = pred_xyz[k, :2] - fut_xyz[k, :2]
        h = np.arctan2(fut_rot[k, 1, 0], fut_rot[k, 0, 0])
        lon = d[0] * np.cos(h) + d[1] * np.sin(h)
        lat = -d[0] * np.sin(h) + d[1] * np.cos(h)
        out[f"err_{name}"] = float(np.hypot(*d))
        out[f"lon_{name}"] = float(lon)
        out[f"lat_{name}"] = float(lat)
    return out


def summarize(path: Path, baseline: Path | None) -> dict:
    import pandas as pd
    d = pd.read_parquet(path)
    def stats(x):
        return {"n": len(x), **{f"{m}_{h}": round(float(x[f"{m}_{h}"].abs().mean()), 4)
                                for h in HORIZONS for m in ("err", "lat", "lon")}}
    tags = d.tags.fillna("")
    weak = tags.apply(lambda t: any(w in t.split(",") for w in WEAK_TAGS))
    s = {"all": stats(d), "normal": stats(d[~weak]), "weak": stats(d[weak])}
    for t in WEAK_TAGS:
        m = tags.str.split(",").apply(lambda xs: t in xs)
        if m.sum() >= 20:
            s[t] = stats(d[m])
    if baseline is not None:
        b = pd.read_parquet(baseline).set_index(["scene_id", "t0_us"])
        j = d.set_index(["scene_id", "t0_us"]).join(b[["err_1.6s"]], rsuffix="_base", how="inner")
        diff = j["err_1.6s"] - j["err_1.6s_base"]
        s["paired_vs_baseline_1.6s"] = {"n": len(j), "mean_diff_m": round(float(diff.mean()), 4),
                                        "se_m": round(float(diff.std(ddof=1) / np.sqrt(len(j))), 4),
                                        "better_frac": round(float((diff < 0).mean()), 3)}
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--subset", default="pilot_val")
    ap.add_argument("--coc-dir", type=Path, default=Path("<SFT_ROOT>/coc"))
    ap.add_argument("--lora", type=Path, default=None)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--fixed-w", type=float, default=None, help="use a fixed CFG weight instead of Q3")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--pose-slack", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="first N states (smoke tests)")
    ap.add_argument("--scenes-with-coc", action="store_true", help="only scenes whose CoC file exists")
    ap.add_argument("--summarize", type=Path, default=None)
    ap.add_argument("--baseline", type=Path, default=None)
    args = ap.parse_args()
    if args.summarize:
        print(json.dumps(summarize(args.summarize, args.baseline), indent=1))
        return 0

    import pandas as pd
    import torch
    import data
    import lora as lora_mod
    from gen_coc import Runner

    slack = args.pose_slack if args.pose_slack is not None else int(Path("<SFT_ROOT>/coc/POSE_SLACK").read_text().strip() or 0)
    man = data.select_subset(pd.read_parquet(args.manifest), args.subset).sort_values(["scene_id", "t0_us"]).reset_index(drop=True)
    if args.scenes_with_coc:
        man = man[[ (args.coc_dir / f"{x}.npz").exists() for x in man.scene_id ]]
    man = man.iloc[args.worker::args.nworkers]
    if args.limit:
        man = man.head(args.limit)
    run = Runner("cuda:0")
    if args.lora is not None:
        lora_mod.inject(run.model, rank=args.rank, alpha=args.alpha or 2.0 * args.rank)
        lora_mod.load_state_dict(run.model, torch.load(args.lora, map_location="cpu"))
    if args.fixed_w is not None:
        run.policy = None
    rows, cocs = [], {}
    for r in man.itertuples():
        if r.scene_id not in cocs:
            cocs = {r.scene_id: data.coc_table(args.coc_dir, r.scene_id)}
        coc = cocs[r.scene_id].get(int(r.t0_us))
        if coc is None:
            continue
        mi = run.inputs(r.pack, int(r.t0_us), r.nav_text, slack)
        res = run.infer_with_coc(mi, r.nav_text, coc["coc"], coc["ppl"], fixed_w=args.fixed_w)
        fx, fr = data.future_label(data.load_pack(r.pack), int(r.t0_us), slack)
        rows.append({"scene_id": r.scene_id, "t0_us": int(r.t0_us), "tags": r.tags,
                     **errors(res["pred_xyz"], fx, fr), "weights": res["weights"],
                     "same_as_gen": bool(np.array_equal(res["pred_xyz"], np.asarray(coc["pred_xyz"])))})
    out = args.out if args.nworkers == 1 else args.out.with_name(f"{args.out.stem}.w{args.worker}.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out, index=False)
    print(f"wrote {out} ({len(rows)} states)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
