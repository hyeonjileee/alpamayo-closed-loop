#!/usr/bin/env python3
"""Step 4-②: choose the training states in every scene pack and tag them.

A state is a moment t0 on the 0.1 s render grid of a GT-follow pack. It is usable
when all four model cameras have frames at t0, t0-0.1, -0.2, -0.3 s, the driver's
ego poses cover the 1.6 s history, and the recorded GT covers the 6.4 s future.

Which moments (TRAIN.md, D37·D38):
  base        every 0.5 s
  dense 0.2 s where the right answer changes fast: the GT's next-3 s speed and
              heading profile differs most between neighbouring base states
              (top 10 % of each scene's changes)
              and inside closed-loop failure windows of the submission model
              (harmonizer off): from 3 s before it last left the GT by > 1 m
              until the failure, at most 6 s (collisions: the 3 s before it)

Tags from GT kinematics and logged actors (map tags: map_tags.py; CoC tags after step 4-③):
  highspeed_straight  speed > 15 m/s and |heading change over next 5 s| < 10 deg
  curve               10-30 deg over next 5 s
  turn                > 30 deg over next 5 s
  lead_closing        an actor ahead within 30 m and 1.8 m of the GT path, and the GT
                      slows by >= 1 m/s within 3 s (lead_stopped if that actor is still)
  cut_in              an actor 1.8-5 m off the GT path and ahead gets within 1.8 m in 3 s

    python select_states.py --packs <SFT_ROOT>/packs/off \
        --closedloop <SFT_ROOT>/closedloop_off <SFT_ROOT>/closedloop_off_part2 \
        --out <SFT_ROOT>/states
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

SCENES = Path("<HOME>/jm/SFT/scenes/scenes.csv")
REJECT = Path("<HOME>/jm/SFT/scenes/route_sanity_reject.txt")
CAMERAS = ("camera_cross_left_120fov", "camera_front_wide_120fov",
           "camera_cross_right_120fov", "camera_front_tele_30fov")
TICK = 100_000
HIST_US, FUT_US = 1_500_000, 6_400_000


def yaw_of(q: np.ndarray) -> np.ndarray:  # q = (x, y, z, w)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def failure_windows(roots: list[Path]) -> dict[str, tuple[int, int, str]]:
    """scene -> (window start us, failure us, reason) for real model failures.
    Infrastructure errors and route-sanity rejects are not failures."""
    out = {}
    for root in roots:
        for man in sorted(glob.glob(f"{root}/c*/chunk-manifest.json")):
            for r in json.load(open(man)).get("results") or []:
                reason = str(r.get("failure_reason") or "")
                if r.get("passed") or not reason or reason.startswith("<") or "sanity check" in reason:
                    continue
                scene = r["clipgt_id"]
                parq = glob.glob(f"{Path(man).parent}/rollouts/{scene}/*/metrics.parquet")
                if not parq:
                    continue
                m = pd.read_parquet(parq[0], columns=["name", "timestamps_us", "values"])
                piv = m.pivot_table(index="timestamps_us", columns="name", values="values", aggfunc="max").sort_index()
                t = piv.index.to_numpy(np.int64)
                if reason == "collision_at_fault":
                    hit = (piv.get("collision_front", 0) + piv.get("collision_lateral", 0)).to_numpy() > 0
                else:
                    hit = piv.get(reason, pd.Series(0, index=piv.index)).to_numpy() > 0
                if not hit.any():
                    continue
                ft = int(np.argmax(hit))
                dep = ft
                if reason != "collision_at_fault" and "lateral_dist_to_gt_trajectory" in piv:
                    lat = np.abs(piv["lateral_dist_to_gt_trajectory"].to_numpy())
                    over = lat[: ft + 1] > 1.0
                    if over.any():
                        dep = int(np.flatnonzero(over)[-1])
                        while dep > 0 and over[dep - 1]:
                            dep -= 1
                # 3 s before it last left the GT, but at most 6 s before the failure: a slow
                # drift can start very early and would otherwise densify half the scene
                start = max(int(t[dep]) - 3_000_000, int(t[ft]) - 6_000_000)
                out[scene] = (start, int(t[ft]), reason)
    return out


def scene_states(pack: str, split: str, fail: tuple[int, int, str] | None, dense_q: float) -> list[dict]:
    pack = Path(pack)
    z = np.load(pack / "scene.npz")
    meta = json.loads((pack / "meta.json").read_text())
    if meta["n_ticks"] < 150:
        return []
    frames = {c: set(z[f"frames_{c}"][:, 1].tolist()) for c in CAMERAS}
    gt_t, gt_xyz, gt_yaw = z["gt_t"], z["gt_xyz"], np.unwrap(yaw_of(z["gt_quat"]))
    ego_t = z["ego_t"]
    cand = []
    for t0 in sorted(frames[CAMERAS[1]]):
        if not all(t0 - k * TICK in frames[c] for c in CAMERAS for k in range(4)):
            continue
        if t0 - HIST_US < ego_t[0] or t0 > ego_t[-1] or t0 + FUT_US > gt_t[-1] or t0 - HIST_US < gt_t[0]:
            continue
        cand.append(int(t0))
    if not cand:
        return []
    cand = np.array(cand, np.int64)
    # GT kinematics on the 0.1 s grid
    grid = np.arange(cand[0] - HIST_US, cand[-1] + FUT_US + 1, TICK)
    gx, gy = np.interp(grid, gt_t, gt_xyz[:, 0]), np.interp(grid, gt_t, gt_xyz[:, 1])
    gyaw = np.interp(grid, gt_t, gt_yaw)
    gv = np.r_[0, np.hypot(np.diff(gx), np.diff(gy)) / 0.1]
    gv[0] = gv[1]
    gi = {int(t): i for i, t in enumerate(grid)}

    def future_profile(i):  # next 3 s: speed change (m/s) and heading change (5-deg units)
        k = np.arange(1, 31)
        return np.r_[(gv[i + k] - gv[i]) / 1.0, np.degrees(gyaw[i + k] - gyaw[i]) / 5.0]

    # base grid: every 0.5 s from the first usable moment
    base = cand[(cand - cand[0]) % 500_000 == 0]
    change = []
    for a, b in zip(base[:-1], base[1:]):
        change.append(float(np.sqrt(np.mean((future_profile(gi[int(b)]) - future_profile(gi[int(a)])) ** 2))))
    change = np.array(change)
    dense_windows = []
    if len(change):
        thr = np.quantile(change, dense_q)
        dense_windows += [(int(a), int(b), "label_change") for a, b, c in zip(base[:-1], base[1:], change) if c >= thr and c > 0]
    if fail is not None:
        dense_windows.append((fail[0], fail[1], "failure_window"))
    chosen = {int(t): {"base"} for t in base}
    for lo, hi, why in dense_windows:
        for t in cand[(cand >= lo) & (cand <= hi) & ((cand - cand[0]) % 200_000 == 0)]:
            chosen.setdefault(int(t), set()).add(why)

    # actors in the local frame (AABB centres), for lead / cut-in
    a_t, a_xyz = z["actor_t"], z["actor_xyz"]
    nav_t, nav_text = z["nav_t"], z["nav_text"]
    rows = []
    for t0, why in sorted(chosen.items()):
        i = gi[t0]
        c, s = np.cos(gyaw[i]), np.sin(gyaw[i])

        def to_rig(px, py):
            dx, dy = px - gx[i], py - gy[i]
            return c * dx + s * dy, -s * dx + c * dy

        fx, fy = to_rig(gx[i + 1:i + 65], gy[i + 1:i + 65])
        dh5 = float(np.degrees(gyaw[i + 50] - gyaw[i]))
        v0 = float(gv[i])
        tags = []
        if v0 > 15 and abs(dh5) < 10:
            tags.append("highspeed_straight")
        if 10 <= abs(dh5) <= 30:
            tags.append("curve")
        if abs(dh5) > 30:
            tags.append("turn")
        # sideways shift not explained by curvature: for an arc the chord direction is
        # the mean of start and end heading, so this is ~0 on curves and ~lane width on
        # a lane change (S-shape: heading returns, end point is offset)
        chord = np.arctan2(fy[49], fx[49])
        shift = float(np.hypot(fx[49], fy[49]) * np.sin(chord - np.radians(dh5) / 2))
        # (kept as a number only; the gt_lane_change tag comes from the map, map_tags.py:
        #  curve entries/exits with changing curvature fool any shape-only test)
        # actors at t0 and over the next 3 s, relative to the GT path
        ai = int(np.argmin(np.abs(a_t - t0)))
        if abs(int(a_t[ai]) - t0) <= 50_000 and a_xyz.shape[1]:
            ax, ay = to_rig(a_xyz[ai, :, 0], a_xyz[ai, :, 1])
            ok = np.isfinite(ax)
            path_x, path_y = np.r_[0, fx], np.r_[0, fy]
            def path_offset(px, py):
                d = np.hypot(path_x[:, None] - px[None], path_y[:, None] - py[None])
                return d.min(axis=0)
            off0 = np.full(ax.shape, np.inf)
            off0[ok] = path_offset(ax[ok], ay[ok])
            ahead = ok & (ax > 2) & (ax < 30) & (off0 < 1.8)
            slows = gv[i + 1:i + 31].min() <= v0 - 1.0
            if ahead.any() and slows:
                tags.append("lead_closing")
                j = int(np.argmin(np.where(ahead, ax, np.inf)))
                aj = min(ai + 10, len(a_t) - 1)
                bx, by = to_rig(a_xyz[aj, j, 0], a_xyz[aj, j, 1])
                if np.isfinite(bx) and np.hypot(bx - ax[j], by - ay[j]) < 0.5:
                    tags.append("lead_stopped")
            side = ok & (ax > 0) & (ax < 40) & (off0 >= 1.8) & (off0 < 5)
            if side.any():
                aj = min(ai + 30, len(a_t) - 1)
                bx, by = to_rig(a_xyz[aj, side, 0], a_xyz[aj, side, 1])
                fin = np.isfinite(bx)
                if fin.any() and (path_offset(bx[fin], by[fin]) < 1.8).any():
                    tags.append("cut_in")
        ni = int(np.searchsorted(nav_t, t0, side="right") - 1)
        rows.append({
            "scene_id": meta["scene_id"], "split": split, "t0_us": t0,
            "t_rel_s": round((t0 - int(gt_t[0])) / 1e6, 1), "why": ",".join(sorted(why)),
            "base": "base" in why, "tags": ",".join(tags), "speed_mps": round(v0, 2),
            "heading_change_5s_deg": round(dh5, 1), "lateral_5s_m": round(float(fy[49]), 2),
            "lane_shift_5s_m": round(shift, 2),
            "nav_text": str(nav_text[ni]) if ni >= 0 else "", "pack": str(pack),
            "fail_reason": fail[2] if fail else "",
        })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packs", type=Path, nargs="+", required=True)
    ap.add_argument("--closedloop", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dense-quantile", type=float, default=0.9, help="top 10 %% label changes get 0.2 s states")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    t0 = time.monotonic()
    sc = pd.read_csv(SCENES, dtype={"release": str}).set_index("scene_id")
    reject = set(REJECT.read_text().split()) if REJECT.exists() else set()
    fails = failure_windows(args.closedloop)
    packs = [p for root in args.packs for p in sorted(root.glob("clipgt-*")) if (p / "meta.json").exists()]
    packs = [p for p in packs if p.name not in reject and p.name in sc.index]
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(scene_states, str(p), sc.loc[p.name, "split"], fails.get(p.name), args.dense_quantile)
                for p in packs]
        for f in futs:
            rows += f.result()
    df = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out / "states.parquet", index=False)
    tag_counts = df.tags.str.get_dummies(sep=",").sum().sort_values(ascending=False).to_dict()
    summary = {
        "scenes": int(df.scene_id.nunique()), "states": len(df),
        "by_split": df.split.value_counts().to_dict(),
        "base": int(df.base.sum()), "dense_only": int((~df.base).sum()),
        "label_change": int(df.why.str.contains("label_change").sum()),
        "failure_window": int(df.why.str.contains("failure_window").sum()),
        "scenes_with_failure_window": int((df.fail_reason != "").groupby(df.scene_id).any().sum()),
        "untagged": int((df.tags == "").sum()), "tags": tag_counts,
        "nav": df.nav_text.str.extract(r"^(\w+ ?\w*)")[0].value_counts().to_dict(),
        "packs_skipped": len(packs) - int(df.scene_id.nunique()), "seconds": round(time.monotonic() - t0, 1),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
