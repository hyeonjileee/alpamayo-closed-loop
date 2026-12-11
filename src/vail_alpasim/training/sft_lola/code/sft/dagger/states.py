#!/usr/bin/env python3
"""DAgger states: which moments of a closed-loop run become training (or dagger_val) states. DAGGER.md 5.

Per rollout, every 0.1 s tick is measured against the recorded human path (planner.GTPath: the car's rig position
projected on the human's rig path) and kept as a candidate when all hold (5.0 "a state is used when four conditions hold"):
  1. after the human-driven start (official eval_relevant)        2. before the official cut (first contact incl.
     rear, offroad, or 4 m corridor)                                 3. > 0.5 m of recorded path left
  4. >= 3.5 s of recorded time left, and the path ahead covers 3.5 s at the current speed (unless the recording ends
     stopped: the label stops on it)
and none of: heading error > 20 deg, slower than 1 m/s while >= 0.3 m off, reversing.

Bands (5.0 table):        lateral |d|, other condition                          which ticks
  A  reference            < 0.3 m, |lag| < 2 m                                   inference ticks, 4 per scene
  B                       0.3-1.0 m, moving outward >= 0.2 m/s or heading out    inference + 0.5 s grid
  C                       1.0-1.5 m                                              inference + 0.5 s grid
  D                       1.5-4.0 m                                              inference + 0.2 s grid
  E  longitudinal         < 0.5 m, > 5 m behind and > 1 m/s slower; or closing   inference + 0.5 s grid, 4 per scene
                          on a stopped recording end ahead of / faster than the human
  B and C use the 0.2 s grid when the human was at >= 54 km/h. B-D together: at most 16 per scene, the 2 earliest
  moments of every excursion first.
Lane filter (|d| >= 1 m, map lanes): drop when the car is wholly inside another same-direction lane and either the
  human was in that lane 20 m earlier (the human changed lanes; the reason is not visible) or nothing in the last
  1.5 s shows it leaving (|d| grew < 0.5 m and heading not outward). Between lanes, outside lanes, the human's lane or
  an opposite lane: kept.
Per state it stores what the manifest needs: band, inference tick or not, lateral / heading / lag / speeds, outward,
fast, the excursion it belongs to, whether that excursion ended in a failure and the time to it (D80 weights).

    python states.py --roots R1 R2 ... --scenes train1628.txt --round r0 --out states.parquet [--workers 16]
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
import zlib
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

TICK_US = 100_000
FAST = 15.0           # 54 km/h
CAP_BCD, CAP_A, CAP_E, CAP_F, EARLY_PER_EXC = 16, 4, 4, 6, 2


def _lanes_containing(vmap, xyz, yaw, poly=None):
    """Lanes whose polygon contains the polygon (or the point); xyz = box centre with its height (the map query is
    3-D, like the offroad scorer's)."""
    import shapely
    from eval.scorers.offroad import _get_lane_polygon
    xy = xyz[:2]
    lanes = vmap.get_current_lane(np.array([xyz[0], xyz[1], xyz[2], yaw]), max_dist=6, max_heading_error=2 * np.pi)
    geom = poly if poly is not None else shapely.geometry.Point(xy[0], xy[1])
    return [l for l in lanes if _get_lane_polygon(l).contains(geom)]


def _lane_heading(lane, xy):
    pts = np.asarray(lane.center.points)
    i = int(np.argmin(np.hypot(pts[:, 0] - xy[0], pts[:, 1] - xy[1])))
    if pts.shape[1] >= 4:
        return float(pts[i, 3])
    j = min(i + 1, len(pts) - 1)
    k = max(j - 1, 0)
    return float(math.atan2(pts[j, 1] - pts[k, 1], pts[j, 0] - pts[k, 0]))


def lane_relation(T, s, ego_xyz, ego_yaw, ego_poly) -> tuple[str, bool]:
    """('human_lane' | 'between' | 'opposite' | 'other_same_dir', human_was_here_20m_ago)."""
    vm = T.vmap
    if vm is None:
        return "between", False
    lanes = _lanes_containing(vm, ego_xyz, ego_yaw, ego_poly)
    if not lanes:
        return "between", False
    fx, fz = float(T.r2a.vec3[0]), float(T.r2a.vec3[2])

    def gt_box(sq):
        X, Y, Z, YAW, _ = T.gt.at(sq)
        return (float(X) + fx * math.cos(float(YAW)), float(Y) + fx * math.sin(float(YAW)), float(Z) + fz), float(YAW)
    gxyz, YAW = gt_box(s)
    ego_xy = ego_xyz[:2]
    gt_lanes = {l.id for l in _lanes_containing(vm, gxyz, YAW)}
    ids = {l.id for l in lanes}
    if ids & gt_lanes:
        return "human_lane", False
    same_dir = [l for l in lanes if abs((_lane_heading(l, ego_xy) - YAW + math.pi) % (2 * math.pi) - math.pi) < math.radians(45)]
    if not same_dir:
        return "opposite", False
    bxyz, YAWb = gt_box(max(0.0, s - 20.0))
    back = {l.id for l in _lanes_containing(vm, bxyz, YAWb)}
    return "other_same_dir", bool(back & {l.id for l in same_dir})


def rollout_states(asl: str, run_dir: str, round_tag: str) -> list[dict]:
    import rollout_io as rio
    import planner as PL
    import sim as S
    R = rio.load_rollout(asl, run_dir)
    if "EGO" not in R.inp.actor_trajectories or R.csv is None:
        return []                                         # broken run (no ego track / controller log)
    T = PL.Teacher(R)
    g = T.gt
    w = rio.metrics_wide(R.inp, R.cfg)
    o = rio.outcome(w, R.cfg)
    if o.get("failure_reason") == "no_rows" or "t_first_us" not in o:
        return []
    t_first, t_cut = int(o["t_first_us"]), int(o["t_cut_us"])
    failed_run = o["failure_reason"] is not None
    csv = R.csv.drop_duplicates("timestamp_us").reset_index(drop=True)
    inf = {int(t) for t, r in R.driver.items() if len(r.trajectory.poses) >= 65}
    t_gt_end = int(g.t_us[-1])
    rows = []
    for r in csv.itertuples():
        t = int(r.timestamp_us)
        if t < t_first or (failed_run and t >= t_cut) or (not failed_run and t > t_cut):
            continue
        pose = S.csv_pose(r)
        xy = np.asarray(pose.vec3[:2], dtype=float)
        pr = g.project_full(xy, float(pose.yaw()), t, math.radians(90))
        if pr is None:
            continue
        s, d, psi, along = pr
        rows.append({"t0_us": t, "s": s, "d": d, "psi": psi, "along": along, "v": float(r.vx), "a": float(r.acceleration),
                     "wz": float(r.wz), "x": xy[0], "y": xy[1], "yaw": float(pose.yaw())})
    if not rows:
        return []
    df = pd.DataFrame(rows)
    df["ad"] = df.d.abs()
    df["v_gt"] = np.interp(df.t0_us, g.t_us, g.v_t)
    df["lag"] = np.array([g.s_at_time(int(t)) for t in df.t0_us]) - df.s
    # outward speed over the last 0.5 s and the |d| growth over the last 1.5 s (ticks are 0.1 s apart)
    ad = df.ad.to_numpy()

    def lagged(x, k):
        return np.r_[np.full(min(k, len(x)), np.nan), x[:-k]] if len(x) > k else np.full(len(x), np.nan)
    df["u"] = (ad - lagged(ad, 5)) / 0.5
    df["grow15"] = ad - lagged(ad, 15)
    df["head_out"] = np.degrees(df.psi * np.sign(df.d))
    df["is_inf"] = df.t0_us.isin(inf)
    rel = (df.t0_us - t_first) // TICK_US
    df["fast"] = df.v_gt >= FAST
    df["on_grid"] = np.where(df.fast, rel % 2 == 0, rel % 5 == 0)
    df["on_grid5"] = rel % 5 == 0
    # validity
    left_m = g.L_rec - df.s
    path_ok = (left_m > 0.5) & (g.end_stopped | (left_m >= 3.5 * np.maximum(df.v, df.v_gt)))
    time_ok = (t_gt_end - df.t0_us) >= 3_500_000
    excl = (np.abs(np.degrees(df.psi)) > 20) | ((df.v < 1.0) & (df.ad >= 0.3)) | (df.v < -0.1) | (df.along > 0.3)
    df["valid"] = path_ok & time_ok & ~excl
    # excursions (|d| >= 0.3, contiguous) and their end
    exc = np.zeros(len(df), dtype=int)
    cur = 0
    for i in range(len(df)):
        if ad[i] >= 0.3:
            if i == 0 or ad[i - 1] < 0.3:
                cur += 1
            exc[i] = cur
    df["exc_id"] = exc
    df["exc_failed"] = False
    for e in range(1, cur + 1):
        m = exc == e
        last = int(np.flatnonzero(m)[-1])
        if failed_run and last == len(df) - 1:          # never came back before the cut, and the run failed
            df.loc[m, "exc_failed"] = True
    df["ttf_s"] = np.where(df.exc_failed, (t_cut - df.t0_us) / 1e6, np.nan)
    df["outward"] = (df.u >= 0.2) | (df.head_out >= 1.5)
    # bands
    band = np.full(len(df), "", dtype=object)
    band[(df.ad < 0.3) & (df.lag.abs() < 2.0)] = "A"
    band[(df.ad >= 0.3) & (df.ad < 1.0) & df.outward] = "B"
    band[(df.ad >= 1.0) & (df.ad < 1.5)] = "C"
    band[(df.ad >= 1.5) & (df.ad < 4.0)] = "D"
    slow_behind = (df.ad < 0.5) & (df.lag > 5.0) & (df.v_gt - df.v > 1.0)
    closing_end = (df.ad < 0.5) & bool(g.end_stopped) & ((g.L_rec - df.s) < 40.0) & ((df.lag < -2.0) | (df.v - df.v_gt > 1.0))
    band[(band == "") & (slow_behind | closing_end)] = "E"
    # F: 1-4 s before an official failure, whatever the sideways distance. Half of the round-0 offroad failures
    # never got 1 m off the human path (85/160) and 15 of 54 collisions never 0.5 m; slow small drifts are not
    # "moving outward" for B, so these moments were nearly absent (verify round 1, 10-08).
    if failed_run:
        ttf_all = (t_cut - df.t0_us.to_numpy()) / 1e6
        pre = (ttf_all >= 1.0) & (ttf_all <= 4.0) & np.isin(band, ["", "A", "E"])
        band[pre] = "F"
        df.loc[pre, "exc_failed"] = True
        df.loc[pre, "ttf_s"] = ttf_all[pre]
    df["band"] = band
    # which ticks
    tick_ok = np.where(df.band == "A", df.is_inf,
               np.where(df.band == "D", df.is_inf | (rel % 2 == 0),
               np.where(np.isin(df.band, ["B", "C"]), df.is_inf | df.on_grid,
               np.where(np.isin(df.band, ["E", "F"]), df.is_inf | df.on_grid5, False))))
    cand = df[df.valid & (df.band != "") & tick_ok].copy()
    # lane filter for |d| >= 1 m
    cand["lane_rel"], cand["human_changed"] = "", False
    need = cand.ad >= 1.0
    if need.any():
        row_of = {int(t): i for i, t in enumerate(csv.timestamp_us.to_numpy())}
        tr = T._aabb_traj([int(t) for t in cand.t0_us[need]],
                          [S.csv_pose(csv.iloc[row_of[int(t)]]) for t in cand.t0_us[need]])
        polys = tr.to_polygons()
        for j, (ix, r) in enumerate(cand[need].iterrows()):
            pa = tr.get_pose(j)
            rel_, hc = lane_relation(T, r.s, np.asarray(pa.vec3, float), float(pa.yaw()), polys[j])
            cand.at[ix, "lane_rel"], cand.at[ix, "human_changed"] = rel_, hc
    no_cue = (cand.grow15.fillna(0) < 0.5) & (cand.head_out < 1.5)
    lane_drop = (cand.lane_rel == "other_same_dir") & (cand.human_changed | no_cue)
    cand["drop"] = np.where(lane_drop, "lane", "")
    keep = cand[cand["drop"] == ""].copy()
    # caps
    rng = np.random.default_rng(zlib.crc32(f"{round_tag}|{R.scene_id}".encode()))
    sel = []
    for b, cap in (("A", CAP_A), ("E", CAP_E), ("F", CAP_F)):
        idx = keep.index[keep.band == b].to_numpy()
        sel += list(rng.choice(idx, size=min(cap, len(idx)), replace=False)) if len(idx) else []
    bcd = keep[keep.band.isin(["B", "C", "D"])]
    if len(bcd) <= CAP_BCD:
        sel += list(bcd.index)
    else:
        early = [i for _, gx in bcd.groupby("exc_id") for i in gx.sort_values("t0_us").index[:EARLY_PER_EXC]]
        early = early[:CAP_BCD]
        rest = [i for i in bcd.index if i not in set(early)]
        sel += early + list(rng.choice(rest, size=CAP_BCD - len(early), replace=False))
    keep["selected"] = keep.index.isin(sel)
    out = keep.assign(round=round_tag, scene_id=R.scene_id, session_uuid=R.rollout_id, run_dir=run_dir, asl=asl,
                      run_failed=failed_run, run_reason=o["failure_reason"], t_first_us=t_first, t_cut_us=t_cut,
                      gt_end_stopped=bool(g.end_stopped))
    out["moment_id"] = out["round"] + "|" + out.scene_id + "|" + out.t0_us.astype(str)
    lane_dropped = int((cand["drop"] == "lane").sum())
    recs = out.to_dict("records")
    for rr in recs:
        rr["lane_dropped_in_rollout"] = lane_dropped
    return recs


def find_rollouts(roots: list[str], allow: set | None) -> list[tuple[str, str]]:
    """(asl, run_dir) per scene; later roots win (reruns override, as in the pipeline)."""
    pick = {}
    for root in roots:
        for cm in sorted(glob.glob(f"{root}/c*/chunk-manifest.json")):
            run_dir = str(Path(cm).parent)
            ok = {r["clipgt_id"] for r in json.load(open(cm)).get("results", []) if r.get("status") in ("pass", "fail")}
            for asl in glob.glob(f"{run_dir}/rollouts/*/*/rollout.asl"):
                sc = Path(asl).parts[-3]
                if sc in ok and (allow is None or sc in allow):
                    pick[sc] = (asl, run_dir)
    return sorted(pick.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--scenes", default=None)
    ap.add_argument("--round", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-rollouts", type=int, default=0)
    args = ap.parse_args()
    allow = set(Path(args.scenes).read_text().split()) if args.scenes else None
    todo = find_rollouts(args.roots, allow)
    if args.max_rollouts:
        todo = todo[: args.max_rollouts]
    t0 = time.time()
    rows, errors = [], []
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(rollout_states, a, rd, args.round): a for a, rd in todo}
        for i, f in enumerate(as_completed(futs)):
            try:
                rows.extend(f.result())
            except Exception as e:
                errors.append({"asl": futs[f], "error": repr(e)[:300], "tb": traceback.format_exc()[-400:]})
            if (i + 1) % 50 == 0 or i + 1 == len(futs):
                print(f"{i + 1}/{len(futs)} rollouts, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(args.out)
    if errors:
        pd.DataFrame(errors).to_parquet(str(args.out).replace(".parquet", "_errors.parquet"))
    sel = df[df.selected]
    print(f"rollouts {len(todo)} (errors {len(errors)}); candidates {len(df)}, selected {len(sel)} "
          f"| by band {sel.band.value_counts().sort_index().to_dict()} | inference ticks {int(sel.is_inf.sum())} "
          f"| failed-excursion moments {int(sel.exc_failed.sum())} (ttf<1s {int((sel.ttf_s < 1).sum())}) | fast {int(sel.fast.sum())}")


if __name__ == "__main__":
    main()
