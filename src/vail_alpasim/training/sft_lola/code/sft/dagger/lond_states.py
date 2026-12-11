#!/usr/bin/env python3
"""lonD states and labels (D158, D159; SFT session 10-15; DAGGER.md 15): the moments of the collection model's own
closed-loop drives where the speed lesson is taught, and the human's speed as the label.

Per rollout, every FRESH plan (a driver response with 65 poses = an inference tick; every 1.6 s at N=16) inside the
scored window, measured against the recorded human path (planner.GTPath, the same projection as states.py):
  lag      human progress at t0 - car progress (+ = the car is behind); d sideways offset (+ = left); psi heading error
  v, v_gt  car speed (controller CSV) and human speed at t0
  on_track |lag| < 0.5 m, |d| < 0.5 m, |v - v_gt| < 1.5 m/s, |psi| < 5 deg: the car is where and when the human was,
           so the human's next move is the label and the signals / other cars run on the human's clock (DAGGER.md 15.3)
  d16, d3  plan deficit at 1.6 / 3.0 s = human progress over tau - the driver's own plan's progress over tau, along the
           human path (+ = the plan is behind the human = a "faster" lesson). The plan is the one the car executed
           (deployment Q3 w and noise), read from the drive record: no GPU
  group    the human's situation from its future speed, sft/lon_features.py rules (LEAD needs map tags -> not here)
  dh25     human speed change over the next 2.5 s (< -1 m/s = the human brakes; DAGGER.md 15.12 "slower" lessons)
  onset    first time the lag passes 2 m, and the last time before it with lag < 0.5 m (lon_onset_r1.py); dt_onset =
           t0 - onset (s; <= 0 = at or before the onset)
Label, on-track moments only: the human's next 6.4 s (64 points at 0.1 s) in the HUMAN's own frame at t0, used as the
car's future in the car's frame (re-anchored). This is data.future_label with the human's pose instead of the ego's, so
the < 0.5 m offset between car and human is not in the label (no position catch-up); the < 1.5 m/s speed gap remains
(speed toward the human's). Loss mask: the recorded time (all valid when the recording ends stopped, as labels.py).
  lab_v05  the label's mean speed over its first 0.5 s, to check the implied start against the car speed v
Validity as states.py: after the human-driven start, before the official cut, >= 3.5 s of recorded time left, path left,
heading error < 20 deg, not reversing.
Writes one row per valid fresh plan with the columns pack.py (asl, session_uuid, t0_us, selected = on_track) and
nav_conflict.py (asl, run_dir, t0_us, ok, future_xyz) read.

    python lond_states.py --roots R R_rerun --round lond --out lond_b00.parquet [--scenes list.txt] [--workers 12]
"""
from __future__ import annotations

import argparse
import math
import sys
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
N_FUTURE = 64
ON_LAG, ON_D, ON_DV, ON_PSI = 0.5, 0.5, 1.5, math.radians(5.0)


def lon_group(v0, v3, v5, vmin5, vmax3) -> str:
    """sft/lon_features.py group() without the tag-based LEAD."""
    if v0 < 0.5 and vmax3 < 0.5:
        return "HOLD"
    if v0 < 0.5 and v3 >= 2.0:
        return "GO"
    if v0 >= 2.0 and vmin5 < 0.5:
        return "STOP"
    if v0 >= 2.0 and v3 < 0.6 * v0:
        return "SLOW"
    if 0.5 <= v0 < 2.0 and v3 >= v0 + 1.5:
        return "ROLL"
    if v0 >= 2.0 and v5 > v0 + 3.0:
        return "ACCEL"
    if v0 >= 2.0 and v3 >= v0 + 1.0:
        return "MACC"
    return "PLAIN"


def _yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def rollout_lond(asl: str, run_dir: str, round_tag: str) -> list[dict]:
    import rollout_io as rio
    import planner as PL
    import sim as S
    R = rio.load_rollout(asl, run_dir)
    if "EGO" not in R.inp.actor_trajectories or R.csv is None:
        return []
    T = PL.Teacher(R)
    g = T.gt
    o = rio.outcome(rio.metrics_wide(R.inp, R.cfg), R.cfg)
    if o.get("failure_reason") == "no_rows" or "t_first_us" not in o:
        return []
    t_first, t_cut = int(o["t_first_us"]), int(o["t_cut_us"])
    failed_run = o["failure_reason"] is not None
    csv = R.csv.drop_duplicates("timestamp_us").reset_index(drop=True)
    ticks = []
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
        ticks.append({"t0_us": t, "s": s, "d": d, "psi": psi, "along": along, "v": float(r.vx), "a": float(r.acceleration)})
    if not ticks:
        return []
    df = pd.DataFrame(ticks)
    df["lag"] = np.array([g.s_at_time(int(t)) for t in df.t0_us]) - df.s
    lag = df.lag.to_numpy()
    cross = np.flatnonzero(lag > 2.0)
    onset = None
    if len(cross):
        b = np.flatnonzero(lag[: cross[0]] < 0.5)
        onset = int(df.t0_us.iloc[b[-1]]) if len(b) else None
    t_gt_end = int(g.t_us[-1])
    vgt = lambda t: float(np.interp(t, g.t_us, g.v_t))          # noqa: E731
    gt_traj = R.gt_rig()
    fresh = {int(t): rr for t, rr in R.driver.items() if len(rr.trajectory.poses) >= 65}
    rows = []
    for r in df.itertuples():
        t0 = int(r.t0_us)
        if t0 not in fresh:
            continue
        v_gt = vgt(t0)
        left_m = g.L_rec - r.s
        path_ok = left_m > 0.5 and (g.end_stopped or left_m >= 3.5 * max(r.v, v_gt))
        time_ok = (t_gt_end - t0) >= 3_500_000
        excl = abs(math.degrees(r.psi)) > 20 or (r.v < 1.0 and abs(r.d) >= 0.3) or r.v < -0.1 or r.along > 0.3
        if not (path_ok and time_ok and not excl):
            continue
        # the driver's own plan along the human path
        ps = fresh[t0].trajectory.poses
        pt = np.array([p.timestamp_us for p in ps], dtype=np.int64)
        sp = np.full(len(ps), np.nan)
        for k, p in enumerate(ps):
            pr = g.project_full(np.array([p.pose.vec.x, p.pose.vec.y]), _yaw(p.pose.quat), int(p.timestamp_us),
                                math.radians(90), s_window=(r.s - 5.0, r.s + 400.0))
            if pr is not None:
                sp[k] = pr[0]
        ok_p = np.isfinite(sp)
        if ok_p.sum() < 10:
            continue
        sp0 = float(np.interp(t0, pt[ok_p], sp[ok_p]))
        rec = {"t0_us": t0, "s": r.s, "d": r.d, "psi": r.psi, "v": r.v, "a": r.a, "lag": r.lag, "v_gt": v_gt}
        for tau, nm in ((1.6, "16"), (3.0, "3")):
            tt = t0 + int(tau * 1e6)
            H = g.s_at_time(tt) - g.s_at_time(t0)
            P = float(np.interp(tt, pt[ok_p], sp[ok_p])) - sp0
            rec[f"H{nm}"], rec[f"P{nm}"], rec[f"d{nm}"] = H, P, H - P
        grid5 = t0 + np.arange(0, 51) * TICK_US
        grid5 = grid5[grid5 <= t_gt_end]
        vfut = np.interp(grid5, g.t_us, g.v_t)
        v3, v5 = vgt(min(t0 + 3_000_000, t_gt_end)), vgt(min(t0 + 5_000_000, t_gt_end))
        rec["group"] = lon_group(v_gt, v3, v5, float(vfut.min()), float(vfut[grid5 <= t0 + 3_000_000].max()))
        rec["dh25"] = vgt(min(t0 + 2_500_000, t_gt_end)) - v_gt
        rec["accel_1p6"] = (vgt(min(t0 + 1_600_000, t_gt_end)) - v_gt) / 1.6
        y0 = float(g.at(g.s_at_time(t0))[3]); y5 = float(g.at(g.s_at_time(min(t0 + 5_000_000, t_gt_end)))[3])
        rec["heading_change_5s_deg"] = math.degrees(math.atan2(math.sin(y5 - y0), math.cos(y5 - y0)))
        rec["on_track"] = bool(abs(r.lag) < ON_LAG and abs(r.d) < ON_D and abs(r.v - v_gt) < ON_DV and abs(r.psi) < ON_PSI)
        rec["onset_us"] = onset
        rec["dt_onset_s"] = (t0 - onset) / 1e6 if onset is not None else np.nan
        rec["ok"] = False
        if rec["on_track"]:
            times = t0 + np.arange(1, N_FUTURE + 1, dtype=np.int64) * TICK_US
            valid = np.ones(N_FUTURE, bool) if g.end_stopped else times <= t_gt_end
            tq = np.minimum(times, t_gt_end).astype(np.uint64)
            h0 = gt_traj.interpolate(np.array([t0], np.uint64)).last_pose
            fut = gt_traj.interpolate(tq).transform(h0.inverse())
            fx = np.asarray(fut.positions, np.float32)
            fr = np.asarray(fut.rotation_matrices(), np.float32)
            rec.update(ok=True, future_xyz=fx.reshape(-1).tolist(), future_rot=fr.reshape(-1).tolist(),
                       loss_mask=valid.tolist(), n_valid=int(valid.sum()), lab_v05=float(np.hypot(*fx[4, :2]) / 0.5),
                       lab_lat_end=float(fx[min(int(valid.sum()), N_FUTURE) - 1, 1]))
        rows.append(rec)
    out = []
    for rec in rows:
        rec.update(round=round_tag, scene_id=R.scene_id, session_uuid=R.rollout_id, run_dir=run_dir, asl=asl,
                   run_failed=failed_run, run_reason=o["failure_reason"], t_first_us=t_first, t_cut_us=t_cut,
                   gt_end_stopped=bool(g.end_stopped), selected=bool(rec["on_track"]),
                   moment_id=f"{round_tag}|{R.scene_id}|{rec['t0_us']}")
        out.append(rec)
    return out


def main():
    import states as ST
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--scenes", default=None)
    ap.add_argument("--round", default="lond")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-rollouts", type=int, default=0)
    args = ap.parse_args()
    allow = set(Path(args.scenes).read_text().split()) if args.scenes else None
    todo = ST.find_rollouts(args.roots, allow)
    if args.max_rollouts:
        todo = todo[: args.max_rollouts]
    t0 = time.time()
    rows, errors = [], []
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(rollout_lond, a, rd, args.round): a for a, rd in todo}
        for i, f in enumerate(as_completed(futs)):
            try:
                rows.extend(f.result())
            except Exception as e:  # noqa: BLE001
                errors.append({"asl": futs[f], "error": repr(e)[:300], "tb": traceback.format_exc()[-600:]})
            if (i + 1) % 50 == 0 or i + 1 == len(futs):
                print(f"{i + 1}/{len(futs)} rollouts, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(args.out)
    if errors:
        pd.DataFrame(errors).to_parquet(str(args.out).replace(".parquet", "_errors.parquet"))
    if len(df):
        on = df[df.on_track]
        print(f"rollouts {len(todo)} (errors {len(errors)}); fresh plans {len(df)}, on track {len(on)} "
              f"({len(on) / len(df):.0%}); d3 on track: faster (> 0.3) {int((on.d3 > 0.3).sum())}, slower (< -0.3) "
              f"{int((on.d3 < -0.3).sum())}, right {int((on.d3.abs() <= 0.3).sum())}; groups {on.group.value_counts().to_dict()}")
    else:
        print(f"rollouts {len(todo)} (errors {len(errors)}); no rows")


if __name__ == "__main__":
    main()
