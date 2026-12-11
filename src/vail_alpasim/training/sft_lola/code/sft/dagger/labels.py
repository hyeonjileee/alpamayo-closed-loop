#!/usr/bin/env python3
"""DAgger labels: the recovery planner's trajectory at an off-path state, in the SFT label format.

For a state (a logged closed-loop rollout and a tick t0) the planner (planner.Teacher) plans from the logged
vehicle state at t0: pose, speed, acceleration and yaw rate from the controller CSV row (the same row the oracle
starts from). When a candidate passes every check the label is returned exactly like data.future_label returns
the SFT label: 64 positions at t0 + 0.1 .. 6.4 s and their rotation matrices, in the t0 ego frame (the ego rig
pose of the rollout at t0). The trainer turns them into the action with the image's own traj_to_action
(runtime_io.gt_action), as for SFT.

  headings  recomputed from the label's own positions (tangent; held while the label stands still). The planner's
            frame uses the recorded heading, which sits slightly off the path; with it the SFT label round trip
            was 0.043 / 0.123 m (1.6 / 5 s) against 0.004 / 0.006 m with the tangent (DAGGER.md 6.0 datapath)
  dropped   no candidate passed (planner checks a-d, DAGGER.md 6.0), or the label crawls for no visible reason
            (check e: the human went > 3 m/s, nothing ahead, yet the label is under half of that 1 s later)

    python labels.py --states states.parquet --out labels.parquet [--workers 16]

Writes one row per state (ok, candidate, d0, psi0, v0, check summary) and, for kept states, `future_xyz`
(64, 3) and `future_rot` (64, 3, 3) as float32 lists. Run with the AlpaSim venv.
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

N_FUTURE = 64
TICK_US = 100_000


def tangent_yaws(xy: np.ndarray, yaw0: float, min_step: float = 0.05) -> np.ndarray:
    """Heading of each point from its neighbours (central difference, one-sided at the end). Where the label
    stands still (step < min_step) the previous heading is kept, starting from yaw0 (the car's heading)."""
    n = len(xy)
    out = np.empty(n)
    prev = yaw0
    for k in range(n):
        a = xy[max(k - 1, 0)]
        b = xy[min(k + 1, n - 1)]
        d = b - a
        if np.hypot(*d) < min_step * (2 if 0 < k < n - 1 else 1):
            out[k] = prev
        else:
            y = math.atan2(d[1], d[0])
            out[k] = prev + (y - prev + math.pi) % (2 * math.pi) - math.pi   # continuous
        prev = out[k]
    return out


def to_label(traj, pose0):
    """65 local-frame rig poses (index 0 = now) -> (64, 3) positions and (64, 3, 3) rotations in the t0 frame.

    Positions go through pose0.inverse() like data.future_label. Headings are then the tangent of the t0-frame
    xy positions, i.e. in the plane traj_to_action works in. (Headings set in the world frame and rotated into
    a tilted t0 frame (car rolled ~8 deg on a grade, 4411c098) disagreed with the positions by 0.34 deg: a
    0.2 m round-trip error at 1.6 s.)"""
    P = np.asarray(traj.positions, dtype=np.float64)
    T0 = np.asarray(pose0.as_se3(), dtype=np.float64)
    Pl = (P - T0[:3, 3]) @ T0[:3, :3]                      # local -> t0 frame (row vectors: R^T (p - t))
    yaws = tangent_yaws(Pl[:, :2], 0.0)                    # index 0 = the car, heading 0 in its own frame
    c, s = np.cos(yaws[1:]), np.sin(yaws[1:])
    rot = np.zeros((len(P) - 1, 3, 3))
    rot[:, 0, 0], rot[:, 0, 1], rot[:, 1, 0], rot[:, 1, 1], rot[:, 2, 2] = c, -s, s, c, 1.0
    return Pl[1:].astype(np.float32), rot.astype(np.float32)


def crawls(T, res, info_v, t0_us) -> bool:
    """Check e: the human moved > 3 m/s here, nothing visible explains slowing (no lead car, no stop point within
    40 m, no road user the planner yields to, no curve limit), yet the label is under half the human's speed 1 s
    later. Applies to every candidate: a "stop" or "slow" label chosen only because every path was blocked by
    something invisible (e.g. the map's road edge crossing the human path at a corner, 13_offroad_small_drift)
    would teach stopping for no reason."""
    if res.name.startswith("stop_end"):
        return False
    if res.checks.get("culprits"):
        return False
    s0 = res.s0
    vh = float(T.gt.v_human(s0))
    if vh <= 3.0:
        return False
    S, V = info_v
    s1, v1 = float(S[9]), float(V[9])
    ref = min(float(T.gt.v_human(s1)), float(T.gt.v_curve(s1)))
    if v1 >= 0.5 * ref:
        return False
    if T._lead(int(t0_us + TICK_US), s0, -1.0, 1.0) is not None:
        return False
    if T._late_stops(int(t0_us), s0, res.v0)[0]:                  # v3o: a stop the car has just passed (red light)
        return False
    ss, _ = T._stop_point(int(t0_us + TICK_US), s0, set())
    return not (ss is not None and ss - s0 < 40.0)


def gt_offroad_times(R) -> np.ndarray:
    """Ticks where the human's own recorded drive is offroad by the official scorer (lane polygon or road edge
    out of place in the map)."""
    import rollout_io as rio
    w_gt = rio.metrics_wide(R.with_ego(R.gt_rig()), R.cfg)
    return w_gt.timestamps_us.values[w_gt.offroad.values > 0].astype(np.int64)


def map_trap(T, pose, t_gt_off: np.ndarray):
    """First tick at which the human's own drive is offroad within the label window seen from this place (from when
    the human was where the car is, -0.5 s, for 6.4 s), or None. Such a state gets no label: every label there
    either fails or swerves around a map error the cameras cannot see (10-08 v3l; 30 of the 43 round-0 offroad
    failures under 0.5 m were these)."""
    if not len(t_gt_off):
        return None
    t_h0 = int(np.interp(T._s_of(pose), T.gt.s_t, T.gt.t_us))      # when the human was where the car is
    hit = t_gt_off[(t_gt_off >= t_h0 - 500_000) & (t_gt_off <= t_h0 + N_FUTURE * 100_000)]
    return int(hit[0]) if len(hit) else None


def label_rollout(asl: str, run_dir: str, states: list[dict]) -> list[dict]:
    import rollout_io as rio
    import planner as PL
    R = rio.load_rollout(asl, run_dir)
    T = PL.Teacher(R)
    csv = R.csv.reset_index(drop=True)
    tcol = csv.timestamp_us.values.astype(np.int64)
    ego = R.ego_rig()
    t_gt_off = gt_offroad_times(R)                                  # map traps, see map_trap()
    out = []
    for st in states:
        t0 = int(st["t0_us"])
        row = {**st}
        try:
            k0 = int(np.searchsorted(tcol, t0))
            if k0 >= len(tcol) or int(tcol[k0]) != t0:
                out.append({**row, "ok": False, "why": "no_csv_row"})
                continue
            r = csv.iloc[k0]
            import sim as S
            pose = S.csv_pose(r)
            pose0 = ego.interpolate_pose(t0)                       # data.future_label's frame
            row["pose_gap_m"] = float(np.hypot(*(np.asarray(pose.vec3[:2]) - np.asarray(pose0.vec3[:2]))))
            if map_trap(T, pose, t_gt_off) is not None:
                out.append({**row, "ok": False, "why": "map_trap"})
                continue
            res = T.plan(t0, pose, float(r.vx), float(r.acceleration), yaw_rate=float(r.wz), veh_row=r)
            row.update({"cand": res.name, "d0": res.d0, "psi0": res.psi0, "v0": float(r.vx), "tried": len(res.tried)})
            if not res.ok:
                ff = res.checks.get("first_fail") if res.checks else None
                out.append({**row, "ok": False, "why": f"no_candidate:{ff[0] if ff else 'kin'}"})
                continue
            if res.checks.get("past_stop"):                        # v3o: in the junction while the human waits
                out.append({**row, "ok": False, "why": "past_stop"})
                continue
            S_, V_, _ = res.checks["profile"]                      # the passing candidate's speed profile
            if crawls(T, res, (S_, V_), t0):
                out.append({**row, "ok": False, "why": "crawl"})
                continue
            fx, fr = to_label(res.traj, pose0)
            kin = res.checks["kin"]
            # loss mask: points past the recording (in time or along the path) are made up; a recording that ends
            # stopped is exact all the way (the label stands at its end)
            s_lab = np.array([T._s_of(res.traj.get_pose(k)) for k in range(1, len(res.traj))])
            t_lab = np.asarray(res.traj.timestamps_us[1:], dtype=np.int64)
            valid = np.ones(N_FUTURE, bool) if T.gt.end_stopped else (t_lab <= int(T.gt.t_us[-1])) & (s_lab <= T.gt.L_rec)
            kap_path = float(np.abs(T.gt.at(np.clip(s_lab, 0, None))[4]).max())
            out.append({**row, "ok": True, "why": None, "lat_acc": kin["lat_acc"], "a_min": kin["a_min"],
                        "a_max": kin["a_max"], "jerk_max": kin["jerk_max"], "corridor_max": res.checks["corridor"],
                        "comb_max": kin.get("comb_max"), "driven_lat_max": kin.get("driven_lat_max"),
                        "driven_comb_max": kin.get("driven_comb_max"), "kappa_path_max": kap_path,
                        "loss_mask": valid.tolist(), "n_valid": int(valid.sum()),   # not "valid": states have that column
                        "future_xyz": fx.reshape(-1).tolist(), "future_rot": fr.reshape(-1).tolist()})
        except Exception as e:
            out.append({**row, "ok": False, "why": "error", "error": repr(e)[:200] + " | " + traceback.format_exc()[-300:]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    st = pd.read_parquet(args.states)
    groups = list(st.groupby(["asl", "run_dir"]))
    t_start = time.time()
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(label_rollout, asl, rd, g.to_dict("records")): asl for (asl, rd), g in groups}
        for i, f in enumerate(as_completed(futs)):
            try:
                rows.extend(f.result())
            except Exception as e:
                rows.append({"asl": futs[f], "ok": False, "why": "error", "error": repr(e)[:300]})
            if (i + 1) % 20 == 0 or i + 1 == len(futs):
                print(f"{i + 1}/{len(futs)} rollouts, {time.time() - t_start:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(args.out)
    ok = df.ok.astype(bool)
    print(f"states {len(df)}: labelled {ok.sum()} ({ok.mean():.3f}); dropped {df[~ok].why.value_counts().to_dict()}")
    if ok.any():
        k = df[ok]
        print(f"candidates {k.cand.value_counts().to_dict()}")
        print(f"label |lat acc| p50/p95 {np.percentile(k.lat_acc, [50, 95]).round(2)}, min acc p5 {np.percentile(k.a_min, 5):.2f}, "
              f"jerk p50/p95 {np.percentile(k.jerk_max, [50, 95]).round(1)}, pose gap max {df.pose_gap_m.max():.4f} m")


if __name__ == "__main__":
    main()
