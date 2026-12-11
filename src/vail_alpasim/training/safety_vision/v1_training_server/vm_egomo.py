#!/usr/bin/env python3
"""Ego motion for the temporal arms (T1 / T2, 10-27): for every end time of an index, the ego rig pose at t - a expressed in the rig
frame at t (dx forward, dy left, dyaw left +; metres / rad), for a in EGO_OFFS. From the logged ego track (slim ego_t / ego_xyz /
ego_quat; dg6 = the closed-loop drive, dg6r = the moved render poses). The driver has the same history (driver_ego_trajectory), so the
runtime computes these numbers the same way (vm_rt.feed_pose).
    python -I vm_egomo.py --index <SFT_ROOT>/vf_frames/vm3   -> INDEX/egomo.npy (n_ends, len(EGO_OFFS), 3) float32, NaN = unknown"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vm_spec as SP

FR = "<SFT_ROOT>/vf_frames"


def yaw_of(q):
    q = np.asarray(q, float)
    return np.arctan2(2 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]), 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2))


def rel(et, ex, ey, t, offs):
    """poses at t - o (o in s) in the frame of the pose at t -> (len(t), len(offs), 3)"""
    x0, y0, h0 = np.interp(t, et, ex[:, 0]), np.interp(t, et, ex[:, 1]), np.interp(t, et, ey); out = np.full((len(t), len(offs), 3), np.nan)
    for j, o in enumerate(offs):
        tt = t - int(round(o * 1e6)); ok = (tt >= et[0] - 50_000) & (t <= et[-1] + 50_000)
        x, y, h = np.interp(tt, et, ex[:, 0]), np.interp(tt, et, ex[:, 1]), np.interp(tt, et, ey)
        dx, dy = x - x0, y - y0; c, s = np.cos(h0), np.sin(h0)
        out[:, j] = np.stack([c * dx + s * dy, -s * dx + c * dy, h - h0], 1); out[~ok, j] = np.nan
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--index", required=True); a = ap.parse_args()
    E = pd.read_parquet(f"{a.index}/ends.parquet"); out = np.full((len(E), len(SP.EGO_OFFS), 3), np.nan, np.float32); miss = 0
    for (set_, s), g in E.groupby(["set", "session"]):
        f = f"{FR}/{set_}/slim/{s}.npz"
        if not os.path.exists(f):
            miss += 1; continue
        z = np.load(f); et = z["ego_t"].astype(np.int64); o = np.argsort(et); et = et[o]
        ex = z["ego_xyz"][o].astype(float); ey = np.unwrap(yaw_of(z["ego_quat"][o]))
        out[g.row.to_numpy()] = rel(et, ex, ey, g.t.to_numpy().astype(np.int64), SP.EGO_OFFS)
    np.save(f"{a.index}/egomo.npy", out)
    k = np.isfinite(out[:, :, 0]).mean(0)
    print(f"{len(E)} ends, sessions without a track {miss}; known share by offset {dict(zip(SP.EGO_OFFS, k.round(3)))}")
    d = np.degrees(np.abs(out[:, -1, 2])); print(f"|heading change| over {SP.EGO_OFFS[-1]} s: median {np.nanmedian(d):.1f} deg, > 20 deg {np.nanmean(d > 20):.1%}")


if __name__ == "__main__":
    main()
