#!/usr/bin/env python3
"""Vision v1.5 stage 1 (multi-frame TTC, auto labels, crossing / light heads, val182 eval): truth labels for the
v1.4 outputs already logged on the VAIL-plus val182 closed-loop drives (share/vision_module_v1/tables/vailplus_val182_v1.4.parquet,
0.4 s decisions, 181 drives). Labels = lane_labels.drive_labels (the v1 training labels: map lane chain + log-replayed tracks, rollout_slim)
at each row's image time vis_t_us, plus a crossing-car flag (any vehicle 0-40 m ahead along the heading, |lateral| < 20 m, heading
50-130 deg off ours and moving > 1 m/s toward our path, or within our path corridor |lat| < 2.5 m) - the junction-crossing truth
lane_labels lacks. Scene lane bias: dg6/scene_lane_bias has no val182 scenes -> 0 (slot lanes may be off where the map is shifted).
    nice -n 19 python -I label_val182.py [--workers 6]  -> <SFT_ROOT>/vf_frames/vm_runs/vm_v15/val182_labels.parquet"""
import argparse, glob, math, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, "<SFT_ROOT>/analysis/perc")
import lane_labels as LL  # noqa: E402

TB = "<SFT_ROOT>/share/vision_module_v1/tables/vailplus_val182_v1.4.parquet"
ROOTS = ["<SFT_ROOT>/remote_runs/hyb_g1s225_gon5e_fv2c_val182", "<SFT_ROOT>/remote_runs/hyb_g1s225_gon5e_fv2c_val182_rerun"]
OUT = "<SFT_ROOT>/vf_frames/vm_runs/vm_v15"


def crossing(z, ts):
    et = z["ego_t"].astype(np.int64); ex = z["ego_xyz"][:, :2].astype(float); ey = np.unwrap(LL.yaw_of(z["ego_quat"]))
    TR = LL.tracks(z); out = []
    for t in ts:
        x = np.array([np.interp(t, et, ex[:, 0]), np.interp(t, et, ex[:, 1])]); a = float(np.interp(t, et, ey)); c, s = math.cos(a), math.sin(a)
        best = np.inf
        for tr in TR:
            if tr[1][0] - 100_000 > t or tr[1][-1] + 100_000 < t or (tr[4][0] < 2.5 and tr[4][1] < 1.2): continue   # alive, vehicles only
            p, h, vv = LL.at_time(tr, t)
            d = p - x; fx, fy = c * d[0] + s * d[1], -s * d[0] + c * d[1]
            if not (0 < fx < 40 and abs(fy) < 20): continue
            rel = abs((math.degrees(h - a) + 180) % 360 - 180)
            if not 50 <= rel <= 130: continue
            v = float(np.hypot(*vv)); vy = -s * vv[0] + c * vv[1]       # lateral velocity in our frame (left +)
            if abs(fy) < 2.5 or (v > 1.0 and fy * vy < 0): best = min(best, fx)
        out.append(best)
    return np.array(out)


def job(args):
    scene, items = args
    try: mc = LL.MapCtx(scene)
    except Exception as e: print("map failed", scene, e, flush=True); mc = None
    rows = []
    for sess, slim, ts in items:
        try:
            L = LL.drive_labels((sess, slim, ts, scene, mc)); z = np.load(slim)
            L["cross_gap"] = crossing(z, np.asarray(sorted(ts), np.int64)); rows.append(L)
        except Exception as e: print("label failed", sess, type(e).__name__, str(e)[:150], flush=True)
    return pd.concat(rows) if rows else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    T = pd.read_parquet(TB, columns=["scene", "session", "vis_t_us"]).dropna()
    by = {}
    for (sc, se), g in T.groupby(["scene", "session"]):
        f = [x for r in ROOTS for x in glob.glob(f"{r}/c*/rollouts/{sc}/{se}/rollout_slim.npz")]
        if f: by.setdefault(sc, []).append((se, f[0], g.vis_t_us.astype(np.int64).to_numpy()))
    print(len(by), "scenes", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        parts = [p for p in ex.map(job, sorted(by.items())) if p is not None]
    L = pd.concat(parts, ignore_index=True); L.to_parquet(f"{OUT}/val182_labels.parquet", index=False)
    print("wrote", len(L), "rows, map_ok", round(L.map_ok.mean(), 3), "LABELS_DONE", flush=True)


if __name__ == "__main__":
    main()
