#!/usr/bin/env python3
"""Vision v1.5 stage 2 step 1: is the v1.4 LEFT road-edge far bias (H3: +1.0 m at 4-8 m, +2.0 at 1-2 m,
+5.8 m when the label says 0-1 m; same on b2hold) in the labels or in the model? The training label (lane_labels.py) is the smallest
lateral offset, from the ego BOX CENTRE along the heading normal, of any map road-edge point within |lon| < 3 m - every road edge, in any
direction. Per H3 row (pred_h3_v1.4.parquet, module output vs true_*), recompute the edge points and tag the one that sets the label:
  angle      its edge segment's direction vs our heading (deg, 0 = parallel); > 30 deg = a crossing / corner edge (junction mouth,
             curb return), not the side of our road
  inside     the edge point lies inside our own lane (label < lane half width - 0.3 m): the car would already be over it
  z          the edge's height vs the ego (|dz| > 2.5 m = another level: bridge / ramp above or below)
First pass (10-28 17:3x) on the bad rows (true left < 2 m, |error| > 2 m) + a good sample -> edge_label_diag.parquet; this version: every
H3 row, both sides; fixed label = the same, but only edge segments within 30 deg of our heading and within 2.5 m height (par_*).
    nice -n 19 python -I edge_label_diag.py [--workers 6] -> vm_runs/vm_v15/edge_label_diag_all.parquet"""
import argparse, math, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, "<SFT_ROOT>/analysis/perc")
import lane_labels as LL  # noqa: E402

PH = "<SFT_ROOT>/share/vision_module_v1/data/pred_h3_v1.4.parquet"; FR = "<SFT_ROOT>/vf_frames"
OUT = "<SFT_ROOT>/vf_frames/vm_runs/vm_v15/edge_label_diag_all.parquet"


def edges_at(mc, c, h, z0, side):
    """all edge points within |lon| < 3 on one side: (lat, angle_deg, dz)"""
    out = []
    nrm = np.array([-h[1], h[0]])
    for E in mc.m.get_road_edges_within(np.array([c[0], c[1], z0]), 25.0):
        P = E.polyline.points; p = P[:, :2]; zz = P[:, 2] if P.shape[1] > 2 else np.full(len(P), z0)
        for i in range(len(p) - 1):
            seg = p[i + 1] - p[i]; L = float(np.hypot(*seg))
            if L < 1e-6: continue
            n = max(2, int(L / 0.5) + 1); u = np.linspace(0, 1, n)[:, None]; q = p[i] + u * seg; qz = zz[i] + u[:, 0] * (zz[i + 1] - zz[i])
            rel = q - c; lon = rel @ h; lat = rel @ nrm; m = np.abs(lon) < 3.0
            m &= (lat > 0) if side == "left" else (lat < 0)
            if m.any():
                ang = abs(math.degrees(math.atan2(seg @ nrm, seg @ h))); ang = min(ang, 180 - ang)
                for la, dz in zip(np.abs(lat[m]), qz[m] - z0): out.append((float(la), ang, float(dz)))
    return out


def job(args):
    scene, rows = args
    try: mc = LL.MapCtx(scene)
    except Exception as e: print("map failed", scene, e, flush=True); return []
    out = []
    for sess, items in rows.groupby("session"):
        z = np.load(f"{FR}/dg6/slim/{sess}.npz")
        et = z["ego_t"].astype(np.int64); ex = z["ego_xyz"].astype(float); ey = np.unwrap(LL.yaw_of(z["ego_quat"]))
        off = z["rig_to_aabb"][:2].astype(float) if len(z["rig_to_aabb"]) else np.zeros(2); We = float(z["ego_aabb"][1])
        for r in items.itertuples():
            t = int(r.t_us); x = np.array([np.interp(t, et, ex[:, 0]), np.interp(t, et, ex[:, 1])]); z0 = float(np.interp(t, et, ex[:, 2]))
            a = float(np.interp(t, et, ey)); h = np.array([math.cos(a), math.sin(a)])
            c = x + np.array([h[0] * off[0] - h[1] * off[1], h[1] * off[0] + h[0] * off[1]])
            rec = dict(scene=scene, session=sess, t_us=t, kind=r.kind, half_w=We / 2)
            for side in ("left", "right"):
                E = edges_at(mc, c, h, z0, side); tr_, pr_ = getattr(r, f"true_d_road_{side}"), getattr(r, f"d_road_{side}")
                rec.update({f"true_{side}": tr_, f"pred_{side}": pr_})
                if E:
                    la, ang, dz = min(E, key=lambda e: e[0])
                    par = [e for e in E if e[1] <= 30 and abs(e[2]) <= 2.5]
                    rec.update({f"raw_{side}": la, f"angle_{side}": ang, f"dz_{side}": dz, f"par_{side}": min((e[0] for e in par), default=15.0)})
                else:
                    rec.update({f"raw_{side}": 15.0, f"par_{side}": 15.0})
            out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    P = pd.read_parquet(PH, columns=["session", "scene", "t_us", "d_road_left", "true_d_road_left", "d_road_right", "true_d_road_right"])
    R = P.assign(kind="all"); print(len(R), "rows (all H3)", R.scene.nunique(), "scenes", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        res = [x for part in ex.map(job, list(R.groupby("scene"))) for x in part]
    D = pd.DataFrame(res); D.to_parquet(OUT, index=False); print("wrote", len(D), "DIAG_DONE", flush=True)


if __name__ == "__main__":
    main()
