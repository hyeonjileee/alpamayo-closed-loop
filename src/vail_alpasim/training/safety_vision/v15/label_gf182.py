#!/usr/bin/env python3
"""Vision v1.5 stage 2: truth for the val182 test of the x query. The VAIL-plus val182 closed-loop raw logs are gone (only slims), so the
test frames are the GT-follow (harmonizer off) drives of all 182 val182 scenes (<SFT_ROOT>/gtfollow_off, one per scene, never in dg6 /
dg6r training: 0 val182 scenes there). At every row of the module table (vm_table_v15.py, every 4th driver_request = 0.4 s, image time
vis_t_us): lane_labels.drive_labels (v1 labels), x_labels.drive (fixed road edges with scene bias 0, crossing car) for the same times.
    nice -n 19 python -I label_gf182.py TABLE.parquet OUT.parquet [--workers 6]"""
import argparse, glob, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, "<SFT_ROOT>/analysis/perc"); sys.path.insert(0, "<SFT_ROOT>/analysis/perc/vm_v15")
import lane_labels as LL  # noqa: E402
import x_labels as XL  # noqa: E402

ROOT = "<SFT_ROOT>/vf_frames/vm_runs/vm_v15/gf182"


def job(args):
    scene, items = args
    try:
        mc = LL.MapCtx(scene); Q, QZ, U = XL.edge_points(mc)
    except Exception as e:
        print("map failed", scene, e, flush=True); return None
    rows = []
    for sess, ts in items:
        f = glob.glob(f"{ROOT}/c*/rollouts/{scene}/{sess}/rollout_slim.npz")
        if not f: continue
        try:
            L = LL.drive_labels((sess, f[0], ts, scene, mc)); X = XL.drive((sess, "gf182", f[0], ts, 0.0, Q, QZ, U)).drop(columns=["set", "session"])
            rows.append(L.merge(X, on="t", how="left"))
        except Exception as e:
            print("label failed", sess, type(e).__name__, str(e)[:150], flush=True)
    return pd.concat(rows) if rows else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("table"); ap.add_argument("out"); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    T = pd.read_parquet(a.table, columns=["scene", "session", "vis_t_us"]).dropna()
    by = {}
    for (sc, se), g in T.groupby(["scene", "session"]):
        by.setdefault(sc, []).append((se, np.unique(g.vis_t_us.astype(np.int64).to_numpy())))
    with ProcessPoolExecutor(a.workers) as ex:
        parts = [p for p in ex.map(job, sorted(by.items())) if p is not None]
    L = pd.concat(parts, ignore_index=True); L.to_parquet(a.out, index=False)
    print("wrote", len(L), "rows, map_ok", round(L.map_ok.mean(), 3), "LABELS_DONE", flush=True)


if __name__ == "__main__":
    main()
