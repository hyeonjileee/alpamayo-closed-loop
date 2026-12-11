#!/usr/bin/env python3
"""Map truth (road edges, x_labels.py fixed definition, scene lane bias 0) at every row of a vision table for drives whose slim sits next to
their rollout.asl source (map = the usdz named by that asl's nre_uuid, as route_edge_maptrap.py) (OFFROAD_CATCH_V15): the 9 offroad targets (v6esc slims under
<SFT_ROOT>/remote_runs) and the local VAIL-plus 441L drives. Same job as label_gf182.py, per drive with its own slim path.
    nice -n 19 python -I oc15_labels.py TABLE.parquet OUT.parquet"""
import glob, sys
import numpy as np, pandas as pd
sys.path.insert(0, "<SFT_ROOT>/analysis/perc"); sys.path.insert(0, "<SFT_ROOT>/analysis/perc/vm_v15")
import lane_labels as LL  # noqa: E402
import x_labels as XL  # noqa: E402
sys.path.insert(0, "<SFT_ROOT>/analysis/perc/vm_lane")
import route_edge_maptrap as RM  # noqa: E402  (nre_uuid: the usdz named by the drive's own asl; 441 scenes are not in scenes.csv)
import rollout_io as rio  # noqa: E402

ROOTS = ["<SFT_ROOT>/remote_runs/v6esc_441", "<SFT_ROOT>/remote_runs/v6esc_441_rerun", "<SFT_ROOT>/remote_runs/v6esc_val182",
         "<SFT_ROOT>/remote_runs/v6esc_val182_rerun", "<SFT_ROOT>/cl_g1s225_fv2c_441L", "<SFT_ROOT>/cl_g1s225_fv2c_441L_rerun"]


def main():
    T = pd.read_parquet(sys.argv[1], columns=["run", "scene", "session", "vis_t_us"]).dropna(); out = []
    for sc, g in T.groupby("scene"):
        try:
            asl = f"{g.run.iloc[0]}/rollouts/{sc}/{g.session.iloc[0]}/rollout.asl"; u = RM.nre_uuid(asl)
            rio.usdz_of = lambda _sid, _u=u: f"{RM.USDZ_DIR}/{_u}.usdz"
            mc = LL.MapCtx(sc); Q, QZ, U = XL.edge_points(mc)
        except Exception as e:
            print("map failed", sc, e, flush=True); continue
        for se, h in g.groupby("session"):
            f = [p for r in ROOTS for p in glob.glob(f"{r}/c*/rollouts/{sc}/{se}/rollout_slim.npz")]
            if not f: print("no slim", sc, se, flush=True); continue
            ts = np.unique(h.vis_t_us.astype(np.int64).to_numpy())
            L = LL.drive_labels((se, f[0], ts, sc, mc)); X = XL.drive((se, "oc", f[0], ts, 0.0, Q, QZ, U)).drop(columns=["set", "session"])
            out.append(L.merge(X, on="t", how="left"))
            print("labelled", sc[7:15], se[:8], len(ts), flush=True)
    D = pd.concat(out, ignore_index=True); D.to_parquet(sys.argv[2], index=False); print("LABELS_DONE", len(D), flush=True)


if __name__ == "__main__":
    main()
