#!/usr/bin/env python3
"""Item 2 of EDGE_ACCURACY.md: is a "nearest drivable boundary in the direction of travel" label
worth training? Truth-level test (perfect perception), before any training. The deployed edge label (x_labels.py) only takes edge segments
within 30 deg of our heading at |lon| < 3 m of the box centre, so a junction mouth / corner the car is heading into has no edge by definition
(39973d65). Forward label, fixed before looking: at look-ahead points p_k = box centre + heading * d_k, d_k = max(v * t_k, k m) for
t_k = 0.5 / 1.0 / 1.5 s (k = 1, 2, 3), the smallest lateral distance on each side to ANY road-edge point (any orientation, |dz| <= 2.5 m)
within |lon - d_k| < 1.5 m; fwd_* = min over k of that, also with the current point (k = 0, = the deployed label without the orientation
filter). Box margin = distance - 1.08 m (half width). Signals (2 decisions in a row): along m < 0.3 (deployed label), fwd m < 0.3, either.
Targets = the 9 non-map-trap offroads (labels_oc rows of the v6esc drives, edge side = the side the car left to, 5 s window); base = val182
GT-follow drives minus the 5 map-trap scenes (table_gf182 rows; any side fires = false alarm).
    nice -n 19 python -I fwd_edge_diag.py > <SFT_ROOT>/vf_frames/vm_runs/vm_v15/FWD_EDGE_DIAG.md"""
import glob, math, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "<SFT_ROOT>/analysis/perc"); sys.path.insert(0, "<SFT_ROOT>/analysis/perc/vm_v15"); sys.path.insert(0, "<SFT_ROOT>/analysis/perc/vm_lane")
import lane_labels as LL  # noqa: E402
import x_labels as XL  # noqa: E402

VR = Path("<SFT_ROOT>/vf_frames/vm_runs"); OC = VR / "vm_v15/oc9"; X = VR / "X_v14_xsep4"; GF = VR / "vm_v15/gf182"
TGT = ["074e5ee3", "300465f7", "33c8976b", "39973d65", "577a5904", "a68ad579", "d0b9a872", "007fc5b6", "764c8a4a"]
TRAP = {"470a377d", "e451d382", "4c20282b", "954c1983", "a032b66e"}
W2 = 2.157 / 2


def fwd(slim, ts, Q, QZ):
    z = np.load(slim); et = z["ego_t"].astype(np.int64); ex = z["ego_xyz"].astype(float); ey = np.unwrap(LL.yaw_of(z["ego_quat"]))
    off = z["rig_to_aabb"][:2].astype(float) if len(z["rig_to_aabb"]) else np.zeros(2)
    sp = np.r_[0, np.hypot(*np.diff(ex[:, :2], axis=0).T) / np.maximum(np.diff(et) / 1e6, 1e-3)]
    out = np.full((len(ts), 2), 15.0)
    for i, t in enumerate(ts):
        x = np.array([np.interp(t, et, ex[:, 0]), np.interp(t, et, ex[:, 1])]); z0 = float(np.interp(t, et, ex[:, 2])); a = float(np.interp(t, et, ey))
        v = float(np.interp(t, et, sp)); h = np.array([math.cos(a), math.sin(a)]); n = np.array([-h[1], h[0]])
        c = x + np.array([h[0] * off[0] - h[1] * off[1], h[1] * off[0] + h[0] * off[1]])
        near = (np.abs(Q[:, 0] - c[0]) + np.abs(Q[:, 1] - c[1]) < 45) & (np.abs(QZ - z0) <= 2.5)
        if not near.any(): continue
        rel = Q[near] - c; lon = rel @ h; lat = rel @ n
        for k, tk in enumerate((0.0, 0.5, 1.0, 1.5)):
            dk = max(v * tk, float(k)); m = np.abs(lon - dk) < (3.0 if k == 0 else 1.5)
            for j, sg in enumerate((lat > 0, lat < 0)):
                w = np.abs(lat[m & sg])
                if len(w): out[i, j] = min(out[i, j], float(w.min()))
    return out


def job(args):
    scene, items, usdz = args
    import rollout_io as rio
    if not hasattr(rio, "_usdz_of0"):
        rio._usdz_of0 = rio.usdz_of
    rio.usdz_of = (lambda _sid, _u=usdz: _u) if usdz else rio._usdz_of0        # 441 target scenes: the usdz named by the drive's own asl
    try:
        mc = LL.MapCtx(scene); Q, QZ, _ = XL.edge_points(mc)
    except Exception as e:
        print("map failed", scene, e, file=sys.stderr, flush=True); return []
    res = []
    for sess, slim, ts in items:
        F = fwd(slim, ts, Q, QZ); res.append(pd.DataFrame({"scene": scene, "session": sess, "vis_t_us": ts, "fwd_left": F[:, 0], "fwd_right": F[:, 1]}))
    return res


def two(x):
    x = np.asarray(x, bool); y = np.zeros_like(x); y[1:] = x[1:] & x[:-1]; return y


def main():
    import route_edge_maptrap as RM
    A = pd.read_parquet(VR / "route_edge_maptrap_c.parquet").set_index("scene")
    T = pd.read_parquet(OC / "table_oc.parquet", columns=["run", "scene", "session", "t_now_us", "vis_t_us"]).dropna()
    T = T[T.run.str.contains("oc9") & T.scene.str[7:15].isin(TGT)]
    Lo = pd.read_parquet(OC / "labels_oc.parquet", columns=["session", "t", "x_road_left", "x_road_right"]).rename(columns={"t": "vis_t_us"})
    G = pd.read_parquet(X / "table_gf182.parquet", columns=["scene", "session", "t_now_us", "vis_t_us"]).dropna(); G = G[~G.scene.str[7:15].isin(TRAP)]
    Lg = pd.read_parquet(X / "labels_gf182.parquet", columns=["session", "t", "x_road_left", "x_road_right"]).rename(columns={"t": "vis_t_us"})
    jobs = []
    for sc, g in T.groupby("scene"):
        asl = f"{g.run.iloc[0]}/rollouts/{sc}/{g.session.iloc[0]}/rollout.asl"; u = f"{RM.USDZ_DIR}/{RM.nre_uuid(asl)}.usdz"
        items = []
        for se, h in g.groupby("session"):
            f = glob.glob(f"<SFT_ROOT>/remote_runs/v6esc_*/c*/rollouts/{sc}/{se}/rollout_slim.npz")
            if f: items.append((se, f[0], np.unique(h.vis_t_us.astype(np.int64).to_numpy())))
        jobs.append((sc, items, u))
    for sc, g in G.groupby("scene"):
        items = []
        for se, h in g.groupby("session"):
            f = glob.glob(f"{GF}/c*/rollouts/{sc}/{se}/rollout_slim.npz")
            if f: items.append((se, f[0], np.unique(h.vis_t_us.astype(np.int64).to_numpy())))
        jobs.append((sc, items, None))
    with ProcessPoolExecutor(6) as ex:
        parts = [d for r in ex.map(job, jobs) for d in r]
    F = pd.concat(parts, ignore_index=True); F.to_parquet(VR / "vm_v15/fwd_edge_diag.parquet", index=False)
    def merge(Tb, Lb):
        Tb = Tb.copy(); Tb["vis_t_us"] = Tb.vis_t_us.astype(np.int64); Lb = Lb.drop_duplicates(["session", "vis_t_us"]).copy(); Lb["vis_t_us"] = Lb.vis_t_us.astype(np.int64)
        return Tb.merge(Lb, on=["session", "vis_t_us"], how="left").merge(F.drop(columns="scene"), on=["session", "vis_t_us"], how="left").sort_values(["session", "t_now_us"])
    T, G = merge(T, Lo), merge(G, Lg)
    print("# Forward drivable-boundary label: truth-level value (perfect perception)\n")
    print("Box margin = distance - 1.08 m. Signals two 0.4 s decisions in a row. Targets: lead time (s) of the first fire in the 5 s before the offroad on the edge side; base: val182 GT-follow minus map traps, either side.\n")
    print("| target | class | true along margin last | true fwd margin last | along m<0.3 lead | fwd m<0.3 lead | along m<0.6 lead | fwd m<0.6 lead |\n|---|---|---|---|---|---|---|---|")
    for sess, g in T.groupby("session"):
        s8 = g.scene.iloc[0][7:15]; slim = glob.glob(f"<SFT_ROOT>/remote_runs/v6esc_*/c*/rollouts/{g.scene.iloc[0]}/{sess}/rollout_slim.npz")[0]
        m = pd.read_parquet(Path(slim).parent / "metrics.parquet", columns=["name", "timestamps_us", "values"]); xo = m[(m.name == "offroad") & (m["values"] > 0)]
        if not len(xo): continue
        t1 = int(xo.timestamps_us.min()); side = "left" if A.loc[s8, "car_off"] > 0 else "right"
        w = ((g.t_now_us >= t1 - 5e6) & (g.t_now_us <= t1)).to_numpy(); tt = g.t_now_us.to_numpy()
        al = g[f"x_road_{side}"].to_numpy(float) - W2; fw = g[f"fwd_{side}"].to_numpy(float) - W2
        lead = lambda s: (round((t1 - tt[s & w][0]) / 1e6, 1) if (s & w).any() else "-")
        last = np.where(w)[0][-1] if w.any() else None
        print(f"| {s8} | {A.loc[s8, 'class']} | {al[last]:.2f} | {fw[last]:.2f} | {lead(two(al < 0.3))} | {lead(two(fw < 0.3))} | {lead(two(al < 0.6))} | {lead(two(fw < 0.6))} |" if last is not None else f"| {s8} | - |")
    print("\n| signal (truth) | base drives fired | base decisions fired |\n|---|---|---|")
    for nm_, f_ in (("along m<0.3", lambda g: (g.x_road_left - W2 < 0.3) | (g.x_road_right - W2 < 0.3)), ("fwd m<0.3", lambda g: (g.fwd_left - W2 < 0.3) | (g.fwd_right - W2 < 0.3)),
                    ("along m<0.6", lambda g: (g.x_road_left - W2 < 0.6) | (g.x_road_right - W2 < 0.6)), ("fwd m<0.6", lambda g: (g.fwd_left - W2 < 0.6) | (g.fwd_right - W2 < 0.6))):
        dr, dec, n = 0, 0, 0
        for _, g in G.groupby("session"):
            s = two(f_(g).to_numpy()); dr += int(s.any()); dec += int(s.sum()); n += len(s)
        print(f"| {nm_} | {dr} / {G.session.nunique()} ({dr / G.session.nunique():.0%}) | {dec / max(n, 1):.1%} |")


if __name__ == "__main__":
    main()
