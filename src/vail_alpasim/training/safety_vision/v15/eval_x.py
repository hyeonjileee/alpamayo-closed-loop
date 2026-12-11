#!/usr/bin/env python3
"""Vision v1.5 stage 2: the x query against v1.4 on the same frames (the v1.5 checkpoint carries every v1.4 output unchanged, so one run
gives both). Truth = the vm5 labels (fixed road edges, crossing car, TTC < 2 s) for the dg6 holdouts, label_gf182.py for val182.
  road edge   per side, by truth bin: signed median error (bias) and median |error|; v1.4 = ego.dist_road_*, v1.5 = x_road_*
  TTC < 2 s   F0 / R0: v1.4 rule = present > 0.5 and gap / closing < 2 s with closing > 0.3 (the VG1 guard's rule); v1.5 = x_*_ttc2 > 0.5;
              precision / recall / F1; closing median |error| where the true closing > 0.5 m/s (v1.4 *_closing vs v1.5 x_*_close)
  crossing    v1.5 x_cross_pres > 0.5 vs truth (vehicle 0-40 m ahead crossing toward our path); v1.4 has no such output, its best proxy is
              F0 present > 0.5 within 40 m
90 % scene-cluster bootstrap intervals (300 draws) on every number and on the v1.5 - v1.4 difference.
    python -I eval_x.py npz PRED.npz INDEX_DIR [--name h3]          # dg6 holdout predictions of vm_eval.py
    python -I eval_x.py table TABLE.parquet LABELS.parquet          # val182 GT-follow drives (vm_table_v15.py + label_gf182.py)"""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "<SFT_ROOT>/analysis/perc/vm_v15")
import vm_spec as SP  # noqa: E402

rng = np.random.default_rng(0)
V14 = "<SFT_ROOT>/share/vision_module_v1/weights/vm_v1.4.pt"


def from_npz(pred, index):
    SP.enable_x(); d = np.load(pred); P = d["P"].astype(np.float32); rows = d["rows"]
    import torch                                  # v1.4's calibration (as deployed) on its own outputs; the x outputs are used raw
    P = SP.apply_calib(P, torch.load(V14, map_location="cpu", weights_only=False)["calib"])
    Y = np.load(f"{index}/targets.npy", mmap_mode="r")[rows]; E = pd.read_parquet(f"{index}/ends.parquet").set_index("row").loc[rows]
    nm = {n: j for j, n in enumerate(SP.NAMES)}; sc = {n: s for n, k, s in SP.TARGETS}
    val = lambda n: P[:, nm[n], 0] * sc[n] if dict((t[0], t[1]) for t in SP.TARGETS)[n] == "lap" else 1 / (1 + np.exp(-P[:, nm[n], 0]))
    D = pd.DataFrame({"scene": E.scene.to_numpy(), "ego_v": E.ego_v.to_numpy()})
    for s in ("F0", "R0"):
        D[f"{s}_present"] = val(f"{s}_pres"); D[f"{s}_gap_p"] = val(f"{s}_gap"); D[f"{s}_closing"] = val(f"{s}_close")
        D[f"{s}_pres_t"] = Y[:, nm[f"{s}_pres"]]; D[f"{s}_gap_t"] = Y[:, nm[f"{s}_gap"]]; D[f"{s}_close_t"] = Y[:, nm[f"{s}_close"]]
        D[f"x_{s}_close"] = val(f"x_{s}_close"); D[f"x_{s}_ttc2"] = val(f"x_{s}_ttc2"); D[f"{s}_ttc2_t"] = Y[:, nm[f"x_{s}_ttc2"]]
    for side in ("left", "right"):
        D[f"v14_road_{side}"] = val(f"d_road_{side}"); D[f"x_road_{side}"] = val(f"x_road_{side}"); D[f"road_{side}_t"] = Y[:, nm[f"x_road_{side}"]]
    D["x_cross_pres"] = val("x_cross_pres"); D["x_cross_gap"] = val("x_cross_gap"); D["cross_t"] = Y[:, nm["x_cross_pres"]]; D["cross_gap_t"] = Y[:, nm["x_cross_gap"]]
    return D


def from_table(table, labels):
    T = pd.read_parquet(table); L = pd.read_parquet(labels).rename(columns={"t": "vis_t_us"})
    T = T[T.vis_t_us.notna()].copy(); T["vis_t_us"] = T.vis_t_us.astype(np.int64); L["vis_t_us"] = L.vis_t_us.astype(np.int64)
    M = T.merge(L, on=["session", "vis_t_us"], suffixes=("", "_l")); M = M[M.map_ok == 1]
    D = pd.DataFrame({"scene": M.scene.to_numpy(), "ego_v": M.ego_speed_in.to_numpy()})
    for s in ("F0", "R0"):
        D[f"{s}_present"] = M[f"{s}_present"].to_numpy(); D[f"{s}_gap_p"] = M[f"{s}_gap"].to_numpy(); D[f"{s}_closing"] = M[f"{s}_closing"].to_numpy()
        D[f"{s}_pres_t"] = M[f"{s}_pres"].to_numpy(); D[f"{s}_gap_t"] = M[f"{s}_gap_l"].to_numpy() if f"{s}_gap_l" in M else np.nan
        D[f"{s}_close_t"] = M[f"{s}_close"].to_numpy()
        D[f"x_{s}_close"] = M[f"v15_{s}_closing"].to_numpy(); D[f"x_{s}_ttc2"] = M[f"v15_{s}_ttc_lt2"].to_numpy()
        pres, gap, cl = D[f"{s}_pres_t"], D[f"{s}_gap_t"], D[f"{s}_close_t"]
        D[f"{s}_ttc2_t"] = np.where(pres == 1, ((cl > 0.3) & (gap / np.maximum(cl, 1e-3) < 2.0)).astype(float), np.where(pres == 0, 0.0, np.nan))
    lo = M.lane_ok.to_numpy() == 1 if "lane_ok" in M else np.ones(len(M), bool)
    for side in ("left", "right"):
        D[f"v14_road_{side}"] = M[f"ego_dist_road_{side}"].to_numpy(); D[f"x_road_{side}"] = M[f"v15_dist_road_{side}"].to_numpy()
        D[f"road_{side}_t"] = np.where(lo, M[f"x_road_{side}"].to_numpy(), np.nan)
    D["x_cross_pres"] = M.v15_crossing_present.to_numpy(); D["x_cross_gap"] = M.v15_crossing_gap.to_numpy()
    D["cross_t"] = M.x_cross_pres.to_numpy(); D["cross_gap_t"] = M.x_cross_gap.to_numpy()
    return D


def boot(D, f, n=300):
    g = {s: d for s, d in D.groupby("scene")}; sc = np.array(list(g)); out = []
    for _ in range(n):
        out.append(f(pd.concat([g[s] for s in rng.choice(sc, len(sc))])))
    out = np.array(out, dtype=float); return np.nanpercentile(out, 5, axis=0), np.nanpercentile(out, 95, axis=0)


def ci(D, f):
    v = np.asarray(f(D), float); lo, hi = boot(D, f)
    return [f"{a:+.2f} [{b:+.2f}, {c:+.2f}]" for a, b, c in zip(np.atleast_1d(v), np.atleast_1d(lo), np.atleast_1d(hi))]


def prf(pred, true):
    tp = float((pred & true).sum()); p = tp / max(pred.sum(), 1); r = tp / max(true.sum(), 1); return p, r, 2 * p * r / max(p + r, 1e-9)


def report(D, title):
    print(f"## {title}\n\nrows {len(D)}, scenes {D.scene.nunique()}; 90 % scene-bootstrap intervals; diff = v1.5 - v1.4\n")
    print("### road edge (fixed label; truth < 15 m)\n\n| side | truth bin | rows | v1.4 bias | v1.5 bias | v1.4 median abs err | v1.5 median abs err | diff of median abs err |\n|---|---|---|---|---|---|---|---|")
    for side in ("left", "right"):
        for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 8), (8, 15)):
            x = D[(D[f"road_{side}_t"] >= lo) & (D[f"road_{side}_t"] < hi) & D[f"x_road_{side}"].notna()]
            if len(x) < 30: continue
            t = f"road_{side}_t"
            f = lambda y: [np.median(y[f"v14_road_{side}"] - y[t]), np.median(y[f"x_road_{side}"] - y[t]), np.median((y[f"v14_road_{side}"] - y[t]).abs()),
                           np.median((y[f"x_road_{side}"] - y[t]).abs()), np.median((y[f"x_road_{side}"] - y[t]).abs()) - np.median((y[f"v14_road_{side}"] - y[t]).abs())]
            c = ci(x, f); print(f"| {side} | {lo}-{hi} m | {len(x)} | " + " | ".join(c) + " |")
    print("\n### TTC < 2 s and closing speed\n\n| slot | true TTC<2 rows | v1.4 rule P / R / F1 | v1.5 x_ttc2 P / R / F1 | F1 diff | closing med abs err (true close > 0.5): v1.4 / v1.5 |\n|---|---|---|---|---|---|")
    for s in ("F0", "R0"):
        x = D[D[f"{s}_ttc2_t"].notna()]
        true = x[f"{s}_ttc2_t"] == 1
        def f(y, s=s):
            t = y[f"{s}_ttc2_t"] == 1; v14 = (y[f"{s}_present"] > 0.5) & (y[f"{s}_closing"] > 0.3) & (y[f"{s}_gap_p"] / np.maximum(y[f"{s}_closing"], 1e-3) < 2.0)
            a = prf(v14.to_numpy(), t.to_numpy()); b = prf((y[f"x_{s}_ttc2"] > 0.5).to_numpy(), t.to_numpy()); return [*a, *b, b[2] - a[2]]
        c = ci(x, f)
        xc = x[(x[f"{s}_close_t"] > 0.5) & x[f"{s}_closing"].notna()]
        cc = ci(xc, lambda y, s=s: [np.median((y[f"{s}_closing"] - y[f"{s}_close_t"]).abs()), np.median((y[f"x_{s}_close"] - y[f"{s}_close_t"]).abs())])
        print(f"| {s} | {int(true.sum())} | {' / '.join(c[0:3])} | {' / '.join(c[3:6])} | {c[6]} | {cc[0]} / {cc[1]} |")
    x = D[D.cross_t.notna()]
    def fc(y):
        t = (y.cross_t == 1).to_numpy(); a = prf(((y.F0_present > 0.5) & (y.F0_gap_p < 40)).to_numpy(), t); b = prf((y.x_cross_pres > 0.5).to_numpy(), t); return [*a, *b]
    c = ci(x, fc); g = x[(x.cross_t == 1) & (x.x_cross_pres > 0.5)]
    print(f"\n### crossing car ahead (0-40 m)\n\ntruth rows {int((x.cross_t == 1).sum())} ({(x.cross_t == 1).mean():.1%}); v1.5 x_cross P / R / F1 {' / '.join(c[3:6])}; "
          f"v1.4 proxy (F0 present within 40 m) P / R / F1 {' / '.join(c[0:3])}; gap median abs err where both say crossing {np.median((g.x_cross_gap - g.cross_gap_t).abs()) if len(g) else float('nan'):.2f} m "
          f"({len(g)} rows); at own speed < 1 m/s: v1.5 P / R / F1 {' / '.join(f'{v:.2f}' for v in prf((x[x.ego_v < 1].x_cross_pres > 0.5).to_numpy(), (x[x.ego_v < 1].cross_t == 1).to_numpy()))}\n")


def main():
    if sys.argv[1] == "npz":
        D = from_npz(sys.argv[2], sys.argv[3]); report(D, sys.argv[5] if len(sys.argv) > 5 else sys.argv[2])
    else:
        D = from_table(sys.argv[2], sys.argv[3]); report(D, "val182 (GT-follow drives, 0.4 s, scored once)")


if __name__ == "__main__":
    main()
