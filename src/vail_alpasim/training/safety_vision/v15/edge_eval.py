#!/usr/bin/env python3
"""Road-edge accuracy of v1.5 variants (EDGE_ACCURACY.md). Metrics fixed before looking.
Box margin = edge distance from the ego box centre - 1.08 m (half width); truth = vm5 x_road_* (dg6 holdouts) or label_gf182 / oc15 labels.
  near-range  rows with true margin < 2 m, per side and pooled: median |error| (m), median signed error (bias, + = reads the edge farther
              than it is = the dangerous side), over-read share (prediction > truth + 0.5 m where the true margin < 1 m)
  bins        true margin < 0 / 0-0.5 / 0.5-1 / 1-2 / 2-4 m: bias and median |error|
  smooth3     the same on the causal mean of the last 3 consecutive 0.4 s decisions of a drive (inference-side smoothing)
  lower bound L = mu - k * b (Laplace mean / scale of the head), k calibrated on val_in so that 80 % of true near-range margins >= L;
              holdout coverage and median slack (truth - L) where the true margin < 1 m
90 % scene-cluster bootstrap (300 draws) on the pooled near-range median |error| and on its paired difference to the stage-2 head (V0).
    python -I edge_eval.py npz NAME=RUNDIR ...        # dg6 holdouts: RUNDIR/pred_{val_in,h3,b2hold}.npz (vm_eval.py)
    python -I edge_eval.py cases NAME=TABLE ...       # the 9 offroad targets: vm_table_v15 tables on oc9 (v15_dist_road_*), labels_oc truth"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "<SFT_ROOT>/analysis/perc/vm_v15")
import vm_spec as SP  # noqa: E402

W2 = 2.157 / 2; rng = np.random.default_rng(0); IDX = "<SFT_ROOT>/vf_frames/vm5"; VR = Path("<SFT_ROOT>/vf_frames/vm_runs")
BINS = [(-9, 0), (0, 0.5), (0.5, 1), (1, 2), (2, 4)]


RAW = False          # --raw: truth without the scene lane bias (as the scorer's map and the val182 / target truths)


def load(rundir, split):
    SP.enable_x(); d = np.load(f"{rundir}/pred_{split}.npz"); P = d["P"].astype(np.float32); rows = d["rows"]
    nm = {n: j for j, n in enumerate(SP.NAMES)}; Y = np.load(f"{IDX}/targets.npy", mmap_mode="r")[rows]
    E = pd.read_parquet(f"{IDX}/ends.parquet").set_index("row").loc[rows]
    D = pd.DataFrame({"scene": E.scene.to_numpy(), "session": E.session.to_numpy(), "t": E.t.to_numpy(), "row": rows})
    for s in ("left", "right"):
        j = nm[f"x_road_{s}"]; D[f"p_{s}"] = P[:, j, 0] * 3.0 - W2; D[f"b_{s}"] = np.exp(np.clip(P[:, j, 1], -5, 3)) * 3.0; D[f"t_{s}"] = Y[:, j] - W2
        if RAW:
            B = pd.read_parquet("<SFT_ROOT>/vf_frames/dg6/scene_lane_bias.parquet"); hb = D.scene.map(dict(zip(B.scene, B.bias_used))).fillna(0.0).to_numpy()
            v = Y[:, j]; sg = 1.0 if s == "left" else -1.0; D[f"t_{s}"] = np.where(np.isfinite(v) & (v < 15.0), np.clip(v - sg * hb, 0.0, 15.0), v) - W2
    return smooth(D)


def smooth(D):
    D = D.sort_values(["session", "t"]).reset_index(drop=True)
    for s in ("left", "right"):
        p = D[f"p_{s}"].to_numpy(); ses = D.session.to_numpy(); t = D.t.to_numpy(); ok = {}
        for k in (1, 2):                                   # k-back decision of the same drive exactly k x 0.4 s earlier
            o = np.zeros(len(p), bool); o[k:] = (ses[k:] == ses[:-k]) & (np.abs(t[k:] - t[:-k] - k * 400_000) < 50_000); ok[k] = o
        b1 = np.r_[np.nan, p[:-1]]; b2 = np.r_[np.nan, np.nan, p[:-2]]; c2 = ok[1] & ok[2]
        D[f"s_{s}"] = (p + np.where(ok[1], b1, 0) + np.where(c2, b2, 0)) / (1 + ok[1] + c2)
    return D


def long(D, col="p"):
    a = pd.DataFrame({"scene": D.scene, "side": "left", "p": D[f"{col}_left"], "b": D["b_left"], "t": D["t_left"], "row": D.row})
    b = pd.DataFrame({"scene": D.scene, "side": "right", "p": D[f"{col}_right"], "b": D["b_right"], "t": D["t_right"], "row": D.row})
    L = pd.concat([a, b], ignore_index=True); return L[np.isfinite(L.t) & np.isfinite(L.p) & (L.t + W2 < 15.0)]


def near_stats(L):
    n = L[L.t < 2]; e = n.p - n.t; n1 = L[L.t < 1]
    return dict(n=len(n), mae=float(np.median(np.abs(e))) if len(n) else np.nan, bias=float(np.median(e)) if len(n) else np.nan,
                over=float(((n1.p - n1.t) > 0.5).mean()) if len(n1) else np.nan)


def boot(L, ref=None):
    """90 % scene-cluster interval of the near-range median |error| and (with ref: same rows, other predictions) of the difference"""
    n = L[L.t < 2].copy(); sc = n.scene.unique(); gi = {s: np.where(n.scene.to_numpy() == s)[0] for s in sc}; e = np.abs(n.p - n.t).to_numpy()
    er = np.abs(ref.loc[n.index].p - ref.loc[n.index].t).to_numpy() if ref is not None else None; a, d = [], []
    for _ in range(300):
        ix = np.concatenate([gi[s] for s in rng.choice(sc, len(sc))]); a.append(np.median(e[ix]))
        if er is not None: d.append(np.median(e[ix]) - np.median(er[ix]))
    q = lambda x: (float(np.percentile(x, 5)), float(np.percentile(x, 95)))
    return q(a), (q(d) if d else None)


def calib_k(L, cover=0.8):
    n = L[L.t < 2]; z = (n.p - n.t) / n.b                                     # truth >= mu - k b  <=>  (mu - t) / b <= k
    return float(np.quantile(z, cover))


def npz_mode(args):
    runs = dict(x.split("=", 1) for x in args); names = list(runs); res = {}
    for split in ("val_in", "h3", "b2hold"):
        Ds = {n: load(r, split) for n, r in runs.items() if Path(f"{r}/pred_{split}.npz").exists()}
        if not Ds: continue
        ref = long(Ds[names[0]]) if names[0] in Ds else None
        print(f"\n## {split}\n\n| variant | near rows | near median abs err | 90 % CI | diff vs {names[0]} (90 % CI) | bias | over-read (true < 1 m) | smooth3 median abs err | smooth3 bias | left near abs err / bias | right near abs err / bias |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for n, D in Ds.items():
            L = long(D); S = long(D, "s"); st = near_stats(L); ss = near_stats(S); ci, dci = boot(L, ref if n != names[0] else None)
            sl = near_stats(L[L.side == "left"]); sr = near_stats(L[L.side == "right"])
            res.setdefault(n, {})[split] = dict(st, smooth=ss, ci=ci, dci=dci, left=sl, right=sr)
            print(f"| {n} | {st['n']} | {st['mae']:.3f} | [{ci[0]:.3f}, {ci[1]:.3f}] | " + (f"{st['mae'] - near_stats(ref)['mae']:+.3f} [{dci[0]:+.3f}, {dci[1]:+.3f}]" if dci else "-")
                  + f" | {st['bias']:+.3f} | {st['over']:.1%} | {ss['mae']:.3f} | {ss['bias']:+.3f} | {sl['mae']:.3f} / {sl['bias']:+.3f} | {sr['mae']:.3f} / {sr['bias']:+.3f} |")
        print(f"\n{split} by true-margin bin (median |err| / bias, both sides):\n\n| variant | " + " | ".join(f"{lo}-{hi} m" if lo > -9 else "< 0 m" for lo, hi in BINS) + " |\n|---|" + "---|" * len(BINS))
        for n, D in Ds.items():
            L = long(D); cells = []
            for lo, hi in BINS:
                x = L[(L.t >= lo) & (L.t < hi)]; e = x.p - x.t
                cells.append(f"{np.median(np.abs(e)):.2f} / {np.median(e):+.2f} (n {len(x)})" if len(x) else "-")
            print(f"| {n} | " + " | ".join(cells) + " |")
    # lower bound: k from val_in, holdout coverage
    print("\n## 80 % lower bound L = mu - k b (k from val_in near rows)\n\n| variant | k | h3 coverage | b2hold coverage | h3 slack (true < 1 m) | b2hold slack |\n|---|---|---|---|---|---|")
    for n, r in runs.items():
        if not Path(f"{r}/pred_val_in.npz").exists(): continue
        k = calib_k(long(load(r, "val_in"))); cells = []
        for split in ("h3", "b2hold"):
            if not Path(f"{r}/pred_{split}.npz").exists(): cells += ["-", "-"]; continue
            L = long(load(r, split)); nn_ = L[L.t < 2]; lb = nn_.p - k * nn_.b; n1 = L[L.t < 1]
            cells.append(f"{(nn_.t >= lb).mean():.1%}"); cells.append(f"{np.median(n1.t - (n1.p - k * n1.b)):+.2f} m")
        print(f"| {n} | {k:.2f} | {cells[0]} | {cells[2]} | {cells[1]} | {cells[3]} |")
        res.setdefault(n, {})["k"] = k
    json.dump(res, open(VR / f"vm_v15/edge_eval_npz{'_raw' if RAW else ''}.json", "w"), indent=1, default=float)


def cases_mode(args):
    TGT = ["074e5ee3", "300465f7", "33c8976b", "39973d65", "577a5904", "a68ad579", "d0b9a872", "007fc5b6", "764c8a4a"]
    A = pd.read_parquet(VR / "route_edge_maptrap_c.parquet").set_index("scene"); OC = VR / "vm_v15/oc9"
    Lb = pd.read_parquet(OC / "labels_oc.parquet", columns=["session", "t", "x_road_left", "x_road_right"]).rename(columns={"t": "vis_t_us"}).drop_duplicates(["session", "vis_t_us"])
    import glob
    two = lambda x: np.r_[False, np.asarray(x[1:], bool) & np.asarray(x[:-1], bool)]
    rows = []
    for spec in args:
        n, tab = spec.split("=", 1); T = pd.read_parquet(tab); T = T[T.run.str.contains("oc9") & T.scene.str[7:15].isin(TGT)].dropna(subset=["vis_t_us"]).copy()
        T["vis_t_us"] = T.vis_t_us.astype(np.int64); Lb["vis_t_us"] = Lb.vis_t_us.astype(np.int64); T = T.merge(Lb, on=["session", "vis_t_us"], how="left").sort_values(["session", "t_now_us"])
        for sess, g in T.groupby("session"):
            s8 = g.scene.iloc[0][7:15]; f = glob.glob(f"<SFT_ROOT>/remote_runs/v6esc_*/c*/rollouts/{g.scene.iloc[0]}/{sess}/rollout_slim.npz")
            m = pd.read_parquet(Path(f[0]).parent / "metrics.parquet", columns=["name", "timestamps_us", "values"]); xo = m[(m.name == "offroad") & (m["values"] > 0)]
            t1 = int(xo.timestamps_us.min()); side = "left" if A.loc[s8, "car_off"] > 0 else "right"
            w = ((g.t_now_us >= t1 - 5e6) & (g.t_now_us <= t1)).to_numpy(); tt = g.t_now_us.to_numpy(); last = np.where(w)[0][-1]
            p = g[f"v15_dist_road_{side}"].to_numpy(float) - W2; t = g[f"x_road_{side}"].to_numpy(float) - W2
            ps = pd.Series(p).rolling(3, min_periods=1).mean().to_numpy()
            lead = lambda s: round((t1 - tt[s & w][0]) / 1e6, 1) if (s & w).any() else None
            rows.append(dict(variant=n, scene=s8, cls=A.loc[s8, "class"], true_last=round(t[last], 2), read_last=round(p[last], 2), over_last=round(p[last] - t[last], 2),
                             min5=round(np.nanmin(p[w]), 2), lead03=lead(two(p < 0.3)), lead06=lead(two(p < 0.6)), s_lead03=lead(two(ps < 0.3))))
    R = pd.DataFrame(rows); R.to_parquet(VR / "vm_v15/edge_eval_cases.parquet", index=False)
    print("\n## the 9 offroad targets (case check only, never used to select): last margin read vs truth (edge side), lead time (s) of m < 0.3 / 0.6 (2 in a row)\n")
    print(R.pivot_table(index="scene", columns="variant", values="read_last").join(R.groupby("scene").true_last.first()).round(2).to_string()); print()
    print(R.pivot_table(index="scene", columns="variant", values="lead03", aggfunc="first").to_string()); print()
    print(R.groupby("variant").agg(over_last_median=("over_last", "median"), fired03=("lead03", lambda x: int(x.notna().sum())), fired06=("lead06", lambda x: int(x.notna().sum())),
                                   lead1s03=("lead03", lambda x: int((x >= 1.0).sum()))).to_string())


def val182(specs):
    """final test: val182 GT-follow tables (v15_dist_road_*) vs label_gf182 truth (map edges, bias 0); near-range error, 90 % scene CI and
    paired difference to the first spec; base firing of m < 0.3 / 0.6 (2 decisions in a row, either side) without the 5 map-trap scenes"""
    TRAP = {"470a377d", "e451d382", "4c20282b", "954c1983", "a032b66e"}
    Lb = pd.read_parquet(VR / "X_v14_xsep4/labels_gf182.parquet", columns=["session", "t", "x_road_left", "x_road_right"]).rename(columns={"t": "vis_t_us"}).drop_duplicates(["session", "vis_t_us"])
    Lb["vis_t_us"] = Lb.vis_t_us.astype(np.int64); out = {}
    for spec in specs:
        n, tab = spec.split("=", 1); T = pd.read_parquet(tab, columns=["scene", "session", "t_now_us", "vis_t_us", "v15_dist_road_left", "v15_dist_road_right"]).dropna(subset=["vis_t_us"])
        T["vis_t_us"] = T.vis_t_us.astype(np.int64); T = T.merge(Lb, on=["session", "vis_t_us"], how="left").sort_values(["session", "t_now_us"]); out[n] = T
    ref = None; two = lambda x: np.r_[False, np.asarray(x[1:], bool) & np.asarray(x[:-1], bool)]
    print("\n## val182 GT-follow (final test, once; truth = map edges with bias 0)\n\n| variant | near rows | near median abs err | 90 % CI | diff vs first (90 % CI) | bias | over-read (true < 1 m) | left / right near abs err | base drives m<0.3 | base decisions m<0.3 | base drives m<0.6 | base decisions m<0.6 |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n, T in out.items():
        D = pd.DataFrame({"scene": T.scene, "row": np.arange(len(T)), "p_left": T.v15_dist_road_left - W2, "p_right": T.v15_dist_road_right - W2,
                          "t_left": T.x_road_left - W2, "t_right": T.x_road_right - W2, "b_left": np.nan, "b_right": np.nan})
        L = long(D)
        L["key"] = L.row.astype(str) + L.side; L = L.set_index("key"); st = near_stats(L)
        ci, dci = boot(L, ref.loc[ref.index.intersection(L.index)] if ref is not None else None) if ref is None or L.index.equals(ref.index) else boot(L, None)
        if ref is None: ref = L
        sl, sr = near_stats(L[L.side == "left"]), near_stats(L[L.side == "right"])
        G = T[~T.scene.str[7:15].isin(TRAP)]; base = {}
        for thr in (0.3, 0.6):
            dr = dec = tot = 0
            for _, g in G.groupby("session"):
                s = two(((g.v15_dist_road_left - W2) < thr) | ((g.v15_dist_road_right - W2) < thr)); dr += int(s.any()); dec += int(s.sum()); tot += len(s)
            base[thr] = (dr, G.session.nunique(), dec / max(tot, 1))
        print(f"| {n} | {st['n']} | {st['mae']:.3f} | [{ci[0]:.3f}, {ci[1]:.3f}] | " + (f"{st['mae'] - near_stats(ref)['mae']:+.3f} [{dci[0]:+.3f}, {dci[1]:+.3f}]" if dci else "-")
              + f" | {st['bias']:+.3f} | {st['over']:.1%} | {sl['mae']:.2f} / {sr['mae']:.2f} | {base[0.3][0]} / {base[0.3][1]} | {base[0.3][2]:.1%} | {base[0.6][0]} / {base[0.6][1]} | {base[0.6][2]:.1%} |")
        print(f"\nby true-margin bin ({n}): " + "; ".join(f"{lo}-{hi} m: {np.median(np.abs(x.p - x.t)):.2f} / {np.median(x.p - x.t):+.2f} (n {len(x)})"
                                                    for lo, hi in BINS for x in [L[(L.t >= lo) & (L.t < hi)]] if len(x)) + "\n")


if __name__ == "__main__":
    if "--raw" in sys.argv:
        RAW = True; sys.argv.remove("--raw")
    {"npz": npz_mode, "cases": cases_mode, "val182": lambda a: val182(a)}[sys.argv[1]](sys.argv[2:])
