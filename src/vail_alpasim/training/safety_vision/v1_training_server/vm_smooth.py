#!/usr/bin/env python3
"""Guard-side smoothing of the vision outputs (no training; for the teammates, 10-27). Whole H3 drives replayed as at runtime
(vm_table.py, one row per 0.1 s driver decision), causal filters over the decisions of a drive, scored at the vm3 truth (0.4 s grid):
error on all decisions with a lead / follower < 40 m, error where the truth changes fast (|d gap| > 1 m or |d closing| > 0.5 m/s over
0.4 s, the cost of lagging), and flicker (change between decisions 0.4 s apart minus the true change, same car). A filter restarts when
the raw value jumps by more than 5 m / 2 m/s (a new car in the slot).
    python -I vm_smooth.py REPLAY.parquet [--index <SFT_ROOT>/vf_frames/vm3] > SMOOTH.md"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "<SFT_ROOT>/analysis/perc/vm_lane")
import vm_spec as SP

OUTS = [("F0_gap", "F0_pres", "F0_gap", 5.0), ("F0_closing", "F0_pres", "F0_close", 2.0), ("R0_gap", "R0_pres", "R0_gap", 5.0),
        ("R0_closing", "R0_pres", "R0_close", 2.0)]


def filt(x, kind, p, jump):
    """causal filter over one drive's decisions (NaN kept as NaN, a jump restarts)"""
    y = np.full(len(x), np.nan); buf = []; s = np.nan
    for i, v in enumerate(x):
        if not np.isfinite(v):
            buf, s = [], np.nan; continue
        if buf and abs(v - buf[-1]) > jump:
            buf, s = [], np.nan
        buf.append(v)
        if kind == "raw":
            y[i] = v
        elif kind == "mean":
            y[i] = np.mean(buf[-p:])
        elif kind == "median":
            y[i] = np.median(buf[-p:])
        elif kind == "ema":
            s = v if not np.isfinite(s) else p * v + (1 - p) * s; y[i] = s
    return y


def main():
    args = sys.argv[1:]; ix = "<SFT_ROOT>/vf_frames/vm3"
    if "--index" in args:
        i = args.index("--index"); ix = args[i + 1]; del args[i:i + 2]
    D = pd.read_parquet(args[0]).sort_values(["session", "tick"])
    E = pd.read_parquet(f"{ix}/ends.parquet"); Y = np.load(f"{ix}/targets.npy", mmap_mode="r"); T = E[["session", "t", "row"]].copy()
    for _, pres, tn, _ in OUTS:
        T[f"t_{tn}"] = Y[T.row.to_numpy(), SP.NAMES.index(tn)]
    for p in ("F0_pres", "R0_pres", "F0_gap", "R0_gap"):
        T[f"t_{p}"] = Y[T.row.to_numpy(), SP.NAMES.index(p)]
    T = T.loc[:, ~T.columns.duplicated()]
    filters = [("raw", "raw", 0), ("mean of last 3 (0.3 s)", "mean", 3), ("mean of last 5", "mean", 5), ("median of last 5", "median", 5),
               ("EMA 0.5", "ema", 0.5), ("EMA 0.3", "ema", 0.3), ("EMA 0.2", "ema", 0.2)]
    rows = []
    for fname, kind, p in filters:
        X = D[["session", "tick", "vis_t_us"]].copy()
        for out, _, _, jump in OUTS:
            X[out] = np.concatenate([filt(g[out].to_numpy(float), kind, p, jump) for _, g in D.groupby("session", sort=False)])
        X = X.dropna(subset=["vis_t_us"]); X["t"] = X.vis_t_us.astype(np.int64)
        M = T.merge(X, on=["session", "t"]).sort_values(["session", "t"]); g = M.groupby("session")
        r = {"filter": fname}
        for out, pres, tn, _ in OUTS:
            sl = pres[:2]; m = (M[f"t_{pres}"] == 1) & (M[f"t_{sl}_gap"] < 40) & M[out].notna() & M[f"t_{tn}"].notna()
            e = (M.loc[m, out] - M.loc[m, f"t_{tn}"]).abs(); dt = (M[f"t_{tn}"] - g[f"t_{tn}"].shift(1)).abs()
            fast = m & (M.t - g.t.shift(1) == 400_000) & (dt > (1.0 if "gap" in out else 0.5))
            ok = m & (M.t - g.t.shift(1) == 400_000) & (g[f"t_{pres}"].shift(1) == 1) & ((M[f"t_{sl}_gap"] - g[f"t_{sl}_gap"].shift(1)).abs() < 3)
            j = ((M[out] - g[out].shift(1)) - (M[f"t_{tn}"] - g[f"t_{tn}"].shift(1))).abs()
            r[f"{out} err"] = e.median(); r[f"{out} err fast"] = (M.loc[fast, out] - M.loc[fast, f"t_{tn}"]).abs().median(); r[f"{out} flicker"] = j[ok].median()
        rows.append(r)
    R = pd.DataFrame(rows).set_index("filter")
    print(f"# Guard-side smoothing of v1.2 outputs, {D.session.nunique()} whole H3 drives replayed at 0.1 s decisions (median abs, m or m/s)\n")
    for out, _, _, _ in OUTS:
        sub = R[[f"{out} err", f"{out} err fast", f"{out} flicker"]].copy(); base = sub.loc["raw"]
        print(f"\n## {out}\n\n| filter | error | error while it changes fast | flicker (0.4 s) | flicker vs raw |\n|---|---|---|---|---|")
        for f, x in sub.iterrows():
            print(f"| {f} | {x.iloc[0]:.3f} | {x.iloc[1]:.3f} | {x.iloc[2]:.3f} | {x.iloc[2] / base.iloc[2] - 1:+.0%} |")


if __name__ == "__main__":
    main()
