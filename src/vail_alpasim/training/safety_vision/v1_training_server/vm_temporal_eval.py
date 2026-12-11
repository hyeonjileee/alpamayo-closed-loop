#!/usr/bin/env python3
"""D384 temporal arms: errors and decision-to-decision flicker by the ego's heading change over the last 2.4 s (straight < 5 deg, bend
5-20, turn > 20; from vm3/egomo.npy), on the same end times for every arm (first arm = reference), with scene-bootstrap 90 % intervals
of the relative change. --state-only keeps the end times where the last arm had a state (T2) for every arm.
    python -I vm_temporal_eval.py NAME=PRED.npz:CAL.pt [NAME=...] [--index <SFT_ROOT>/vf_frames/vm3] [--state-only]"""
import sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, "<SFT_ROOT>/analysis/perc/vm_lane")
import vm_spec as SP

KEYS = [("F0_gap", "F0_pres", 10.0), ("F0_close", "F0_pres", 3.0), ("R0_gap", "R0_pres", 10.0), ("R0_close", "R0_pres", 3.0)]
SIDE = ["F1", "F-1", "R1", "R-1"]


def load(spec, Y):
    nm, rest = spec.split("=", 1); pred, cal = rest.split(":")
    z = np.load(pred); SP.match(z["P"].shape[1]); c = torch.load(cal, map_location="cpu").get("calib")
    P = SP.apply_calib(z["P"].astype(np.float32), c); rows = z["rows"]; hs = z["has_state"] if "has_state" in z.files else np.zeros(len(rows), bool)
    d = {"row": rows, "hs": hs}
    for k, _, sc in KEYS:
        d[k] = P[:, SP.NAMES.index(k), 0] * sc
    for s in SIDE:
        d[f"{s}_pres"] = 1 / (1 + np.exp(-P[:, SP.NAMES.index(f"{s}_pres"), 0]))
    return nm, pd.DataFrame(d).drop_duplicates("row").set_index("row")


def metrics(D, T):
    """D predictions of one arm on rows T.index -> dict per bucket: median abs errors, side presence accuracy, flicker"""
    out = {}
    X = T.join(D, how="inner", rsuffix="_p")
    for b, g in X.groupby("bucket", observed=True):
        r = {}
        for k, pres, _ in KEYS:
            m = (g[f"t_{pres}"] == 1) & (g[f"t_{k.split('_')[0]}_gap"] < 40) & g[f"t_{k}"].notna()
            r[k] = float(np.median(np.abs(g.loc[m, k] - g.loc[m, f"t_{k}"]))) if m.any() else np.nan
        r["side_acc"] = float(np.mean([((g[f"{s}_pres"] > 0.5) == (g[f"t_{s}_pres"] == 1)).mean() for s in SIDE]))
        out[b] = r
    # flicker: consecutive end times 0.4 s apart of one drive, same lead car (true gap change < 3 m), both < 40 m
    X = X.sort_values(["session", "t"]); g = X.groupby("session")
    ok = (X.t - g.t.shift(1) == 400_000) & (X.t_F0_pres == 1) & (g.t_F0_pres.shift(1) == 1) & (X.t_F0_gap < 40) & ((X.t_F0_gap - g.t_F0_gap.shift(1)).abs() < 3)
    for k in ("F0_gap", "F0_close"):
        X[f"j_{k}"] = ((X[k] - g[k].shift(1)) - (X[f"t_{k}"] - g[f"t_{k}"].shift(1))).abs()
    for b, gg in X[ok].groupby("bucket", observed=True):
        out[b]["jit_F0_gap"] = float(gg.j_F0_gap.median()); out[b]["jit_F0_close"] = float(gg.j_F0_close.median()); out[b]["n_jit"] = len(gg)
    return out


def main():
    args = sys.argv[1:]; ix = "<SFT_ROOT>/vf_frames/vm3"; so = "--state-only" in args; args = [x for x in args if x != "--state-only"]
    if "--index" in args:
        i = args.index("--index"); ix = args[i + 1]; del args[i:i + 2]
    Y = np.load(f"{ix}/targets.npy", mmap_mode="r"); E = pd.read_parquet(f"{ix}/ends.parquet").set_index("row"); EM = np.load(f"{ix}/egomo.npy", mmap_mode="r")
    arms = [load(s, Y) for s in args]
    rows = sorted(set.intersection(*[set(d.index) for _, d in arms]))
    if so:
        rows = [r for r in rows if arms[-1][1].hs.get(r, False)]
    rows = np.array(rows); T = E.loc[rows, ["session", "scene", "t", "ego_v"]].copy()
    for k, pres, _ in KEYS:
        T[f"t_{k}"] = Y[rows, SP.NAMES.index(k)]
    for s in ["F0", "R0"] + SIDE:
        T[f"t_{s}_pres"] = Y[rows, SP.NAMES.index(f"{s}_pres")]
    for s in ("F0", "R0"):
        T[f"t_{s}_gap"] = Y[rows, SP.NAMES.index(f"{s}_gap")]
    dpsi = np.degrees(np.abs(np.asarray(EM[rows, SP.EGO_OFFS.index(2.4), 2])))
    T["bucket"] = pd.cut(np.nan_to_num(dpsi, nan=0.0), [-1, 5, 20, 400], labels=["straight", "bend", "turn"])
    print(f"# Temporal comparison on {len(rows)} end times ({'state ends only' if so else 'all common ends'}); buckets: {T.bucket.value_counts().to_dict()}\n")
    res = {nm: metrics(d, T) for nm, d in arms}
    cols = [k for k, _, _ in KEYS] + ["side_acc", "jit_F0_gap", "jit_F0_close"]
    for b in ("straight", "bend", "turn"):
        print(f"\n## {b}\n\n| arm | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols))
        for nm in res:
            print(f"| {nm} | " + " | ".join(f"{res[nm][b].get(c, np.nan):.3f}" for c in cols) + " |")
    # relative change vs the first arm, bend + turn pooled, scene bootstrap of the error / flicker means
    ref = arms[0][0]; scenes = T.scene.unique(); rng = np.random.default_rng(0)
    def score(nm, sc_sel):
        TT = T[T.scene.isin(sc_sel)]; m = metrics(dict(arms)[nm], TT); r = metrics(dict(arms)[ref], TT); o = {}
        for grp, bs in (("bend+turn", ["bend", "turn"]), ("straight", ["straight"])):
            e = [m[b][k] / r[b][k] - 1 for b in bs if b in m for k, _, _ in KEYS if r[b][k] > 0]
            j = [m[b][k] / r[b][k] - 1 for b in bs if b in m for k in ("jit_F0_gap", "jit_F0_close") if k in r[b] and r[b][k] > 0]
            o[grp] = (np.nanmean(e) if e else np.nan, np.nanmean(j) if j else np.nan)
        return o
    print(f"\n## Relative change vs {ref} (mean over outputs; 90 % scene-bootstrap interval, 100 resamples)\n")
    print("| arm | errors bend+turn | flicker bend+turn | errors straight | flicker straight |\n|---|---|---|---|---|")
    for nm, _ in arms[1:]:
        o = score(nm, scenes); B = [score(nm, rng.choice(scenes, len(scenes), replace=True)) for _ in range(100)]
        f = lambda g, i: f"{o[g][i]:+.1%} [{np.nanquantile([x[g][i] for x in B], .05):+.1%}, {np.nanquantile([x[g][i] for x in B], .95):+.1%}]"
        print(f"| {nm} | {f('bend+turn', 0)} | {f('bend+turn', 1)} | {f('straight', 0)} | {f('straight', 1)} |")


if __name__ == "__main__":
    main()
