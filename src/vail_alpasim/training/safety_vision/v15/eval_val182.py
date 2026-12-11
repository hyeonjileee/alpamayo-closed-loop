#!/usr/bin/env python3
"""Vision v1.5 stage 1: the deployed v1.4 outputs on the VAIL-plus val182 closed-loop drives (0.4 s decisions) against the auto labels
of label_val182.py. Scored once on val182 (no selection here). Per output: F0 / R0 presence (truth: a car in the slot within 40 m),
gap error by truth-range bin (signed median = bias, median |err|), closing error, TTC < 2 s fire precision / recall (truth TTC = gap /
closing with closing > 0.3 m/s), road-edge distance error, crossing-car prevalence (no v1.4 output). Intervals: 90 % scene bootstrap.
    python -I eval_val182.py > <SFT_ROOT>/vf_frames/vm_runs/vm_v15/EVAL_V14_VAL182.md"""
import numpy as np, pandas as pd

TB = "<SFT_ROOT>/share/vision_module_v1/tables/vailplus_val182_v1.4.parquet"; LB = "<SFT_ROOT>/vf_frames/vm_runs/vm_v15/val182_labels.parquet"
rng = np.random.default_rng(0)


def boot(df, f, n=200):
    sc = df.scene.unique(); g = {s: d for s, d in df.groupby("scene")}; v = []
    for _ in range(n):
        x = pd.concat([g[s] for s in rng.choice(sc, len(sc))]); v.append(f(x))
    return np.nanpercentile(v, [5, 95])


def fmt(df, f):
    lo, hi = boot(df, f); return f"{f(df):.2f} [{lo:.2f}, {hi:.2f}]"


def main():
    T = pd.read_parquet(TB); L = pd.read_parquet(LB)
    T["vis_t_us"] = T.vis_t_us.astype("Int64"); L = L.rename(columns={"t": "vis_t_us"}); L["vis_t_us"] = L.vis_t_us.astype("Int64")
    D = T.merge(L, on=["session", "vis_t_us"], suffixes=("", "_y")); D = D[D.map_ok == 1]
    print(f"# v1.4 outputs vs auto labels, VAIL-plus val182 drives\n\nrows {len(D)} (of {len(T)}), drives {D.session.nunique()}, scenes {D.scene.nunique()}; 90 % scene-bootstrap intervals\n")
    for k in ("F0", "R0"):
        tp = (D[f"{k}_pres"] == 1) & (D[f"{k}_gap"] < 40); pp = D[f"{k}_present"] > 0.5
        print(f"## {k}\n\npresence: recall {fmt(D, lambda x: ((x[f'{k}_present'] > 0.5) & (x[f'{k}_pres'] == 1) & (x[f'{k}_gap'] < 40)).sum() / max(((x[f'{k}_pres'] == 1) & (x[f'{k}_gap'] < 40)).sum(), 1))}, "
              f"precision {fmt(D, lambda x: ((x[f'{k}_present'] > 0.5) & (x[f'{k}_pres'] == 1) & (x[f'{k}_gap'] < 60)).sum() / max((x[f'{k}_present'] > 0.5).sum(), 1))}  (truth rows {int(tp.sum())})\n")
        print("| truth gap | rows | bias (signed median, m) | median abs err (m) | closing median abs err (m/s) |\n|---|---|---|---|---|")
        B = D[tp & pp]
        for lo, hi in ((-5, 0), (0, 5), (5, 10), (10, 20), (20, 40)):
            x = B[(B[f"{k}_gap"] >= lo) & (B[f"{k}_gap"] < hi)]
            if len(x) < 20: print(f"| {lo}-{hi} | {len(x)} | | | |"); continue
            e = x[f"{k}_gap_x"] if f"{k}_gap_x" in x else None
            print(f"| {lo}-{hi} | {len(x)} | {fmt(x, lambda y: (y[f'{k}_gap'] - y[f'{k}_gap_y']).median())} | {fmt(x, lambda y: (y[f'{k}_gap'] - y[f'{k}_gap_y']).abs().median())} | "
                  f"{fmt(x, lambda y: (y[f'{k}_closing'] - y[f'{k}_close']).abs().median())} |")
        tt = np.where(D[f"{k}_close"] > 0.3, D[f"{k}_gap_y"] / D[f"{k}_close"], np.inf); D[f"{k}_tt"] = np.where(tp, tt, np.inf)
        fire = (D[f"{k}_present"] > 0.5) & (D[f"{k}_ttc"] < 2.0); real = D[f"{k}_tt"] < 2.0; near = D[f"{k}_tt"] < 3.0
        print(f"\nTTC < 2 s: fires {int(fire.sum())}, true TTC < 2 s rows {int(real.sum())}; precision {fire[real].sum() / max(fire.sum(), 1):.2f} (< 3 s: {(fire & near).sum() / max(fire.sum(), 1):.2f}), "
              f"recall {(fire & real).sum() / max(real.sum(), 1):.2f}; at own speed <= 5 m/s precision {(fire & real & (D.ego_speed_in <= 5)).sum() / max((fire & (D.ego_speed_in <= 5)).sum(), 1):.2f}\n")
    D = D.rename(columns={"F0_gap": "F0_gap_x"}).rename(columns={"F0_gap_y": "F0_gap"})
    print("## road edge (truth d_road < 15 m)\n\n| side | truth bin | rows | bias (m) | median abs err (m) |\n|---|---|---|---|---|")
    for sd in ("left", "right"):
        for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 8)):
            x = D[(D[f"d_road_{sd}"] >= lo) & (D[f"d_road_{sd}"] < hi)]
            if len(x) < 20: continue
            print(f"| {sd} | {lo}-{hi} | {len(x)} | {fmt(x, lambda y: (y[f'ego_dist_road_{sd}'] - y[f'd_road_{sd}']).median())} | {fmt(x, lambda y: (y[f'ego_dist_road_{sd}'] - y[f'd_road_{sd}']).abs().median())} |")
    c = D.cross_gap < 40
    print(f"\n## crossing car ahead (no v1.4 output)\n\nrows with a crossing vehicle 0-40 m ahead {int(c.sum())} ({c.mean():.1%}) in {D[c].session.nunique()} drives; "
          f"of those, own speed < 1 m/s {int((c & (D.ego_speed_in < 1)).sum())}; F0 present > 0.5 on those rows {(D[c].F0_present > 0.5).mean():.0%}")


if __name__ == "__main__":
    main()
