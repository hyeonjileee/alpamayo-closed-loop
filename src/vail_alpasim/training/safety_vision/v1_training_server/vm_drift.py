#!/usr/bin/env python3
"""D384 rule T2-3 (no error build-up over a whole drive): decision-time tables (vm_table.py) of whole H3 drives replayed as at runtime
(T2's state chains on without a break), joined with the vm3 truth at the end times (0.4 s grid), lead-gap error by drive position
(tick < 60 / 60-119 / >= 120). The ratio of the last arm to the second arm (T2 / T1) on the same decisions is compared between the late
and the early part; scene-bootstrap 90 % intervals.
    python -I vm_drift.py NAME=TABLE.parquet [NAME=...] [--index <SFT_ROOT>/vf_frames/vm3]
    pick the drives: python -I vm_drift.py --pick 150 > asl_h3_150.txt"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "<SFT_ROOT>/analysis/perc/vm_lane")
import vm_spec as SP


def main():
    args = sys.argv[1:]; ix = "<SFT_ROOT>/vf_frames/vm3"
    if args[:1] == ["--pick"]:
        L = [l.strip() for l in open("<SFT_ROOT>/analysis/perc/vm_lane/asl_h3.txt") if l.strip()]
        for f in sorted(np.random.default_rng(384).choice(L, int(args[1]), replace=False)):
            print(f)
        return
    if "--index" in args:
        i = args.index("--index"); ix = args[i + 1]; del args[i:i + 2]
    E = pd.read_parquet(f"{ix}/ends.parquet"); Y = np.load(f"{ix}/targets.npy", mmap_mode="r")
    T = E[["session", "scene", "t", "row"]].copy()
    for k in ("F0_pres", "F0_gap", "F0_close"):
        T[f"t_{k}"] = Y[T.row.to_numpy(), SP.NAMES.index(k)]
    arms = []
    for a in args:
        nm, f = a.split("=", 1); D = pd.read_parquet(f, columns=["session", "tick", "vis_t_us", "F0_gap", "F0_closing"]).dropna(subset=["vis_t_us"])
        D["t"] = D.vis_t_us.astype(np.int64); arms.append((nm, D.rename(columns={"F0_gap": f"{nm}_gap", "F0_closing": f"{nm}_close"})))
    M = T.merge(arms[0][1], on=["session", "t"])
    for nm, D in arms[1:]:
        M = M.merge(D[["session", "t", f"{nm}_gap", f"{nm}_close"]], on=["session", "t"])
    M = M[(M.t_F0_pres == 1) & (M.t_F0_gap < 40)].copy(); M["part"] = pd.cut(M.tick, [-1, 59, 119, 10_000], labels=["early", "mid", "late"])
    print(f"# Whole-drive replay: {M.session.nunique()} drives, {len(M)} decisions with a lead car < 40 m (truth on the 0.4 s grid)\n")
    print("| part | n | " + " | ".join(f"{nm} gap err (med) | {nm} close err (med)" for nm, _ in arms) + " |\n|---|---|" + "---|---|" * len(arms))
    for p, g in M.groupby("part", observed=True):
        print(f"| {p} | {len(g)} | " + " | ".join(f"{np.median(np.abs(g[f'{nm}_gap'] - g.t_F0_gap)):.3f} | {np.median(np.abs(g[f'{nm}_close'] - g.t_F0_close)):.3f}" for nm, _ in arms) + " |")
    if len(arms) >= 2:
        a, b = arms[-1][0], arms[-2][0]; sc = M.scene.unique(); rng = np.random.default_rng(0)
        def ratio(S):
            g = M[M.scene.isin(S)]; e = lambda p, nm: np.mean(np.abs(g.loc[g.part == p, f"{nm}_gap"] - g.loc[g.part == p, "t_F0_gap"]))
            return (e("late", a) / e("late", b)) / (e("early", a) / e("early", b))
        r = ratio(sc); B = [ratio(rng.choice(sc, len(sc), replace=True)) for _ in range(200)]
        print(f"\n{a}/{b} mean lead-gap error ratio, late part over early part: {r:.3f} [90 % {np.nanquantile(B, .05):.3f}, {np.nanquantile(B, .95):.3f}] "
              f"(D384 rule T2-3: fail if > 1.10)")


if __name__ == "__main__":
    main()
