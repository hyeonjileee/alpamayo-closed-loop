#!/usr/bin/env python3
"""D387 painted-lane lead outputs on held-out frames (truth = lane teacher lines + logged tracks, vm4). Also the baseline for "the map
lead F0 is outside my painted lane": v1.3's |F0.lat| (offset of F0 from its map-lane centre) as the score. Scene-bootstrap 90 % intervals.
    python -I vm_pl_eval.py PRED.npz CAL.pt [--index <SFT_ROOT>/vf_frames/vm4]"""
import sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, "<SFT_ROOT>/analysis/perc/vm_lane")
import vm_spec as SP


def auc(score, pos):
    pos = np.asarray(pos, bool); n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    o = np.argsort(score, kind="mergesort"); r = np.empty(len(score)); r[o] = np.arange(1, len(score) + 1)
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    args = sys.argv[1:]; ix = "<SFT_ROOT>/vf_frames/vm4"
    if "--index" in args:
        i = args.index("--index"); ix = args[i + 1]; del args[i:i + 2]
    z = np.load(args[0]); SP.match(z["P"].shape[1]); P = SP.apply_calib(z["P"].astype(np.float32), torch.load(args[1], map_location="cpu")["calib"]); rows = z["rows"]
    Y = np.load(f"{ix}/targets.npy", mmap_mode="r")[rows]; E = pd.read_parquet(f"{ix}/ends.parquet").set_index("row").loc[rows].reset_index()
    g = lambda n: P[:, SP.NAMES.index(n), 0]; t = lambda n: Y[:, SP.NAMES.index(n)]; sig = lambda x: 1 / (1 + np.exp(-x))
    D = pd.DataFrame({"scene": E.scene, "p_pres": sig(g("pl_F_pres")), "gap": g("pl_F_gap") * 10, "l": g("pl_F_l"), "p_in": sig(g("pl_F0_in")),
                      "F0_l": g("F0_l") * 1.0, "F0_p": sig(g("F0_pres")), "t_pres": t("pl_F_pres"), "t_gap": t("pl_F_gap"), "t_l": t("pl_F_l"), "t_in": t("pl_F0_in"),
                      "t_F0p": t("F0_pres"), "t_F0gap": t("F0_gap")})
    print(f"# Painted-lane lead outputs ({args[0]}, {len(D)} end times)\n")
    m = D.t_pres.notna(); y = D.t_pres[m] == 1
    print(f"- pl_F_pres (a car between my painted lines within 20 m; truth known {m.mean():.0%}, present {y.mean():.0%}): AUC {auc(D.p_pres[m], y):.3f}, "
          f"precision / recall at 0.5 {((D.p_pres[m] > .5) & y).sum() / max((D.p_pres[m] > .5).sum(), 1):.0%} / {((D.p_pres[m] > .5) & y).sum() / max(y.sum(), 1):.0%}")
    mg = D.t_gap.notna(); e = (D.gap[mg] - D.t_gap[mg]).abs()
    print(f"- pl_F_gap: n {mg.sum()}, median abs error {e.median():.2f} m, MAE {e.mean():.2f} m; pl_F_l median abs error {(D.l[mg] - D.t_l[mg]).abs().median():.3f} m")
    mi = D.t_in.notna(); out = D.t_in[mi] == 0
    a_new, a_base = auc(1 - D.p_in[mi], out), auc(D.F0_l[mi].abs(), out)
    sc = D.scene[mi].unique(); rng = np.random.default_rng(0); B = []
    Dm = D[mi]
    for _ in range(300):
        s = rng.choice(sc, len(sc), replace=True); idx = np.concatenate([np.where(Dm.scene.to_numpy() == x)[0] for x in s])
        o = (Dm.t_in.to_numpy()[idx] == 0)
        if o.sum() and (~o).sum():
            B.append(auc(1 - Dm.p_in.to_numpy()[idx], o) - auc(np.abs(Dm.F0_l.to_numpy()[idx]), o))
    print(f"- F0 outside my painted lane (pl_F0_in = 0; n {out.sum()} of {mi.sum()}): AUC new {a_new:.3f} vs baseline |F0.lat| {a_base:.3f}; "
          f"difference {a_new - a_base:+.3f} [90 % {np.nanquantile(B, .05):+.3f}, {np.nanquantile(B, .95):+.3f}] (D387 rule: > +0.05)")
    for th in (0.5, 0.3):
        f = (D.p_in[mi] < th); print(f"  - flag p_in < {th}: precision {(f & out).sum() / max(f.sum(), 1):.0%}, recall {(f & out).sum() / max(out.sum(), 1):.0%}")
    dis = D.t_pres.notna() & (D.t_F0p == 1) & (D.t_F0gap <= 20) & (D.t_pres == 0)
    print(f"- map F0 within 20 m but no car in my painted lane (n {dis.sum()}): pl_F_pres < 0.5 in {(D.p_pres[dis] < .5).mean():.0%}")
    dis2 = (D.t_pres == 1) & ~((D.t_F0p == 1) & (D.t_F0gap <= 20))
    print(f"- car in my painted lane but no map F0 within 20 m (n {dis2.sum()}): pl_F_pres > 0.5 in {(D.p_pres[dis2] > .5).mean():.0%}, v1 F0.present > 0.5 in {(D.F0_p[dis2] > .5).mean():.0%}")


if __name__ == "__main__":
    main()
