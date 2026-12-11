#!/usr/bin/env python3
"""Lane-line outputs on held-out frames (H3 / b2hold), truth = the lane teacher's numbers in vm3 (CLRerNet checked by UFLDv2; image based).
Also scores the v1 map-trained ego_l output of a base model (e.g. v1.1 = F ep5) against the same painted-lane truth, so the gain of the
lane outputs is read on the same frames.
    python -I vm_lane_eval.py LANE_PRED.npz LANE_CAL.pt [--base BASE_PRED.npz BASE_CAL.pt] [--index <SFT_ROOT>/vf_frames/vm3]"""
import sys
import numpy as np, torch
sys.path.insert(0, "<SFT_ROOT>/analysis/perc/vm_lane")
import vm_spec as SP

HALF_W = 1.0      # ego half width (m) for the distance to a line


def load(pred, cal, Yall):
    z = np.load(pred); SP.match(z["P"].shape[1]); c = torch.load(cal, map_location="cpu").get("calib")
    P = SP.apply_calib(z["P"].astype(np.float32), c); rows = z["rows"]; out = {}
    for j, (n, k, sc) in enumerate(SP.TARGETS[:P.shape[1]]):
        out[n] = 1 / (1 + np.exp(-P[:, j, 0])) if k == "bce" else P[:, j, 0] * sc
    return rows, out


def auc(p, y):
    o = np.argsort(p); r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)


def pr(pred, true):
    tp = (pred & true).sum(); return tp / max(pred.sum(), 1), tp / max(true.sum(), 1), int(true.sum())


def main():
    args = sys.argv[1:]; ix = "<SFT_ROOT>/vf_frames/vm3"
    if "--index" in args:
        i = args.index("--index"); ix = args[i + 1]; del args[i:i + 2]
    base = None
    if "--base" in args:
        i = args.index("--base"); base = args[i + 1:i + 3]; del args[i:i + 3]
    Yall = np.load(f"{ix}/targets.npy", mmap_mode="r"); rows, p = load(args[0], args[1], Yall)
    T = {n: Yall[rows, SP.NAMES.index(n)] for n, _, _ in SP.LANE_FIELDS}; T["map_ego_l"] = Yall[rows, SP.NAMES.index("ego_l")]
    print(f"# Lane-line outputs vs the lane teacher ({args[0]}, {len(rows)} end times)\n")
    print("| output | n | MAE (m or rad) | median abs err | 80 % abs err |\n|---|---|---|---|---|")
    for n, k, _ in SP.LANE_FIELDS:
        if k == "lap":
            m = np.isfinite(T[n]); e = np.abs(p[n][m] - T[n][m])
            print(f"| {n} | {m.sum()} | {e.mean():.3f} | {np.median(e):.3f} | {np.quantile(e, .8):.3f} |")
    print("\n| line seen (prob) | n | share seen | AUC | precision / recall at 0.5 |\n|---|---|---|---|---|")
    for n, k, _ in SP.LANE_FIELDS:
        if k == "bce":
            m = np.isfinite(T[n]); y = T[n][m].astype(int); q = p[n][m]; pp, rr, _ = pr(q > 0.5, y == 1)
            print(f"| {n} | {m.sum()} | {y.mean():.0%} | {auc(q, y):.3f} | {pp:.0%} / {rr:.0%} |")
    m = np.isfinite(T["ln_ego_l"]); t = T["ln_ego_l"][m]
    cand = [("lane model: ln_ego_l (painted-lane offset)", p["ln_ego_l"][m]), ("lane model: ego_l (map-trained output)", p["ego_l"][m])]
    if base:
        rb, pb = load(base[0], base[1], Yall); pos = {r: i for i, r in enumerate(rb)}; sel = np.array([pos.get(r, -1) for r in rows])
        assert (sel >= 0).all(), "base predictions miss rows"; cand.append(("base: ego_l (map-trained, e.g. v1.1)", pb["ego_l"][sel][m]))
    print(f"\n## Ego offset from the painted-lane centre (truth = teacher, {m.sum()} end times with both lines 2.4-4.8 m apart)\n")
    print("| predictor | MAE m | median | 80 % | drift |true| > 0.6 m: precision / recall (n) | drift > 0.4 m: P / R (n) |\n|---|---|---|---|---|---|")
    for nm, q in cand:
        e = np.abs(q - t); a6 = pr(np.abs(q) > 0.6, np.abs(t) > 0.6); a4 = pr(np.abs(q) > 0.4, np.abs(t) > 0.4)
        print(f"| {nm} | {e.mean():.3f} | {np.median(e):.3f} | {np.quantile(e, .8):.3f} | {a6[0]:.0%} / {a6[1]:.0%} ({a6[2]}) | {a4[0]:.0%} / {a4[1]:.0%} ({a4[2]}) |")
    # distance from the ego side to the nearer seen line
    mm = np.isfinite(T["ln_L_y0"]) & np.isfinite(T["ln_R_y0"])
    dt = np.minimum(T["ln_L_y0"][mm], -T["ln_R_y0"][mm]) - HALF_W; dp = np.minimum(p["ln_L_y0"][mm], -p["ln_R_y0"][mm]) - HALF_W
    print(f"\n## Distance from the ego side to the nearer line (both lines seen, {mm.sum()} end times; half width {HALF_W} m)\n")
    print(f"MAE {np.abs(dp - dt).mean():.3f} m, median {np.median(np.abs(dp - dt)):.3f} m")
    for th in (0.5, 0.3, 0.1):
        a = pr(dp < th, dt < th); print(f"- closer than {th} m: precision {a[0]:.0%}, recall {a[1]:.0%} (true {a[2]})")
    mt = np.isfinite(T["map_ego_l"]) & m
    if mt.sum():
        d = T["map_ego_l"][mt] - T["ln_ego_l"][mt]
        print(f"\nmap label vs teacher on the same frames ({mt.sum()}): |diff| median {np.median(np.abs(d)):.3f} m, 80 % {np.quantile(np.abs(d), .8):.3f} m, corr {np.corrcoef(T['map_ego_l'][mt], T['ln_ego_l'][mt])[0, 1]:.2f}")


if __name__ == "__main__":
    main()
