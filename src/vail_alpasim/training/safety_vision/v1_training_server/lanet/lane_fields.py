#!/usr/bin/env python3
"""Lane pseudo-labels step 2 (CPU): per-lane ground fits of lane_pseudo.py -> vision-module lane targets (vm_spec.LANE_FIELDS).
Rules fixed 10-27 00:1x before looking at the full-set numbers:
  - x0 = 1.4 m (ego box centre, rig x); a line's lateral y0 = a + b x0 from its near fit (6-16 m ahead of the camera), left +;
    y10 / y20 = the quadratic fit at x0 + 10 / x0 + 20 m, only inside the line's seen range (xmax >= x - 1 m); fit residual < 0.2 m.
  - L = nearest line with 0 < y0 < 4.5 m, R = nearest with -4.5 < y0 <= 0; LL / RR = next line 2.0-5.5 m beyond L / R.
  - ok flags: 1 if the line is found, 0 if the frame is fine and the teacher saw no such line (absence = "the teacher sees none").
  - ln_ego_l = -(yL0 + yR0) / 2, ln_w = yL0 - yR0, ln_psi = -(atan bL + atan bR) / 2, only for 2.4 <= w <= 4.8 m.
  - flicker: a y0 (or ln_ego_l) more than 0.5 m off the mean of both 0.4 s neighbours (which agree within 0.3 m) is masked.
  - second teacher (UFLDv2): where it found the same-side line and differs by > 0.6 m from CLRerNet at y0, that line's numbers are masked.
    python -I lane_fields.py --fits DIR [--main clr --check ufld]   -> DIR/fields.parquet + a summary"""
import argparse, glob
import numpy as np, pandas as pd

X0 = 1.4; RES_MAX = 0.2


def lanes_of(P):
    """fits table -> per row arrays (n_rows, MAXL) of y0, b, q2, q1, q0, xmax, ok"""
    J = sorted({int(c[1:].split("_")[0]) for c in P.columns if c.startswith("L") and c.endswith("_a")}) or [0]
    g = lambda j, f: P[f"L{j}_{f}"].to_numpy(float) if f"L{j}_{f}" in P else np.full(len(P), np.nan)
    A = {f: np.stack([g(j, f) for j in J], 1) for f in ("a", "b", "q2", "q1", "q0", "xmax", "res")}
    A["y0"] = A["a"] + A["b"] * X0; A["ok"] = np.isfinite(A["y0"]) & (A["res"] < RES_MAX)
    return A


def pick(A):
    """index of L, R, LL, RR line per row (-1 = none)"""
    y = np.where(A["ok"], A["y0"], np.nan); n = len(y); idx = {k: np.full(n, -1) for k in ("L", "R", "LL", "RR")}
    pos = np.where((y > 0) & (y < 4.5), y, np.inf); neg = np.where((y <= 0) & (y > -4.5), y, -np.inf)
    iL = pos.argmin(1); hasL = np.isfinite(pos.min(1)); iR = neg.argmax(1); hasR = np.isfinite(neg.max(1))
    idx["L"][hasL] = iL[hasL]; idx["R"][hasR] = iR[hasR]
    yL = np.where(hasL, y[np.arange(n), iL], np.nan); yR = np.where(hasR, y[np.arange(n), iR], np.nan)
    d = y - yL[:, None]; c = np.where((d > 2.0) & (d < 5.5), d, np.inf); has = np.isfinite(c.min(1)); idx["LL"][has] = c.argmin(1)[has]
    d = yR[:, None] - y; c = np.where((d > 2.0) & (d < 5.5), d, np.inf); has = np.isfinite(c.min(1)); idx["RR"][has] = c.argmin(1)[has]
    return idx


def at(A, k, f):
    r = np.arange(len(k)); v = A[f][r, np.maximum(k, 0)]
    return np.where(k >= 0, v, np.nan)


def fields(P):
    A = lanes_of(P); I = pick(A); img = P.img_ok.to_numpy(bool); out = {}
    for s in ("L", "R", "LL", "RR"):
        k = I[s]; out[f"ln_{s}_ok"] = np.where(img, (k >= 0).astype(float), np.nan); out[f"ln_{s}_y0"] = at(A, k, "y0")
        if s in ("L", "R"):
            xm = at(A, k, "xmax"); q = [at(A, k, f) for f in ("q2", "q1", "q0")]
            for dx in (10, 20):
                x = X0 + dx; out[f"ln_{s}_y{dx}"] = np.where(xm >= x - 1, q[0] * x * x + q[1] * x + q[2], np.nan)
            out[f"_{s}_b"] = at(A, k, "b")
    w = out["ln_L_y0"] - out["ln_R_y0"]; good = (w >= 2.4) & (w <= 4.8)
    out["ln_ego_l"] = np.where(good, -(out["ln_L_y0"] + out["ln_R_y0"]) / 2, np.nan); out["ln_w"] = np.where(good, w, np.nan)
    out["ln_psi"] = np.where(good, -(np.arctan(out["_L_b"]) + np.arctan(out["_R_b"])) / 2, np.nan)
    F = pd.DataFrame(out).drop(columns=["_L_b", "_R_b"]); F.insert(0, "set", P.set.to_numpy()); F.insert(1, "session", P.session.to_numpy())
    F.insert(2, "t", P.t.to_numpy()); F.insert(3, "row", P.row.to_numpy())
    return F


def flicker(F):
    F = F.sort_values(["set", "session", "t"]).reset_index(drop=True); n0 = {}
    g = F.groupby(["set", "session"]).t; okp = (F.t - g.shift(1)) == 400_000; okn = (g.shift(-1) - F.t) == 400_000
    for c, dep in (("ln_L_y0", ["ln_L_y10", "ln_L_y20"]), ("ln_R_y0", ["ln_R_y10", "ln_R_y20"]), ("ln_ego_l", ["ln_psi", "ln_w"])):
        gp = F.groupby(["set", "session"])[c]; p, nx = gp.shift(1).where(okp), gp.shift(-1).where(okn)
        bad = (p - nx).abs().lt(0.3) & (F[c] - (p + nx) / 2).abs().gt(0.5)
        n0[c] = int(bad.sum()); F.loc[bad, [c] + dep] = np.nan
    return F, n0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fits", required=True); ap.add_argument("--main", default="clr"); ap.add_argument("--check", default="ufld")
    a = ap.parse_args()
    load = lambda nm: pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{a.fits}/fits_{nm}*.parquet"))], ignore_index=True)
    M = fields(load(a.main)); M, nf = flicker(M); print(f"{len(M)} frames; flicker-masked {nf}")
    if a.check:
        C = fields(load(a.check)).set_index(["set", "session", "t"]); M = M.set_index(["set", "session", "t"])
        for s in ("L", "R"):
            c = C[f"ln_{s}_y0"].reindex(M.index); d = (M[f"ln_{s}_y0"] - c).abs(); both = d.notna()
            bad = d > 0.6; M.loc[bad, [f"ln_{s}_y0", f"ln_{s}_y10", f"ln_{s}_y20"]] = np.nan
            print(f"  {s} line: {a.main} found {M[f'ln_{s}_ok'].mean():.0%}, {a.check} found {C[f'ln_{s}_ok'].mean():.0%}; both found {both.mean():.0%}, "
                  f"|diff| median {d[both].median():.3f} m, > 0.6 m (masked) {bad.sum()} ({bad.sum() / max(both.sum(), 1):.1%} of both)")
        badc = M.ln_L_y0.isna() | M.ln_R_y0.isna(); M.loc[badc, ["ln_ego_l", "ln_w", "ln_psi"]] = np.nan
        M = M.reset_index()
    M.to_parquet(f"{a.fits}/fields.parquet", index=False)
    print("coverage (finite share):", {c: round(float(M[c].notna().mean()), 3) for c in M.columns if c.startswith("ln_") and not c.endswith("_ok")})
    print("found share:", {c: round(float(M[c].mean()), 3) for c in M.columns if c.endswith("_ok")})


if __name__ == "__main__":
    main()
