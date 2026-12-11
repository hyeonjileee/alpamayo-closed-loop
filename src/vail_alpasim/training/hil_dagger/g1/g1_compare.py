#!/usr/bin/env python3
"""G1 checkpoint table for the pick with the user (① 10-23). Plans of the start model (LON-D50) and of every G1 checkpoint on:
  g1lat  G1 held-out sideways-off rows (val scenes of the guard collection). Target = the B target (label' - guard shift, D257)
         and, for reference, the capped label itself
  d50    LON-D50's old lateral held-out rows (no guard; r4c_vallat_D50_v6b)
  on     on-track held-out moments (r4b_valon_v6b): the plan should NOT move here
Recovery: change of |plan 3 s sideways - target sideways| vs the start model, cm (- = better), scene-clustered SE, start error,
share of rows moved away from the target by > 0.2 m (as r5_compare.py).
On-track: change of |plan 3 s sideways - human| (+ = worse), the sideways shift of the plan by speed band (+ = left, the lean the
past lateral rounds amplified), share of moments whose 3 s point moved > 0.3 m sideways, and the 3 s longitudinal shift (speed held?).
    python -I g1_compare.py   -> eval/g1_compare.md"""
from pathlib import Path
import numpy as np, pandas as pd
G = Path("<SFT_ROOT>/analysis/qsel/gdagger"); GM = G / "manifest"; M = Path("<SFT_ROOT>/dagger/manifest"); E = G / "eval"
STEPS = ("75", "150", "225", "final"); BANDS = [-1, 8.33, 15, 20, 99]; BN = ["<30", "30-54", "54-72", ">=72"]
SETS = {"g1lat": (GM / "g1b_vallat.parquet", GM / "g1b_vallat.labels.npz", GM / "g1_vallat_cap.labels.npz"),
        "d50": (M / "r4c_vallat_D50_v6b.parquet", M / "r4c_vallat_D50_v6b.labels.npz", None)}
ON = (M / "r4b_valon_v6b.parquet", M / "r4b_valon_v6b.labels.npz")


def P(f):
    z = np.load(f); return {str(k): np.asarray(x).reshape(-1, 3) for k, x in zip(z["keys"], z["pred_xyz"])}


def lab(f):
    z = np.load(f); return {str(k): (np.asarray(x).reshape(-1, 3), v) for k, x, v in zip(z["keys"], z["future_xyz"], z["valid"])}


def se(x, sc):
    g = pd.Series(np.asarray(x, float)).groupby(np.asarray(sc)).mean(); return g.std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else np.nan


def recovery(key, step):
    man, lf, lf2 = SETS[key]; f0, f1 = E / f"{key}_start.npz", E / f"{key}_s{step}.npz"
    if not (f0.exists() and f1.exists()): return None
    m = pd.read_parquet(man).set_index("moment_id"); p0, p1 = P(f0), P(f1); out = []
    for lfile in (lf, lf2):
        if lfile is None: out.append(None); continue
        lb = lab(lfile); ks = [k for k in m.index if k in p0 and k in p1 and k in lb and lb[k][1][29]]
        if not ks: out.append(None); continue
        d = np.array([abs(p1[k][29, 1] - lb[k][0][29, 1]) - abs(p0[k][29, 1] - lb[k][0][29, 1]) for k in ks]); sc = m.loc[ks, "scene_id"]
        away = np.mean([(np.sign(p1[k][29, 1] - p0[k][29, 1]) != np.sign(lb[k][0][29, 1] - p0[k][29, 1])) and abs(p1[k][29, 1] - p0[k][29, 1]) > 0.2 for k in ks])
        out.append(f"{d.mean() * 100:+.1f} ± {se(d, sc) * 100:.1f} (n {len(ks)}, start {np.mean([abs(p0[k][29, 1] - lb[k][0][29, 1]) for k in ks]) * 100:.0f} cm, away {away:.0%})")
    return out


def ontrack(step):
    f0, f1 = E / "on_start.npz", E / f"on_s{step}.npz"
    if not (f0.exists() and f1.exists()): return None
    m = pd.read_parquet(ON[0]).set_index("moment_id"); lb = lab(ON[1]); p0, p1 = P(f0), P(f1); rows = []
    for k in m.index:
        if k not in p0 or k not in p1 or k not in lb or not lb[k][1][29]: continue
        h = lb[k][0][29, 1]
        rows.append({"scene": m.loc[k, "scene_id"], "v": m.loc[k, "v_gt"], "de": abs(p1[k][29, 1] - h) - abs(p0[k][29, 1] - h),
                     "dy": p1[k][29, 1] - p0[k][29, 1], "dx": p1[k][29, 0] - p0[k][29, 0], "e0": abs(p0[k][29, 1] - h)})
    T = pd.DataFrame(rows); T["band"] = pd.cut(T.v, BANDS, labels=BN).astype(str)
    lean = " / ".join(f"{b} {g.dy.mean() * 100:+.1f}" for b, g in T.groupby("band") if len(g) >= 15)
    return (f"{T.de.mean() * 100:+.1f} ± {se(T.de, T.scene) * 100:.1f} (n {len(T)}, start {T.e0.mean() * 100:.0f} cm)", lean,
            f"{(T.dy.abs() > 0.3).mean():.1%}", f"{T.dx.mean() * 100:+.1f} ± {se(T.dx, T.scene) * 100:.1f}")


L = ["# G1 checkpoints vs LON-D50 (start), open loop", "",
     "## Recovery: change of |plan 3 s sideways - target| vs the start model, cm (- = better)", "",
     "| checkpoint | G1 held-out, B target | G1 held-out, capped label | LON-D50 old lateral held-out |", "|---|---|---|---|"]
for s in STEPS:
    a, b = recovery("g1lat", s), recovery("d50", s)
    L.append(f"| {s} | {a[0] if a and a[0] else '-'} | {a[1] if a and a[1] else '-'} | {b[0] if b and b[0] else '-'} |")
L += ["", "## On-track held-out (the plan should not move)", "",
      "| checkpoint | |plan 3 s - human| sideways change, cm (+ = worse) | sideways shift by speed band, cm (+ = left) | moved > 0.3 m sideways | 3 s longitudinal shift, cm |",
      "|---|---|---|---|---|"]
for s in STEPS:
    o = ontrack(s)
    L.append(f"| {s} | " + (" | ".join(o) if o else "- | - | - | -") + " |")
(E / "g1_compare.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
