#!/usr/bin/env python3
"""Painted-lane lead labels (SFT D387: "is the car ahead between MY painted lines"): the lane teacher's ego
lines (lane_pseudo fits, L / R picked as lane_fields.py does) + the logged vehicle tracks (slim), both in the rig frame at the end time.
A line's lateral at x: the near linear fit before its first seen point, the quadratic inside its seen range (+1 m), unknown beyond.
  pl_F_pres  a vehicle (not pedestrian-sized) whose centre is between the left and right painted lines, gap 0-25 m ahead
             (1 = yes; 0 = none while both lines are seen at least 25 m past the front bumper; NaN = lines too short to say)
  pl_F_gap   its bumper-to-bumper gap (m), pl_F_l its centre's offset from the painted-lane centre at its x (left +)
  pl_F0_in   the map-lane lead (lane_labels2 F0, by actor id, gap <= 25 m) is between my painted lines (1 / 0; NaN if unknown)
    python -I pl_labels.py --fits <SFT_ROOT>/vf_frames/lanet/full --index <SFT_ROOT>/vf_frames/vm3 [--workers 24]  -> FITS/pl_fields.parquet"""
import argparse, glob, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lane_fields import lanes_of, pick

FR = "<SFT_ROOT>/vf_frames"; RANGE = float(os.environ.get("PL_RANGE", "20"))


def yaw_of(q):
    q = np.asarray(q, float)
    return np.arctan2(2 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]), 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2))


def line_y(c, x):
    """c = (a, b, q2, q1, q0, xmin, xmax) of one line, x rig metres -> lateral (NaN beyond the seen range)"""
    a, b, q2, q1, q0, xmin, xmax = c
    if not np.isfinite(a) or x > xmax + 1.0:
        return np.nan
    return a + b * x if x < xmin else q2 * x * x + q1 * x + q0


def session_job(args):
    set_, sess, P, L = args
    f = f"{FR}/{set_}/slim/{sess}.npz"
    if not os.path.exists(f) or len(P) == 0:
        return []
    z = np.load(f); et = z["ego_t"].astype(np.int64); o = np.argsort(et); et = et[o]; ex = z["ego_xyz"][o].astype(float); ey = np.unwrap(yaw_of(z["ego_quat"][o]))
    off = z["rig_to_aabb"][:2].astype(float) if len(z["rig_to_aabb"]) else np.zeros(2); Le = float(z["ego_aabb"][0]); xfront = off[0] + Le / 2
    tr = []
    for j in range(len(z["act_ids"])):
        k = z["act_idx"] == j; at = z["act_t"][k].astype(np.int64)
        if len(at) < 2:
            continue
        oo = np.argsort(at); tr.append((str(z["act_ids"][j]), at[oo], z["act_xyz"][k][oo][:, :2].astype(float), np.unwrap(z["act_yaw"][k][oo].astype(float)), z["act_dims"][j].astype(float)))
    A = lanes_of(P); I = pick(A); r_ = np.arange(len(P))
    J = sorted({int(c[1:].split("_")[0]) for c in P.columns if c.startswith("L") and c.endswith("_a")}) or [0]
    A["xmin"] = np.stack([P[f"L{j}_xmin"].to_numpy(float) if f"L{j}_xmin" in P else np.full(len(P), np.nan) for j in J], 1)
    def coef(k):
        return np.stack([np.where(k >= 0, A[c][r_, np.maximum(k, 0)], np.nan) for c in ("a", "b", "q2", "q1", "q0", "xmin", "xmax")], 1)
    CL, CR = coef(I["L"]), coef(I["R"])
    Lm = L.set_index("t") if len(L) else None
    rows = []
    for i, t in enumerate(P.t.to_numpy(np.int64)):
        rec = {"set": set_, "session": sess, "t": int(t), "pl_F_pres": np.nan, "pl_F_gap": np.nan, "pl_F_l": np.nan, "pl_F0_in": np.nan}
        rows.append(rec)
        if not P.img_ok.iloc[i] or not (np.isfinite(CL[i, 0]) and np.isfinite(CR[i, 0])) or t < et[0] or t > et[-1]:
            continue
        reach = min(CL[i, 6], CR[i, 6]) + 1.0
        x0, y0, h0 = np.interp(t, et, ex[:, 0]), np.interp(t, et, ex[:, 1]), np.interp(t, et, ey); c, s = np.cos(h0), np.sin(h0)
        best = None; f0_aid = None; f0_in = np.nan
        if Lm is not None and t in Lm.index:
            lr = Lm.loc[t]; lr = lr.iloc[0] if isinstance(lr, pd.DataFrame) else lr
            if lr.get("F0_pres", 0) == 1 and np.isfinite(lr.get("F0_gap", np.nan)) and lr["F0_gap"] <= RANGE:
                f0_aid = str(lr.get("F0_aid"))
        for aid, at, ax, ay, dm in tr:
            if t < at[0] or t > at[-1]:
                continue
            La, Wa = float(dm[0]), float(dm[1])
            if La < 2.5 and Wa < 1.2:
                continue                                        # pedestrian / cyclist sized
            px, py = np.interp(t, at, ax[:, 0]) - x0, np.interp(t, at, ax[:, 1]) - y0; xr, yr = c * px + s * py, -s * px + c * py
            ry = np.interp(t, at, ay) - h0; gap = xr - xfront - 0.5 * (La * abs(np.cos(ry)) + Wa * abs(np.sin(ry)))
            if aid != f0_aid and (gap < -1.0 or gap > RANGE):
                continue
            if xr > reach:
                continue
            yl, yrr = line_y(CL[i], xr), line_y(CR[i], xr)
            if not (np.isfinite(yl) and np.isfinite(yrr)) or yl - yrr < 1.5:
                continue
            inside = yrr < yr < yl
            if aid == f0_aid:
                f0_in = float(inside)
            if inside and -1.0 <= gap <= RANGE and (best is None or gap < best[0]):
                best = (gap, yr - (yl + yrr) / 2)
        if best is not None:
            rec.update(pl_F_pres=1.0, pl_F_gap=float(best[0]), pl_F_l=float(best[1]))
        elif reach - xfront >= RANGE:
            rec["pl_F_pres"] = 0.0
        rec["pl_F0_in"] = f0_in
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fits", required=True); ap.add_argument("--index", required=True); ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    F = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{a.fits}/fits_clr*.parquet"))], ignore_index=True)
    E = pd.read_parquet(f"{a.index}/ends.parquet")[["set", "session", "t"]]; F = F.merge(E, on=["set", "session", "t"])
    Ls = []
    for s in ("dg6", "dg6r"):
        L = pd.read_parquet(f"{FR}/{s}/lane_labels2.parquet", columns=["session", "t", "F0_pres", "F0_gap", "F0_aid"]); L["set"] = s; L["session"] = L.session.astype(str); Ls.append(L)
    L = pd.concat(Ls, ignore_index=True)
    jobs = []
    Lg = dict(tuple(L.groupby(["set", "session"])))
    for (s, sess), g in F.groupby(["set", "session"]):
        jobs.append((s, sess, g.sort_values("t").reset_index(drop=True), Lg.get((s, sess), pd.DataFrame())))
    if a.limit:
        jobs = jobs[:a.limit]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(session_job, jobs, chunksize=4):
            rows += r
    D = pd.DataFrame(rows); out = f"{a.fits}/pl_fields{'_test' if a.limit else ''}.parquet"; D.to_parquet(out, index=False)
    print(f"{len(D)} end times, {D.session.nunique()} drives -> {out}")
    print("pl_F_pres known", f"{D.pl_F_pres.notna().mean():.1%}", "share 1", f"{D.pl_F_pres.mean():.1%}", "| pl_F_gap median", f"{D.pl_F_gap.median():.1f} m",
          "| pl_F0_in known", f"{D.pl_F0_in.notna().mean():.1%}", "share in", f"{D.pl_F0_in.mean():.1%}")


if __name__ == "__main__":
    main()
