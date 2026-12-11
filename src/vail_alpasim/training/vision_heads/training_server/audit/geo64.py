#!/usr/bin/env python3
"""Audit 3 (label horizon): geo_outcomes.py unchanged, plus each candidate's corridor check out to 6.4 s (the
plans are 6.4 s long; the labels look at 3.2 s): cmax64 = largest distance of the box centre to the human path over the whole plan (points
after the recording's end left out), cexit64 = it reaches the scorer's 4 m corridor. Same arguments as geo_outcomes.py.
    python -I geo64.py --rows vf/rows_gcol.parquet --roots ... --out vf/audit/geo64_gcol --workers 16"""
import sys
import numpy as np
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; sys.path.insert(0, V)
import cand_outcomes as CO  # noqa: E402
import geo_outcomes as GO  # noqa: E402
_orig = CO.outcome


def outcome64(xy, times, t0, tracks, off, ehl, ehw, P, s, u, gt_t, gs, st0, tot0, Lreach, lag0=np.nan):
    r = _orig(xy, times, t0, tracks, off, ehl, ehw, P, s, u, gt_t, gs, st0, tot0, Lreach, lag0)
    q, tt = np.asarray(xy[1:], float), np.asarray(times[1:])
    hd = np.unwrap(np.arctan2(*np.gradient(q, axis=0)[:, ::-1].T)); R = np.stack([np.cos(hd), -np.sin(hd), np.sin(hd), np.cos(hd)], -1).reshape(-1, 2, 2)
    cd = CO.corridor_dist(q + R @ off, P, CO.end_direction(P)) if len(P) >= 2 else np.zeros(len(q)); ok = tt <= gt_t[-1]
    r["cmax64"] = float(cd[ok].max()) if ok.any() else np.nan
    r["cexit64"] = int(bool((cd[ok] >= CO.CORRIDOR_M).any())) if ok.any() else 0
    hit = np.flatnonzero(ok & (cd >= CO.CORRIDOR_M)); r["cexit64_t"] = float((tt[hit[0]] - t0) / 1e6) if len(hit) else np.nan
    return r


CO.outcome = outcome64
if __name__ == "__main__":
    GO.main()
