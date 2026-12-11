#!/usr/bin/env python3
"""Geometric candidates for the value function, open loop (D326 / D328): from the plan the driver sent at each decision tick of a
G1 225 hyb gv4 drive (Q3's plan, route guard already applied), three re-drawn plans that need no extra expert inference:
  lk  lane keep: every pose pulled sideways toward the stored route as the guard's shift does, but strong (beta 1.0, cap 2.0 m,
      ramp 2.0 s); speed profile unchanged. Only when the route covers the car.
  go  start: only when the car is below 1 m/s and the sent plan advances < 2 m in 3.2 s; along the stored route (the car's offset
      fading out over 2 s; straight along the car's yaw when the route does not cover the car), 1.2 m/s^2 up to 8 m/s.
  ts  turn slow: the guard v4 TCAP re-timing along the plan's own path under the route-curvature speed cap (ALAT 2.0, KMIN 0.02,
      ADEC 2.0, ABRAKE 3.0, VMIN 3.0), any cut kept (no MINCUT) and never ahead of the sent plan. Only when the route covers the car.
Each x k (0.95, 1, 1.05; re-timed like the q3 candidate of cand_outcomes), plus q3 itself x k; outcomes with cand_outcomes.outcome
(cost + GT columns), GEO points in the rig frame and route features as there. Parameters fixed before any outcome was seen (D328).
    python -I geo_outcomes.py --rows vf/rows_gcol.parquet --roots <SFT_ROOT>/cl_vfg_gcol --out vf/geo_gcol [--workers 16]"""
import argparse, glob, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
sys.path.insert(0, V)
import cand_outcomes as CO                                        # noqa: E402  (sets the guard env, imports the image's guard)
from route_nav.route_guard import RouteGuard                      # noqa: E402
from route_nav.types import Pose2D, RouteObservation             # noqa: E402
import geo_cands as GC                                            # noqa: E402  (the same code the driver runs, ctx_geo)
HD, VFF, KS, GEO = CO.HD, CO.VFF, CO.KS, CO.GEO
TYPES = GC.TYPES


def drive(args):
    sess, rows, rdir = args
    z = np.load(f"{rows.pack.iloc[0]}/scene.npz"); sl = np.load(f"{rdir}/rollout_slim.npz")
    m = pd.read_parquet(f"{rdir}/metrics.parquet", columns=["name", "timestamps_us", "values"])
    mp = m.pivot_table(index="timestamps_us", columns="name", values="values", aggfunc="max").sort_index(); mt = mp.index.values.astype(np.int64)
    col = lambda c, d: mp[c].ffill().fillna(d).to_numpy() if c in mp else np.full(len(mt), d)
    tot_m, full_m = col("progress_rel_to_total", 0.0), col("progress", 0.0); scale = float(tot_m[-1] / full_m[-1]) if full_m[-1] > 0 else 1.0
    yaw = HD.yaw_of(z["ego_quat"].astype(float)); et = z["ego_t"].astype(np.int64); exy = z["ego_xyz"][:, :2].astype(float)
    poses = [Pose2D(int(t), float(x), float(y), float(w)) for t, (x, y), w in zip(et, exy, yaw)]
    roff = z["route_off"]; routes = {int(t): RouteObservation(int(t), z["route_xy"][roff[i]:roff[i + 1]].astype(float)) for i, t in enumerate(z["route_t"])}
    pose_at = {p.timestamp_us: p for p in poses}; g = RouteGuard(); g.start(sess)
    sent = {int(n): sl["plan_xyz"][i, :, :2] for i, n in enumerate(sl["plan_now"])}; dec = {int(t): i for i, t in enumerate(rows.t0_us)}
    ids = sl["act_ids"]; dims = sl["act_dims"].astype(float); ai, at, ax, ay = sl["act_idx"], sl["act_t"].astype(np.int64), sl["act_xyz"][:, :2].astype(float), sl["act_yaw"].astype(float)
    tracks = [(at[ai == j], ax[ai == j], np.unwrap(ay[ai == j]), dims[j]) for j in range(len(ids)) if (ai == j).sum() >= 2]
    tracks = [(t[np.argsort(t)], x[np.argsort(t)], y[np.argsort(t)], d) for t, x, y, d in tracks]
    off = sl["rig_to_aabb"][:2].astype(float) if len(sl["rig_to_aabb"]) else np.zeros(2); ehl, ehw = sl["ego_aabb"][0] / 2, sl["ego_aabb"][1] / 2
    gx = sl["gt_xyz"][:, :2].astype(float); gt_t = sl["gt_t"].astype(np.int64); P, s, u = HD.path_frame(gx); Ltot = float(s[-1])
    gs = np.array([HD.project(q, P, s, u)[0] for q in gx])
    out, pi = [], 0
    for t in z["tick_t"].astype(np.int64):
        while pi < len(poses) and poses[pi].timestamp_us <= t:
            g.submit_pose(sess, poses[pi]); pi += 1
        if t in routes: g.submit_route(sess, routes[t])
        if not (t in dec and t in pose_at): continue
        i = dec[t]; car = pose_at[t]; qt = t + np.arange(65, dtype=np.int64) * 100_000
        lq = rows.exec_q3_xy.iloc[i] if "exec_q3_xy" in rows else None          # 10-25 DAgger: Q3's plan logged by the driver (vf_q3)
        lq = np.asarray(lq, float).reshape(-1, 2)[:65] if (lq is not None and not (isinstance(lq, float) and np.isnan(lq))) else None
        ep_ = rows.exec_pair.iloc[i] if "exec_pair" in rows else "q3"
        if ep_ != "q3" and lq is not None and len(lq) == 65 and np.isfinite(lq).all(): base = lq.astype(float)
        elif t in sent and np.isfinite(sent[t][:65]).all(): base = sent[t][:65].astype(float)      # as before (no logged plan)
        else: continue
        st0, _, _ = HD.project(np.array([car.x, car.y]), P, s, u)
        tot0 = float(np.interp(t, mt, tot_m)); lag0 = st0 - float(np.interp(t, gt_t, gs))
        v_car = float(np.hypot(*(np.array([car.x, car.y]) - np.array([np.interp(t - 200_000, et, exy[:, 0]), np.interp(t - 200_000, et, exy[:, 1])]))) / 0.2)
        adv32 = float(np.hypot(*(base[32] - base[0]))); route = g._session(sess).route
        dec_info = {"lat_move_default": np.nan, "lat_move_human": np.nan, "route_turn": np.nan, "route_step": np.nan}
        if GC.covered(g, route, car):
            # D329 "wrong block" check: sideways movement over the next 3.2 s as the change of the signed offset from the stored route
            # (what lk pulls toward), for the default plan (car now -> its 3.2 s pose) and for the human on the same stretch of road
            # (the human path between the car's station and the station of the plan's 3.2 s pose)
            def roff(q, hd):
                st_, d_, _ = g._project(route, np.asarray(q, float), hd)
                return d_ if route.covers(st_) else np.nan
            hdb = GC.RG._tangent_yaws(base, car.yaw_rad)
            dec_info["lat_move_default"] = roff(base[32], hdb[32]) - roff(car.xy, car.yaw_rad)
            sb = HD.project(base[32], P, s, u)[0]
            hp = lambda st_: np.array([np.interp(st_, s, P[:, 0]), np.interp(st_, s, P[:, 1])])
            hh = lambda st_: float(np.arctan2(*u[int(np.clip(np.searchsorted(s, st_) - 1, 0, len(u) - 1))][::-1]))
            dec_info["lat_move_human"] = roff(hp(sb), hh(sb)) - roff(hp(st0), hh(st0))
            # the stored route ahead of the car: heading change over 30 m (deg) and the largest sideways step within 40 m (the guard's
            # shape_ahead); route-relative movement is only a person's movement where the route itself has no step (D327 "step")
            scr, _, _ = g._project(route, car.xy, car.yaw_rad); dec_info["route_turn"], dec_info["route_step"] = route.shape_ahead(scr)
        cands = {"q3": (base, {})}
        for typ in TYPES:
            xy_t = GC.make(typ, g, route, car, int(t), qt, base, v_car)
            if xy_t is None: continue
            if typ == "lk":
                sh = np.hypot(*(xy_t - base).T); info = {"lk_shift16": float(sh[16]), "lk_shift32": float(sh[32])}
            elif typ == "ts":
                S = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(base, axis=0).T))]); Sn = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy_t, axis=0).T))])
                info = {"ts_back32": float(S[32] - Sn[32]), "ts_v1cut": float((S[11] - S[10]) / 0.1 - (Sn[11] - Sn[10]) / 0.1)}
            else:
                info = {"go_route": bool(GC.covered(g, route, car))}
            cands[typ] = (xy_t, info)
        c, sn = np.cos(car.yaw_rad), np.sin(car.yaw_rad)
        for typ, (xy0, info) in cands.items():
            for k in KS:
                xy = GC.retime(xy0, k)
                r = CO.outcome(xy, qt, t, tracks, off, ehl, ehw, P, s, u, gt_t, gs, st0, tot0, Ltot / scale, lag0)
                r.update(key=rows.key.iloc[i], session=sess, t0_us=int(t), pair=typ, k=k, v_car=v_car, adv32=adv32, **info, **dec_info)
                d = xy - xy[0]
                for h in GEO:
                    r[f"gx_{h}"], r[f"gy_{h}"] = float(c * d[h, 0] + sn * d[h, 1]), float(-sn * d[h, 0] + c * d[h, 1])
                rf = VFF.route_features(route, xy[list(GEO)], np.array([car.x, car.y]))
                for q, v in enumerate(rf): r[f"rf_{q}"] = float(v)
                out.append(r)
    return out


def safe_drive(args):
    try:
        return drive(args)
    except Exception as e:
        print(f"skip {args[0]}: {type(e).__name__}: {str(e)[:150]}", flush=True); return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rows", required=True); ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=16); ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    R = pd.read_parquet(a.rows); rd = {}
    for r in a.roots:
        for d in glob.glob(f"{r}/c*/rollouts/*/*/rollout_slim.npz"):
            if os.path.exists(os.path.join(os.path.dirname(d), "metrics.parquet")): rd[os.path.basename(os.path.dirname(d))] = os.path.dirname(d)
    jobs = [(sess, R.iloc[idx].sort_values("t0_us"), rd[sess]) for sess, idx in R.groupby("session_uuid").indices.items() if sess in rd]
    if a.limit: jobs = jobs[:a.limit]
    print(f"{len(jobs)} drives, {sum(len(j[1]) for j in jobs)} decisions", flush=True)
    rows, bad = [], 0
    with ProcessPoolExecutor(a.workers) as ex:
        for o in ex.map(safe_drive, jobs, chunksize=2):
            if o is None: bad += 1; continue
            rows += o
    D = pd.DataFrame(rows); D.to_parquet(a.out + ".parquet", index=False)
    n = D.groupby("pair").key.nunique().to_dict()
    print(f"{bad} drives failed; wrote {a.out}.parquet: {len(D)} rows; decisions with each candidate {n}", flush=True)


if __name__ == "__main__":
    main()
