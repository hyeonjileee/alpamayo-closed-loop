#!/usr/bin/env python3
"""Candidate outcome labels for the value function (D314).

For every decision tick of our own closed-loop drives (labels from qsel_label_vf.py: the 25 pair candidates the expert would sample
there, in the rig frame) and every time scale k, the plan the car would actually be sent - the route guard v4 of the deployed driver
applied to it (the image's own route_guard.py, replayed over the whole drive so its escalation state is the one the driver had, and
previewed per candidate without touching that state) - and what following it for 3.2 s leads to against the logged actor boxes
(log replay, the simulator does the same):
  coll_*      first box overlap within 3.2 s: front / rear / side (by where the actor is in the ego box frame), time
  end state   at 3.2 s, the hazard_data.py state (lead / rear gap, closing speed, TTC, headway, side gap, lateral offset and rate,
              heading error and lag against the human path, speed, acceleration, progress)
  p_*         event risk within 5 s after the end state (hazard_models.json, out-of-sample AUC front 0.79, rear 0.87, lat 0.72,
              partial 0.90); an overlap inside the window raises it to P_OVERLAP by kind (open loop vs replanning, measured on all w05 decisions: rear 0.98, front 0.29, side 0.38)
              p_lat: a corridor exit inside the window before the recording ends (box centre >= 4 m from the human path, the scorer's
              rule) raises it to P_EXIT; the lat model's |lat| polynomial is held at its peak beyond the vertex (it fell after 2.5 m:
              6.7 % there, 3.2 % at 4 m, 0.1 % at 6 m). p_lat_v1 / cost_v1 keep the old values; cexit, cexit_t, cmax (<SRV>-7d 10-24)
  cost        expected scene-score loss (score rule): front x (1 + AF) + lat x 1 + rear x max(0, 1 - share of the path done / 0.8)
              + partial x 0.421 (share done = progress_rel_to_total, the score's progress; 'prog' = pace, as the risk models)
Guard check: at every tick the replay's guarded executed plan is compared with the plan the driver sent (rollout_slim plan_xyz).
    python -I cand_outcomes.py --labels vf/label10_w05 --rows vf/rows_w05.parquet --roots <SFT_ROOT>/eval441_w05 ... --out vf/outcomes_w05"""
import argparse, glob, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
os.environ.update({"JM_ROUTE_GUARD": "on", "JM_GUARD_REACH": "1", "JM_GUARD_ESC": "1", "JM_GUARD_HGATE": "1",
                   "JM_COC_Q_AUDIT_PATH": "<TMP>/vf_guard_replay/b858-q3-audit.jsonl"})
os.makedirs("<TMP>/vf_guard_replay", exist_ok=True)
sys.path.insert(0, V + "guard_img")
from route_nav.route_guard import RouteGuard                     # noqa: E402  (md5 1eaefffd..., the gon4 image's guard v4)
from route_nav.types import Pose2D, RouteObservation             # noqa: E402
RouteGuard._log = lambda self, rec: None
sys.path.insert(0, V)
import hazard_data as HD                                          # noqa: E402
import vf_features as VFF                                         # noqa: E402
KS = (0.95, 1.0, 1.05); TAU = np.arange(1, 33) * 0.1; AF = 0.2; LANE = HD.LANE
GEO = (4, 10, 16, 20, 32)          # guarded plan points kept for the value function's candidate geometry (0.4 .. 3.2 s)
GT_GATE = 10.0     # D325: the time-matched longitudinal GT term only while the car is within 10 m of the human (else NaN)
P_OVERLAP = {"rear": 0.98, "front": 0.29, "side": 0.38}   # P(real collision within 3.6 s | the executed plan overlaps a logged box within 3.2 s), by kind: all w05 decisions 10-24 12:5x (rear 40/41, front 12/41, side 9/24; criterion_check.py)
CORRIDOR_M = 4.0   # the scorer's max_dist_to_gt_trajectory (wizard configs; eval/scorers/ground_truth.py)
P_EXIT = (1.0, 0.9)   # P(real corridor exit or offroad within 3.6 s | the executed plan's box centre leaves the corridor within 1.6 s / 1.6-3.2 s), windows the drive did not cut short: w05 37/37 and 48/52, gcol 3/3 and 3/5 (<SRV>-7d 10-24 16:3x)
HAZ_V2 = os.environ.get("JM_VF_HAZARD", "v1") == "v2"   # <SRV>-f5 after D323: v2 lateral-exit model with the path's curvature ahead (5 s AUC 0.72 -> 0.81)
HZ = json.load(open(V + ("hazard_models_v2.json" if HAZ_V2 else "hazard_models.json"))); PARTIAL_LOSS = HZ["loss"]["partial_mean_loss"]


def risk(name, X):
    m = HZ[f"{name}_5"]; z = m["intercept"] + sum(w * X[f] for f, w in zip(m["features"], m["coef"]))
    return 1 / (1 + np.exp(-z))


def end_direction(G):
    """final travel direction supported by >= 1 m of displacement (the scorer's _end_direction); None if the path never moves 1 m"""
    for p in G[-2::-1]:
        d = G[-1] - p; n = float(np.linalg.norm(d))
        if n >= 1.0: return d / n
    return None


def corridor_dist(Q, G, end_dir):
    """the scorer's _lateral_distance_to_gt for points Q (n, 2): distance to the human path G, or to its forward end ray when nearer"""
    a = G[:-1]; ab = G[1:] - a; L2 = np.maximum((ab ** 2).sum(1), 1e-12)
    w = Q[:, None, :] - a[None]; t = np.clip((w * ab[None]).sum(-1) / L2[None], 0.0, 1.0)
    d = np.linalg.norm(w - t[..., None] * ab[None], axis=-1).min(1)
    if end_dir is not None:
        o = Q - G[-1]; lat = np.abs(o[:, 0] * end_dir[1] - o[:, 1] * end_dir[0])
        d = np.where(o @ end_dir > 0, np.minimum(d, lat), d)
    return d


def lat_mono(Fl):
    """the lat model's |lat| polynomial held at its peak beyond the vertex, so the risk never falls as the car gets further out"""
    c = dict(zip(HZ["lat_5"]["features"], HZ["lat_5"]["coef"]))
    if c.get("alat2", 0.0) < 0 < c.get("alat", 0.0):
        a = np.minimum(Fl["alat"], -c["alat"] / (2 * c["alat2"])); Fl = Fl.assign(alat=a, alat2=a ** 2)
    return Fl


def local_plan(xy_rig, pose, t0, k):
    """the response the driver would send: [current pose] + the plan re-timed by k (entrypoint_gate.time_scale), local frame"""
    n = len(xy_rig); xy0 = np.vstack([np.zeros((1, 2)), xy_rig]); t = np.arange(n + 1, dtype=float)
    ti = (k * np.arange(1, int(np.floor(n / k)) + 1))[:n] if k != 1.0 else np.arange(1, n + 1, dtype=float)
    xy = np.column_stack([np.interp(ti, t, xy0[:, 0]), np.interp(ti, t, xy0[:, 1])])
    c, s = np.cos(pose.yaw_rad), np.sin(pose.yaw_rad)
    loc = np.column_stack([pose.x + c * xy[:, 0] - s * xy[:, 1], pose.y + s * xy[:, 0] + c * xy[:, 1]])
    times = t0 + np.arange(len(loc) + 1, dtype=np.int64) * 100_000
    return times, np.vstack([[pose.x, pose.y], loc])


def preview(g, sess, now, times, xy):
    """the guard's output for this plan at this tick, leaving the session's escalation state as it was"""
    s = g._session(sess)
    with s.lock:
        keep = (s.fire_since_us, s.last_fire_us, list(s.e_hist), s.esc)
        try:
            res = g.check(sess, now, times, xy)
            if res is None or not res["fire"]: return xy, False
            return xy + g.shift(res["route"], now, times, xy, res.get("esc", 0.0), res.get("headings")), True
        finally:
            s.fire_since_us, s.last_fire_us, s.e_hist, s.esc = keep[0], keep[1], keep[2], keep[3]


def obb_overlap(c1, h1, a1, c2, h2, a2):
    """2D separating-axis test, broadcast over leading dims: centres c (..., 2), headings h, half sizes a (..., 2)"""
    ax = [np.stack([np.cos(h1), np.sin(h1)], -1), np.stack([-np.sin(h1), np.cos(h1)], -1),
          np.stack([np.cos(h2), np.sin(h2)], -1), np.stack([-np.sin(h2), np.cos(h2)], -1)]
    d = c2 - c1; sep = np.zeros(np.broadcast(c1[..., 0], c2[..., 0]).shape, bool)
    for u in ax:
        r1 = a1[..., 0] * np.abs((ax[0] * u).sum(-1)) + a1[..., 1] * np.abs((ax[1] * u).sum(-1))
        r2 = a2[..., 0] * np.abs((ax[2] * u).sum(-1)) + a2[..., 1] * np.abs((ax[3] * u).sum(-1))
        sep |= np.abs((d * u).sum(-1)) > r1 + r2
    return ~sep


def drive(args):
    sess, rows, plans, pairs, rdir = args
    z = np.load(f"{rows.pack.iloc[0]}/scene.npz"); sl = np.load(f"{rdir}/rollout_slim.npz")
    m = pd.read_parquet(f"{rdir}/metrics.parquet", columns=["name", "timestamps_us", "values"])
    mp = m.pivot_table(index="timestamps_us", columns="name", values="values", aggfunc="max").sort_index()
    mt = mp.index.values.astype(np.int64)
    col = lambda c, d: mp[c].ffill().fillna(d).to_numpy() if c in mp else np.full(len(mt), d)
    # progress_rel = pace (ego / human progress so far, the risk models' 'prog'); progress_rel_to_total = share of the reachable path done,
    # what the scene score uses (a rear-end hit leaves min(that / 0.8, 1)); scale = reachable / full path length
    pace_m, tot_m, full_m = col("progress_rel", 1.0), col("progress_rel_to_total", 0.0), col("progress", 0.0)
    scale = float(tot_m[-1] / full_m[-1]) if full_m[-1] > 0 else 1.0
    # guard replay inputs (the messages the driver got): ego poses, route messages, drive ticks
    yaw = HD.yaw_of(z["ego_quat"].astype(float))
    poses = [Pose2D(int(t), float(x), float(y), float(w)) for t, (x, y), w in zip(z["ego_t"], z["ego_xyz"][:, :2], yaw)]
    roff = z["route_off"]; routes = {int(t): RouteObservation(int(t), z["route_xy"][roff[i]:roff[i + 1]].astype(float)) for i, t in enumerate(z["route_t"])}
    pose_at = {p.timestamp_us: p for p in poses}
    g = RouteGuard(); g.start(sess)
    # executed candidate of this run (w05: 0.5|0.5, k 1): sent plans to check the replay against
    jx = list(pairs).index("0.5|0.5"); sent = {int(n): (sl["plan_t"][i], sl["plan_xyz"][i, :, :2]) for i, n in enumerate(sl["plan_now"])}
    dec = {int(t): i for i, t in enumerate(rows.t0_us)}
    # actors (boxes, log replay) and the human path
    ids = sl["act_ids"]; dims = sl["act_dims"].astype(float); ai, at, ax, ay = sl["act_idx"], sl["act_t"].astype(np.int64), sl["act_xyz"][:, :2].astype(float), sl["act_yaw"].astype(float)
    tracks = [(at[ai == j], ax[ai == j], np.unwrap(ay[ai == j]), dims[j]) for j in range(len(ids)) if (ai == j).sum() >= 2]
    tracks = [(t[np.argsort(t)], x[np.argsort(t)], y[np.argsort(t)], d) for t, x, y, d in tracks]
    off = sl["rig_to_aabb"][:2].astype(float) if len(sl["rig_to_aabb"]) else np.zeros(2); ehl, ehw = sl["ego_aabb"][0] / 2, sl["ego_aabb"][1] / 2
    gx = sl["gt_xyz"][:, :2].astype(float); gt_t = sl["gt_t"].astype(np.int64); P, s, u = HD.path_frame(gx); Ltot = float(s[-1])
    gs = np.array([HD.project(q, P, s, u)[0] for q in gx])
    out, chk, cur, pi = [], [], None, 0
    for t in z["tick_t"].astype(np.int64):
        while pi < len(poses) and poses[pi].timestamp_us <= t:
            g.submit_pose(sess, poses[pi]); pi += 1
        if t in routes: g.submit_route(sess, routes[t])
        if t in dec and t in pose_at:
            i = dec[t]; pose = pose_at[t]
            st0, _, _ = HD.project(np.array([pose.x, pose.y]), P, s, u)
            tot0 = float(np.interp(t, mt, tot_m)); lag0 = st0 - float(np.interp(t, gt_t, gs))
            for j, pr in enumerate(pairs):
                for k in KS:
                    times, xy = local_plan(plans[i, j, :, :2].astype(float), pose, t, k)
                    gxy, fired = preview(g, sess, t, times, xy)
                    r = outcome(gxy, times, t, tracks, off, ehl, ehw, P, s, u, gt_t, gs, st0, tot0, Ltot / scale, lag0)
                    r.update(key=rows.key.iloc[i], session=sess, t0_us=int(t), pair=pr, k=k, guard_fired=fired,
                             guard_shift=float(np.abs(gxy - xy).max()))
                    c, sn = np.cos(pose.yaw_rad), np.sin(pose.yaw_rad); d = gxy - gxy[0]           # the guarded plan in the t0 rig frame
                    for h in GEO:
                        r[f"gx_{h}"], r[f"gy_{h}"] = float(c * d[h, 0] + sn * d[h, 1]), float(-sn * d[h, 0] + c * d[h, 1])
                    rf = VFF.route_features(g._session(sess).route, gxy[list(GEO)], np.array([pose.x, pose.y]))   # D318, as the driver
                    for q, v in enumerate(rf): r[f"rf_{q}"] = float(v)
                    out.append(r)
            # the plan the driver actually executed here (value-function drives: their pick, from the audit via build_rows; else 0.5|0.5 k 1)
            ep = rows.exec_pair.iloc[i] if "exec_pair" in rows else "0.5|0.5"; ek = float(rows.exec_k.iloc[i]) if "exec_k" in rows else 1.0
            lq = rows.exec_q3_xy.iloc[i] if "exec_q3_xy" in rows else None      # 10-25 DAgger: Q3's plan logged by the driver (vf_q3)
            lq = np.asarray(lq, float).reshape(-1, 2)[:65] if (lq is not None and not (isinstance(lq, float) and np.isnan(lq))) else None
            q3src = (sent[t][1][:65] if (ep == "q3" and t in sent and np.isfinite(sent[t][1][:65]).all()) else
                     (lq if (ep != "q3" and lq is not None and len(lq) == 65 and np.isfinite(lq).all()) else None))
            if q3src is not None:
                # D325: Q3's own plan (G1 225 hyb gv4 drives) = the plan the driver sent at this tick (guard already applied), as candidate
                # "q3" x k (re-timed like time_scale); the guard replay keeps the nearest grid pair as the raw executed plan.
                # 10-25: when the value function executed another candidate, the driver's logged Q3 plan (same form: guarded, k 1, 65 poses)
                if True:
                    base = q3src.astype(float); c, sn = np.cos(pose.yaw_rad), np.sin(pose.yaw_rad)
                    for k in KS:
                        ti = np.minimum(k * np.arange(1, 65), 64.0); qxy = np.vstack([base[0], np.column_stack([np.interp(ti, np.arange(65), base[:, 0]), np.interp(ti, np.arange(65), base[:, 1])])])
                        qt = t + np.arange(65, dtype=np.int64) * 100_000
                        r = outcome(qxy, qt, t, tracks, off, ehl, ehw, P, s, u, gt_t, gs, st0, tot0, Ltot / scale, lag0)
                        r.update(key=rows.key.iloc[i], session=sess, t0_us=int(t), pair="q3", k=k, guard_fired=False, guard_shift=0.0)
                        d = qxy - qxy[0]
                        for h in GEO:
                            r[f"gx_{h}"], r[f"gy_{h}"] = float(c * d[h, 0] + sn * d[h, 1]), float(-sn * d[h, 0] + c * d[h, 1])
                        rf = VFF.route_features(g._session(sess).route, qxy[list(GEO)], np.array([pose.x, pose.y]))
                        for q, v in enumerate(rf): r[f"rf_{q}"] = float(v)
                        out.append(r)
            if ep == "q3":        # (as before: the guard replay keeps the nearest grid pair of Q3's executed weights)
                ep = rows.exec_raw.iloc[i] if "exec_raw" in rows else "0.5|0.5"; ek = 1.0
            je = list(pairs).index(ep) if ep in list(pairs) else jx
            cur = local_plan(plans[i, je, :, :2].astype(float), pose, t, ek)
        if cur is not None and t in sent:
            keep = cur[0] >= t; times, xy = cur[0][keep], cur[1][keep]
            res = g.check(sess, int(t), times, xy)
            if res is not None and res["fire"]:
                xy = xy + g.shift(res["route"], int(t), times, xy, res.get("esc", 0.0), res.get("headings"))
            st, sx = sent[t]; n = min(len(xy), int(np.isfinite(sx[:, 0]).sum()))
            chk.append(float(np.abs(xy[:n] - sx[:n]).max()) if n else np.nan)
    return out, chk


def safe_drive(args):
    try:
        return drive(args)
    except Exception as e:
        print(f"skip {args[0]}: {type(e).__name__}: {str(e)[:150]}", flush=True); return None, None


def outcome(xy, times, t0, tracks, off, ehl, ehw, P, s, u, gt_t, gs, st0, tot0, Lreach, lag0=np.nan):
    """follow the (guarded) plan for 3.2 s against the actor boxes; end state at 3.2 s as in hazard_data.py; risks and cost;
    D325 GT-return columns: gt_lat = mean |distance to the human path| at the GEO points (spatial, always valid: the scorer's corridor is
    the distance to the GT path), gt_lat16 at 1.6 s, gt_lon = mean |station - the human's station at the same time| at those points,
    only when the car is within GT_GATE m of the human now (|lag0|), else NaN"""
    K = len(TAU); xy_now, t_now = xy[0], times[0]; h_now = np.arctan2(*(xy[1] - xy[0])[::-1]) if np.linalg.norm(xy[1] - xy[0]) > 1e-3 else 0.0
    xy = xy[1:K + 1]; tt = times[1:K + 1]
    ec_now = xy_now + np.array([[np.cos(h_now), -np.sin(h_now)], [np.sin(h_now), np.cos(h_now)]]) @ off
    hd = np.unwrap(np.arctan2(*np.gradient(xy, axis=0)[:, ::-1].T)); R = np.stack([np.cos(hd), -np.sin(hd), np.sin(hd), np.cos(hd)], -1).reshape(-1, 2, 2)
    ec = xy + (R @ off); vel = np.gradient(xy, axis=0) / 0.1
    r = dict(coll=0, coll_t=np.nan, coll_kind="", lead_gap=99.0, lead_close=0.0, rear_gap=99.0, rear_close=0.0, side_gap=9.0, n_near=0)
    first = None
    for at, ax, ay, dm in tracks:
        ok = (tt >= at[0]) & (tt <= at[-1])
        if not ok.any(): continue
        q = np.column_stack([np.interp(tt, at, ax[:, 0]), np.interp(tt, at, ax[:, 1])]); qy = np.interp(tt, at, ay)
        # a box that already overlaps the ego box at the decision time without a collision in the drive is one the scorer does not count
        # (checked on w05 shard 0: 13 of 22 predicted overlaps of the executed plan were such, most at 0.1 s)
        pre = t_now >= at[0] and t_now <= at[-1] and bool(obb_overlap(ec_now, np.array(h_now), np.array([ehl, ehw]),
                                                                     np.array([np.interp(t_now, at, ax[:, 0]), np.interp(t_now, at, ax[:, 1])]), np.array(np.interp(t_now, at, ay)), dm[:2] / 2))
        hit = obb_overlap(ec, hd, np.array([ehl, ehw]), q, qy, dm[:2] / 2) & ok & (not pre)
        if hit.any():
            j = int(np.argmax(hit)); d = q[j] - ec[j]; h = np.array([np.cos(hd[j]), np.sin(hd[j])]); n = np.array([-h[1], h[0]])
            dx, dy = float(d @ h), float(d @ n)
            kind = "front" if (dx > 0 and abs(dy) < ehw + dm[1] / 2) else "rear" if (dx < 0 and abs(dy) < ehw + dm[1] / 2) else "side"
            if first is None or j < first[0]: first = (j, kind)
        if not ok[-1]: continue
        h = np.array([np.cos(hd[-1]), np.sin(hd[-1])]); n = np.array([-h[1], h[0]])
        j1 = max(np.searchsorted(at, tt[-1]) - 1, 0); j2 = min(j1 + 1, len(at) - 1)
        va = (ax[j2] - ax[j1]) / max((at[j2] - at[j1]) / 1e6, 1e-3) if j2 > j1 else np.zeros(2)
        d = q[-1] - ec[-1]; dx, dy = float(d @ h), float(d @ n); ahl, ahw = dm[0] / 2, dm[1] / 2
        if abs(dx) < 40 and abs(dy) < 6: r["n_near"] += 1
        if abs(dy) < LANE:
            gap = abs(dx) - ehl - ahl
            if dx > 0 and gap < r["lead_gap"]: r["lead_gap"], r["lead_close"] = gap, float((vel[-1] - va) @ h)
            if dx < 0 and gap < r["rear_gap"]: r["rear_gap"], r["rear_close"] = gap, float((va - vel[-1]) @ h)
        elif abs(dx) < ehl + ahl:
            r["side_gap"] = min(r["side_gap"], abs(dy) - ehw - ahw)
    if first is not None: r.update(coll=1, coll_t=float(TAU[first[0]]), coll_kind=first[1])
    # corridor exit inside the window, before the recording ends: the scorer fails the drive there (<SRV>-7d 10-24)
    cd = corridor_dist(ec, P, end_direction(P)) if len(P) >= 2 else np.zeros(len(ec))
    cx = np.flatnonzero((cd >= CORRIDOR_M) & (tt <= gt_t[-1]))
    r.update(cmax=float(cd.max()), cexit=int(len(cx) > 0), cexit_t=float(TAU[cx[0]]) if len(cx) else np.nan)
    v = float(vel[-1] @ np.array([np.cos(hd[-1]), np.sin(hd[-1])])); v5 = float(vel[-6] @ np.array([np.cos(hd[-6]), np.sin(hd[-6])]))
    for k in ("lead", "rear"):
        g, cl = r[f"{k}_gap"], r[f"{k}_close"]; r[f"{k}_ttc"] = g / cl if (g < 99 and cl > 0.1) else 99.0
    r["lead_headway"] = r["lead_gap"] / max(v, 1.0) if r["lead_gap"] < 99 else 99.0
    st, lat, tg = HD.project(xy[-1], P, s, u); _, lat0, _ = HD.project(xy[-6], P, s, u)
    r.update(v=v, a=(v - v5) / 0.5, lat=lat, lat_v=(lat - lat0) / 0.5, head_err=float(np.arctan2(np.cos(hd[-1]) * tg[1] - np.sin(hd[-1]) * tg[0], np.cos(hd[-1]) * tg[0] + np.sin(hd[-1]) * tg[1])),
             lag=st - float(np.interp(tt[-1], gt_t, gs)), v_gt=float(np.interp(tt[-1], gt_t[1:], np.diff(gs) / np.maximum(np.diff(gt_t) / 1e6, 1e-3))),
             prog=float(np.clip(st / max(float(np.interp(tt[-1], gt_t, gs)), 1e-3), 0.0, 1.2)), prog_total=min(tot0 + (st - st0) / max(Lreach, 1.0), 1.0),
             t_rel=np.nan, adv=st - st0)
    for L_ in (10.0, 25.0):        # curvature of the human path ahead of the end point and the lateral acceleration it asks at the end speed
        j0 = int(np.clip(np.searchsorted(s, st), 0, len(u) - 1)); j1 = int(np.clip(np.searchsorted(s, st + L_), 0, len(u) - 1))
        dh = float(np.arctan2(u[j0, 0] * u[j1, 1] - u[j0, 1] * u[j1, 0], u[j0] @ u[j1])); r[f"turn_{int(L_)}"] = dh; r[f"latacc_{int(L_)}"] = v * v * abs(dh) / L_
    gl, gn = [], []
    for h in GEO:
        st_h, lat_h, _ = HD.project(xy[h - 1], P, s, u); gl.append(abs(lat_h)); gn.append(st_h - float(np.interp(tt[h - 1], gt_t, gs)))
    r.update(gt_lat=float(np.mean(gl)), gt_lat16=float(gl[GEO.index(16)]),
             gt_lon=float(np.mean(np.abs(gn))) if (np.isfinite(lag0) and abs(lag0) < GT_GATE) else np.nan)
    X = pd.DataFrame([r]); F = HD_feats(X)
    pf, pr_, pl_v1, pp = (float(risk(n, F[n]).iloc[0]) for n in ("front", "rear", "lat", "partial"))
    pl = float(risk("lat", lat_mono(F["lat"])).iloc[0])
    if r["cexit"]: pl = max(pl, P_EXIT[0] if r["cexit_t"] <= 1.6 + 1e-6 else P_EXIT[1])
    ps = 0.0
    if r["coll"]:      # an overlap inside the 3.2 s window, by kind, at the rate it was a real collision for the executed plan (P_OVERLAP)
        if r["coll_kind"] == "front": pf = max(pf, P_OVERLAP["front"])
        elif r["coll_kind"] == "rear": pr_ = max(pr_, P_OVERLAP["rear"])
        else: ps = P_OVERLAP["side"]
    rest = pf * (1 + AF) + ps * (1 + AF) + pr_ * max(0.0, 1 - r["prog_total"] / 0.8) + pp * PARTIAL_LOSS
    r.update(p_front=pf, p_rear=pr_, p_lat=pl, p_partial=pp, p_side=ps, p_lat_v1=pl_v1, cost=rest + pl, cost_v1=rest + pl_v1)
    return r


def HD_feats(X):
    import hazard_feats_v2 as HF2, hazard_feats as HF1
    HF = HF2 if HAZ_V2 else HF1
    X = X.copy(); X["t_rel"] = X["t_rel"].fillna(10.0)     # the partial model's time term at a typical mid-drive value
    return HF.feats(X)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--labels", required=True); ap.add_argument("--rows", required=True)
    ap.add_argument("--roots", nargs="+", required=True); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    L = pd.read_parquet(a.labels + ".parquet"); Z = np.load(a.labels + ".npz"); pairs = list(Z["pairs"])
    R = pd.read_parquet(a.rows).set_index("key").loc[L.key].reset_index()
    rd = {}
    for r in a.roots:
        for d in glob.glob(f"{r}/c*/rollouts/*/*/rollout_slim.npz"):
            if os.path.exists(os.path.join(os.path.dirname(d), "metrics.parquet")):    # infra-failed rollouts have a slim but no scored metrics
                rd[os.path.basename(os.path.dirname(d))] = os.path.dirname(d)
    jobs = []
    for sess, idx in R.groupby("session_uuid").indices.items():
        if sess in rd: jobs.append((sess, R.iloc[idx].sort_values("t0_us"), Z["plans"][idx[np.argsort(R.t0_us.values[idx])]], pairs, rd[sess]))
    if a.limit: jobs = jobs[:a.limit]
    print(f"{len(jobs)} drives, {sum(len(j[1]) for j in jobs)} decisions x {len(pairs)} pairs x {len(KS)} k", flush=True)
    rows, chks, bad = [], [], 0
    with ProcessPoolExecutor(a.workers) as ex:
        for o, c in ex.map(safe_drive, jobs, chunksize=2):
            if o is None: bad += 1; continue
            rows += o; chks += c
    print(f"{bad} drives failed and were skipped", flush=True)
    D = pd.DataFrame(rows); D.to_parquet(a.out + ".parquet", index=False)
    c = np.array(chks, float); c = c[np.isfinite(c)]
    print(f"wrote {a.out}.parquet: {len(D)} candidate rows; guard replay vs sent plans: {len(c)} ticks, max |diff| median {np.median(c) * 100:.2f} cm, "
          f"p99 {np.percentile(c, 99) * 100:.2f} cm, > 5 cm {np.mean(c > 0.05):.2%}; candidates the guard moved {D.guard_fired.mean():.1%}")


if __name__ == "__main__":
    main()
