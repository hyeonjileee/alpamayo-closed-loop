#!/usr/bin/env python3
"""[v2, <SRV>-f5 after D323: + path curvature ahead and the lateral acceleration it asks at the current speed] Hazard data for the value-function criterion (D314).

The criterion turns a candidate's 3.2 s end state into the scene score it is expected to lose (score rule of eval/aggregation/
scene_score.py: at-fault collision / offroad / lateral corridor exit -> 0; otherwise min(progress / 0.8, 1); a rear-end hit ends the
scored drive with the progress made so far). The event probabilities come from our own closed-loop drives: every 0.5 s of every
scored drive, the state as the value function can compute it for a candidate end state, and whether the drive ended with that event
in the next H s. Only the deployed expert's runs (G1 225, guard on, 441 scenes; val182 is kept out for validation).

State at t (ego box frame; actors are the logged boxes, which the simulator replays without reacting):
  v, a              ego speed (m/s) and acceleration over the last 0.5 s
  lead_*            nearest box ahead in the lane band (|dy| < 1.8 m): gap (bumper to bumper, m), closing speed (+ = closing),
                    headway (gap / v), ttc (gap / closing; 99 if opening)
  rear_*            same for the nearest box behind (closing + = the follower is catching up)
  side_gap          smallest lateral clearance to a box overlapping the ego box lengthwise (|dy| >= 1.8 m)
  lat, lat_v        signed offset of the ego rig from the human path (m, + = left) and its rate; head_err (rad)
  lag               ego minus human position along the human path at the same time (m, - = behind)
  prog              progress_rel at t
Labels: ev_front / ev_rear / ev_side / ev_lat (corridor exit or offroad) within H = 3 / 5 / 8 s, from the per-tick metrics: the first
collision of any kind ends the scored drive (its type = the flag set at that tick; at_fault = the scene failed on it); a corridor exit
or offroad counts only when the scene result (PR #215 fixed) failed on it.
    python -I hazard_data.py -> vf/hazard_rows.parquet"""
import glob, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "<HOME>/jm/SFT/sft")
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
RUNS = {"gon": ["<SFT_ROOT>/eval441_g1s225_gon", "<SFT_ROOT>/eval441_g1s225_gon_rerun"],
        "gon3": ["<SFT_ROOT>/eval441_g1s225_gon3", "<SFT_ROOT>/eval441_g1s225_gon3_rerun", "<SFT_ROOT>/eval441_g1s225_gon3_fill"],
        "gon4": ["<SFT_ROOT>/eval441_g1s225_gon4", "<SFT_ROOT>/eval441_g1s225_gon4_rerun"],
        "rank06w": ["<SFT_ROOT>/eval441_rank06w", "<SFT_ROOT>/eval441_rank06w_rerun"],
        "rank07": ["<SFT_ROOT>/eval441_rank07", "<SFT_ROOT>/eval441_rank07_rerun"],
        "ns06": ["<SFT_ROOT>/remote_runs/ns06_441", "<SFT_ROOT>/remote_runs/ns06_441_rerun"],
        "rank06k": ["<SFT_ROOT>/remote_runs/rank06k_441", "<SFT_ROOT>/remote_runs/rank06k_441_rerun"],
        "v3k": ["<SFT_ROOT>/remote_runs/v3k_441", "<SFT_ROOT>/remote_runs/v3k_441_rerun"]}
LANE = 1.8; HS = (3.0, 5.0, 8.0); STEP = 5          # every 5 ticks = 0.5 s


def yaw_of(q):
    return np.arctan2(2 * (q[..., 3] * q[..., 2] + q[..., 0] * q[..., 1]), 1 - 2 * (q[..., 1] ** 2 + q[..., 2] ** 2))


def interp(t, tt, xx):
    return np.stack([np.interp(t, tt, xx[:, i]) for i in range(xx.shape[1])], -1) if xx.ndim == 2 else np.interp(t, tt, xx)


def path_frame(P):
    """cumulative arc length and unit tangents of a polyline"""
    d = np.diff(P, axis=0); L = np.linalg.norm(d, axis=1); keep = np.r_[True, L > 1e-3]
    P = P[keep]; d = np.diff(P, axis=0); L = np.linalg.norm(d, axis=1)
    return P, np.r_[0, np.cumsum(L)], d / np.maximum(L[:, None], 1e-9)


def project(q, P, s, u):
    """station, signed lateral offset (+ left) and tangent of point q on polyline P"""
    a = P[:-1]; w = q[None] - a; tt = np.clip((w * u).sum(1), 0, np.diff(s))
    foot = a + u * tt[:, None]; dd = np.linalg.norm(q[None] - foot, axis=1); i = int(np.argmin(dd))
    lat = float(u[i, 0] * (q[1] - a[i, 1]) - u[i, 1] * (q[0] - a[i, 0]))
    return float(s[i] + tt[i]), lat, u[i]


def one(args):
    run, scene, rdir, res = args
    try:
        z = np.load(f"{rdir}/rollout_slim.npz")
        m = pd.read_parquet(f"{rdir}/metrics.parquet", columns=["name", "timestamps_us", "values"])
    except Exception as e:
        return []
    p = m.pivot_table(index="timestamps_us", columns="name", values="values", aggfunc="max").sort_index()
    mt = p.index.values.astype(np.int64); mres = res.get("metrics") or {}; fail = str(res.get("failure_reason") or "")

    def onset(col, ok=True):
        if not ok or col not in p: return None
        h = np.where(p[col].to_numpy() > 0)[0]
        return int(mt[h[0]]) if len(h) else None
    # the scored drive ends at the first collision of any kind; its type = the collision flag set at that tick (results carry no
    # per-type metrics, only the failure reason: at-fault collisions fail the scene, a rear-end hit only ends the scored drive)
    ev = {"front": None, "rear": None, "side": None,
          "lat": min([x for x in (onset("left_corridor_laterally", "left_corridor" in fail), onset("offroad", "offroad" in fail)) if x is not None], default=None)}
    tc = onset("collision_any")
    if tc is not None:
        at_tc = p.loc[tc]
        kind = "front" if at_tc.get("collision_front", 0) > 0 else "rear" if at_tc.get("collision_rear", 0) > 0 else "side"
        ev[kind] = tc
    et = z["ego_t"].astype(np.int64); ex = z["ego_xyz"][:, :2].astype(float); eyaw = np.unwrap(yaw_of(z["ego_quat"].astype(float)))
    gt_t = z["gt_t"].astype(np.int64); gx = z["gt_xyz"][:, :2].astype(float)
    off = z["rig_to_aabb"][:2].astype(float) if len(z["rig_to_aabb"]) else np.zeros(2); hl, hw = z["ego_aabb"][0] / 2, z["ego_aabb"][1] / 2
    P, s, u = path_frame(gx)
    if len(P) < 3: return []
    gs = np.array([project(q, P, s, u)[0] for q in gx])           # human station at its own log times
    ids = z["act_ids"]; dims = z["act_dims"].astype(float); ai = z["act_idx"]; at = z["act_t"].astype(np.int64); ax = z["act_xyz"][:, :2].astype(float)
    tracks = []
    for j in range(len(ids)):
        k = ai == j
        if k.sum() >= 2:
            o = np.argsort(at[k]); tracks.append((at[k][o], ax[k][o], dims[j]))
    t_end = min([x for x in ev.values() if x is not None], default=int(et[-1]))
    rows = []
    for i in range(16, len(et), STEP):
        t = int(et[i])
        if t >= t_end: break
        c = ex[i] + np.array([[np.cos(eyaw[i]), -np.sin(eyaw[i])], [np.sin(eyaw[i]), np.cos(eyaw[i])]]) @ off
        h = np.array([np.cos(eyaw[i]), np.sin(eyaw[i])]); n = np.array([-h[1], h[0]])
        vel = (ex[min(i + 2, len(ex) - 1)] - ex[i - 2]) / max((et[min(i + 2, len(ex) - 1)] - et[i - 2]) / 1e6, 1e-3)
        v = float(vel @ h); v5 = float(((ex[i - 3] - ex[i - 7]) / max((et[i - 3] - et[i - 7]) / 1e6, 1e-3)) @ h)
        r = dict(run=run, scene=scene, t=t, t_rel=(t - int(et[0])) / 1e6, v=v, a=(v - v5) / 0.4,
                 lead_gap=99.0, lead_close=0.0, rear_gap=99.0, rear_close=0.0, side_gap=9.0, n_near=0)
        for tt, xx, dm in tracks:
            if t < tt[0] or t > tt[-1]: continue
            q = interp(t, tt, xx); j0 = max(np.searchsorted(tt, t) - 1, 0); j1 = min(j0 + 1, len(tt) - 1)
            va = (xx[j1] - xx[j0]) / max((tt[j1] - tt[j0]) / 1e6, 1e-3) if j1 > j0 else np.zeros(2)
            d = q - c; dx, dy = float(d @ h), float(d @ n); ahl, ahw = dm[0] / 2, dm[1] / 2
            if abs(dx) < 40 and abs(dy) < 6: r["n_near"] += 1
            if abs(dy) < LANE:
                gap = abs(dx) - hl - ahl
                if dx > 0 and gap < r["lead_gap"]: r["lead_gap"], r["lead_close"] = gap, float((vel - va) @ h)
                if dx < 0 and gap < r["rear_gap"]: r["rear_gap"], r["rear_close"] = gap, float((va - vel) @ h)
            elif abs(dx) < hl + ahl:
                r["side_gap"] = min(r["side_gap"], abs(dy) - hw - ahw)
        for k in ("lead", "rear"):
            g, cl = r[f"{k}_gap"], r[f"{k}_close"]
            r[f"{k}_ttc"] = g / cl if (g < 99 and cl > 0.1) else 99.0
        r["lead_headway"] = r["lead_gap"] / max(v, 1.0) if r["lead_gap"] < 99 else 99.0
        st, lat, tg = project(ex[i], P, s, u); st0, lat0, _ = project(ex[i - 5], P, s, u)
        # v2: heading change of the human path over the next 10 / 25 m from the car's station (curvature ahead) and the lateral
        # acceleration that path asks at the current speed (D323: lateral exits come from entering turns faster than the human)
        for L_ in (10.0, 25.0):
            j0 = int(np.clip(np.searchsorted(s, st), 0, len(u) - 1)); j1 = int(np.clip(np.searchsorted(s, st + L_), 0, len(u) - 1))
            dh = float(np.arctan2(u[j0, 0] * u[j1, 1] - u[j0, 1] * u[j1, 0], u[j0] @ u[j1]))
            r[f"turn_{int(L_)}"] = dh; r[f"latacc_{int(L_)}"] = v * v * abs(dh) / L_
        r["lat"], r["lat_v"] = lat, (lat - lat0) / 0.5
        r["head_err"] = float(np.arctan2(h[0] * tg[1] - h[1] * tg[0], h @ tg))
        r["lag"] = st - float(np.interp(t, gt_t, gs)); r["v_gt"] = float(np.interp(t, gt_t[1:], np.diff(gs) / np.maximum(np.diff(gt_t) / 1e6, 1e-3)))
        r["prog"] = float(np.interp(t, mt, p["progress_rel"].ffill().fillna(0).to_numpy())) if "progress_rel" in p else np.nan
        for name, te in ev.items():
            r[f"tte_{name}"] = (te - t) / 1e6 if te is not None else np.nan
            for H in HS:
                r[f"ev_{name}_{int(H)}"] = int(te is not None and t < te <= t + H * 1e6)
        r.update(score=float(res.get("score") or 0.0), passed=bool(res.get("passed")), fail=fail[:40], at_fault=fail == "collision_at_fault")
        rows.append(r)
    return rows


def main():
    import report_sft441 as rep
    jobs = []
    for run, roots in RUNS.items():
        res = rep.results([Path(r) for r in roots if os.path.isdir(r)])
        files = {}
        for r in roots:
            for d in sorted(glob.glob(f"{r}/c*/rollouts/*/*/")):
                if os.path.exists(d + "metrics.parquet") and os.path.exists(d + "rollout_slim.npz"): files[Path(d).parent.name] = d
        for sc, d in files.items():
            x = res.get(sc)
            if x is not None and not rep.is_infra(x): jobs.append((run, sc, d, x))
    print(len(jobs), "scored drives", flush=True)
    with ProcessPoolExecutor(16) as ex:
        out = [r for rows in ex.map(one, jobs, chunksize=8) for r in rows]
    D = pd.DataFrame(out); D.to_parquet(V + "hazard_rows_v2.parquet", index=False); D.reset_index(drop=True).to_feather(V + "hazard_rows_v2.feather")
    print(len(D), "rows;", {k: int(D[f"ev_{k}_5"].sum()) for k in ("front", "rear", "side", "lat")}, "events within 5 s;",
          D.groupby("run").scene.nunique().to_dict())


if __name__ == "__main__":
    main()
