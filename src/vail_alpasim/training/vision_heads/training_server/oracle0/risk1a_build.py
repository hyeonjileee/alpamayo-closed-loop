#!/usr/bin/env python3
"""Step 1a of the risk-head plan: one row per fresh-plan decision of the development drives (gcol / b1 /
b2, G1 225 hyb gv4 / gv5e on training scenes, the step-0 pools; 14,105 decisions in 1,108 drives, scene-disjoint pools) with
  labels     closed loop: the drive's outcome (fail_<pool>.parquet kind, t_event) and dt_to_event; open loop: the step-0 evaluator on the
             sent plan (eval.py events, full = True: collision time / kind, corridor exit, offroad, the margin versions, cmax, progress)
  features   ego kinematics and the sent plan's shape (runtime); the plan against the human path (the accumulated route lies on the human
             path, median 0.33 m, so this stands in for the route the driver has); truth that a perfect perception would give: follower /
             lead gap and closing speed, side cars (truth.parquet, 0.2 s grid; side only on b1 / b2), the road-edge distance of the ego box
             now and 0.4 s ago, and of the sent plan's boxes ahead (the scorer's same-level road-edge distance)
CPU only.    python -I risk1a_build.py [--workers 16] [--limit N]  -> oracle0/risk1a/rows.parquet"""
import argparse, glob, importlib.util, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; O = V + "oracle0/"; OUT = O + "risk1a/"
MICRO = "<SCRATCH>/micro/"
TAGS = {"gcol": ["cl_vfg_gcol", "cl_vfg_gcol_rerun"], "b1": ["cl_vfg_b1", "cl_vfg_b1e", "cl_vfg_b1e_rerun"], "b2": ["cl_vfg_b2", "cl_vfg_b2_rerun"]}
TRUTH = ["rear_gap", "rear_close", "front_gap", "front_close", "front_speed", "ego_speed", "left_dx", "left_dy", "left_rel", "right_dx", "right_dy", "right_rel"]
spec = importlib.util.spec_from_file_location("oracle_eval", O + "eval.py"); E = importlib.util.module_from_spec(spec)
sys.modules["oracle_eval"] = E; spec.loader.exec_module(E)
PJ = (8, 16, 24, 32, 48)                  # plan samples 0.8 / 1.6 / 2.4 / 3.2 / 4.8 s
EJ = (10, 15, 20, 32)                     # plan boxes for the forward road-edge distance 1.0 / 1.5 / 2.0 / 3.2 s


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def signed_offset(p, G):
    """signed distance of point p from polyline G (+ = left of the path direction)"""
    a = G[:-1]; ab = G[1:] - a; L2 = np.maximum((ab ** 2).sum(1), 1e-12); w = p[None] - a
    t = np.clip((w * ab).sum(1) / L2, 0.0, 1.0); q = a + t[:, None] * ab; d = np.hypot(*(p[None] - q).T); k = int(np.argmin(d))
    s = np.sign(ab[k, 0] * (p[1] - a[k, 1]) - ab[k, 1] * (p[0] - a[k, 0]))
    seg = np.hypot(*ab.T); cum = np.concatenate([[0.0], np.cumsum(seg)])
    return float(s * d[k]), float(cum[k] + t[k] * seg[k])


def path_heading(G, s):
    seg = np.hypot(*np.diff(G, axis=0).T); cum = np.concatenate([[0.0], np.cumsum(seg)]); k = int(np.clip(np.searchsorted(cum, s) - 1, 0, len(G) - 2))
    d = G[k + 1] - G[k]; return float(np.arctan2(d[1], d[0]))


def box_centre(xy, h, off):
    return xy + np.column_stack([np.cos(h) * off[0] - np.sin(h) * off[1], np.sin(h) * off[0] + np.cos(h) * off[1]])


def scene_job(args):
    scene, D, TR = args
    try:
        from alpasim_utils.artifact import Artifact
        sys.path.insert(0, "<HOME>/jm/SFT/sft/dagger"); import rollout_io as rio
        road = E.Road(Artifact(source=rio.usdz_of(scene)).map)
    except Exception as e:
        print(f"{scene}: no map ({type(e).__name__}: {str(e)[:100]})", flush=True); road = None
    out = []
    for sess, g in D.groupby("session_uuid"):
        sl = np.load(g.slim.iloc[0])
        W = SimpleNamespace(off=sl["rig_to_aabb"][:2].astype(float), oz=float(sl["rig_to_aabb"][2]), ea=sl["ego_aabb"][:2].astype(float) / 2)
        gq = E.yaw_q(sl["gt_quat"]); gx = sl["gt_xyz"][:, :2].astype(float); G = box_centre(gx, gq, W.off)
        G = G[np.concatenate([[True], np.hypot(*np.diff(G, axis=0).T) > 1e-6])]
        import shapely
        W.G, W.end_dir, W.gt_end, W.Gl = G, E.end_direction(G), int(sl["gt_t"][-1]), shapely.LineString(G)
        ids = sl["act_ids"]; dims = sl["act_dims"].astype(float); ai, at, ax, ay = sl["act_idx"], sl["act_t"].astype(np.int64), sl["act_xyz"][:, :2].astype(float), sl["act_yaw"].astype(float)
        tr = []
        for j in range(len(ids)):
            m = ai == j
            if m.sum() < 2: continue
            o = np.argsort(at[m]); tr.append((at[m][o], ax[m][o], np.unwrap(ay[m][o]), dims[j]))
        W.tracks = tr
        et = sl["ego_t"].astype(np.int64); ex = sl["ego_xyz"].astype(float); eyaw = np.unwrap(E.yaw_q(sl["ego_quat"]))
        pn = {int(t): i for i, t in enumerate(sl["plan_now"])}; ei = {int(t): i for i, t in enumerate(et)}
        T = TR.get(str(sess)); t_start = int(et[0])

        def truth_at(t):
            if T is None or not len(T): return {}
            k = int(np.argmin(np.abs(T.t.values - t)))
            if abs(int(T.t.values[k]) - t) > 150_000: return {}
            return {c: float(T[c].values[k]) for c in TRUTH if c in T}

        def edge(c, h, zz):
            if road is None: return np.nan
            return float(road.edge(road.ns, np.array([c[0], c[1], zz + W.oz, h]), E.box_poly(c, h, W.ea[0], W.ea[1])))

        for r in g.itertuples():
            t0 = int(r.t0_us)
            if t0 not in pn or t0 not in ei: print(f"{r.key}: t0 not in the slim", flush=True); continue
            i, e = pn[t0], ei[t0]; sxyz = sl["plan_xyz"][i].astype(float)
            if not np.isfinite(sxyz[:65]).all(): print(f"{r.key}: sent plan short", flush=True); continue
            sxy, sz = sxyz[:65, :2], sxyz[:65, 2]; x0 = ex[e]; yaw0 = float(E.yaw_q(sl["ego_quat"][e]))
            row = dict(key=r.key, pool=r.pool, scene=scene, session=str(sess), t0_us=t0, t_rel=(t0 - t_start) / 1e6, decision=int(r.decision),
                       drive_kind=r.drive_kind, t_event=r.t_event, dt_to_event=r.t_event - (t0 - t_start) / 1e6 if np.isfinite(r.t_event) else np.nan)
            ev = E.events(sxy, sz, t0, yaw0, W, road, full=True); row.update(ev)
            # ego kinematics (0.1 s ticks)
            sp = lambda a, b: float(np.hypot(*(ex[a, :2] - ex[b, :2]))) / ((et[a] - et[b]) / 1e6) if a > b >= 0 else np.nan
            v0 = sp(e, max(e - 2, 0)); v1 = sp(max(e - 10, 0), max(e - 12, 0)) if e >= 12 else np.nan
            row.update(f_v0=v0, f_a0=(v0 - v1) / 1.0 if np.isfinite(v1) else np.nan,
                       f_yawrate=float(eyaw[e] - eyaw[max(e - 5, 0)]) / max((et[e] - et[max(e - 5, 0)]) / 1e6, 0.1))
            # the sent plan in the t0 ego frame
            c_, s_ = np.cos(-yaw0), np.sin(-yaw0); d = sxy - x0[:2]; px, py = c_ * d[:, 0] - s_ * d[:, 1], s_ * d[:, 0] + c_ * d[:, 1]
            hs = E.headings(sxy, yaw0); seg = np.hypot(*np.diff(sxy, axis=0).T); pv = seg / 0.1
            for j in PJ: row[f"f_px{j}"], row[f"f_py{j}"] = float(px[j]), float(py[j])
            for j in (16, 32, 48): row[f"f_dh{j}"] = float(wrap(hs[j] - yaw0))
            for j in (8, 16, 32, 48): row[f"f_pv{j}"] = float(pv[j - 1])
            dh = np.diff(np.unwrap(hs)) / 0.1
            row.update(f_pv1=float(pv[0]), f_pacc16=float(pv[15] - pv[0]) / 1.5, f_pvmin=float(pv[:48].min()), f_platacc=float(np.abs(pv[:32] * dh[:32]).max()),
                       f_plen32=float(seg[:32].sum()), f_plen48=float(seg[:48].sum()))
            # against the human path (route stand-in)
            c = box_centre(sxy, hs, W.off); c0 = box_centre(x0[None, :2], np.array([yaw0]), W.off)[0]
            off0, s0 = signed_offset(c0, G); row.update(r_off0=off0, r_dyaw0=float(wrap(yaw0 - path_heading(G, s0))))
            for j in (16, 32, 48):
                o, _ = signed_offset(c[j], G); row[f"r_poff{j}"] = o
            for L in (20.0, 40.0): row[f"r_turn{int(L)}"] = float(wrap(path_heading(G, s0 + L) - path_heading(G, s0)))
            # perfect perception: truth now and 0.4 s ago, road-edge distance of the ego box now / 0.4 s ago and of the plan's boxes ahead
            tn = truth_at(t0); tp = truth_at(t0 - 400_000)
            for k_, v_ in tn.items(): row[f"t_{k_}"] = v_
            for k_ in ("rear_gap", "rear_close", "front_gap", "front_close"): row[f"t_{k_}_p4"] = tp.get(k_, np.nan)
            row["t_edge0"] = edge(c0, yaw0, float(ex[e, 2]))
            ep = max(e - 4, 0); cp = box_centre(ex[ep][None, :2], np.array([float(E.yaw_q(sl["ego_quat"][ep]))]), W.off)[0]
            row["t_edge_p4"] = edge(cp, float(E.yaw_q(sl["ego_quat"][ep])), float(ex[ep, 2]))
            for j in EJ: row[f"t_pedge{j}"] = edge(c[j], hs[j], sz[j])
            # the previous tick's plan (0.4 s ago) for the barrier stand-in
            tq = t0 - 400_000
            if tq in pn:
                q = sl["plan_xyz"][pn[tq]].astype(float)
                if np.isfinite(q[:21]).all():      # a cached plan 0.4 s ago: its tail past the fresh plan's horizon is NaN, 1.0-2.0 s ahead is kept
                    hq = E.headings(q[:21, :2], float(E.yaw_q(sl["ego_quat"][ep]))); cq = box_centre(q[:21, :2], hq, W.off)
                    row["t_pedge_p4"] = float(np.nanmin([edge(cq[j], hq[j], q[j, 2]) for j in (10, 15, 20)]))
            out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=16); ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True); rows, TR = [], {}
    for pool, roots in TAGS.items():
        F = pd.read_parquet(MICRO + f"fail_{pool}.parquet"); F["session"] = F.session.astype(str); F = F.set_index("session")
        R = pd.read_parquet(V + f"rows_{pool}.parquet"); R["session_uuid"] = R.session_uuid.astype(str)
        slim = {}
        for rt in roots:
            for f in sorted(glob.glob(f"<SFT_ROOT>/{rt}/c*/rollouts/*/*/rollout_slim.npz")): slim[Path(f).parts[-2]] = f
        R = R[R.session_uuid.isin(slim)].copy(); R["slim"] = R.session_uuid.map(slim); R["pool"] = pool
        R["drive_kind"] = R.session_uuid.map(F.kind).fillna("unknown"); R["t_event"] = R.session_uuid.map(F.t_event).astype(float)
        rows.append(R)
        T = pd.read_parquet(f"<SFT_ROOT>/vf_frames/{pool}/truth.parquet"); T["session"] = T.session.astype(str)
        for s, g in T.groupby("session"): TR[s] = g.sort_values("t").reset_index(drop=True)
    D = pd.concat(rows, ignore_index=True); scenes = list(D.scene_id.unique())
    if a.limit: scenes = scenes[:a.limit]
    print(f"{len(D)} decisions, {D.session_uuid.nunique()} drives, {len(scenes)} scenes", flush=True)
    jobs = [(s, D[D.scene_id == s], {k: TR[k] for k in D.session_uuid[D.scene_id == s].unique() if k in TR}) for s in scenes]
    out, t_s = [], time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for n, o in enumerate(ex.map(scene_job, jobs, chunksize=2)):
            out += o
            if n % 50 == 0: print(f"{n + 1}/{len(jobs)} scenes, {len(out)} rows, {time.time() - t_s:.0f} s", flush=True)
    X = pd.DataFrame(out); dst = OUT + ("rows.parquet" if not a.limit else f"rows_limit{a.limit}.parquet"); X.to_parquet(dst, index=False)
    print(f"wrote {dst}: {len(X)} rows, {time.time() - t_s:.0f} s", flush=True)


if __name__ == "__main__":
    main()
