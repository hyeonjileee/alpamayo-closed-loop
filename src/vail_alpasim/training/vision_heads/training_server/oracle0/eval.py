#!/usr/bin/env python3
"""Step 0 evaluator: at every decision moment before a development-drive failure (moments.py),
each candidate plan followed exactly for H = 4.8 s against the logged world (log-replay actor boxes, the human path, the scene map),
with the scorer's own geometry:
  collision  ego box (rig + rig_to_aabb, ego_aabb) overlapping an actor box (SAT), kind front / rear / side by where the actor is in
             the ego box frame (as cand_outcomes.py); an actor box already overlapping at t0 is not counted
  corridor   box centre >= 4 m from the human path at the box centre (the scorer's _lateral_distance_to_gt: the path union its forward
             end ray; the scorer moves the human path to the box centre too), only while the recording lasts
  offroad    the scorer's rule (eval/scorers/offroad.py): no current lane (get_current_lane, 6 m) polygon and not the union of > 1 lanes
             contains the box, and the nearest same-level road edge is < 1e-3 m away
  progress   station gain of the box centre along the human path by 3.2 s and 4.8 s
Families (65 world poses from the car's pose at t0, 0.1 s apart):
  sent     the plan the driver sent (rollout_slim plan_xyz at t0: Q3, k 1, route guard)
  struct   rule variants of the sent plan: lateral -1 / -0.6 / -0.3 / +0.3 / +0.6 / +1 m (smoothstep in over 1.6 s, then held; only when
           the plan moves >= 2 m by 1.6 s), braking 1.5 / 3 m/s^2 from now (never faster than the plan), time scale k 1.1 / 1.25
  pair     the 25 CoC-CFG w pairs (label10_<pool>: packed, noise seed 42, logged CoC), raw: rig -> world at the t0 pose, no guard
  with gen.py's gen_s*.npz:  q3raw (Q3, logged CoC, seed 42, raw), seed / coc raw, and the delta forms seed_d / coc_d / pair_d =
           sent + R(yaw0) (raw - q3raw) (the guard's shift at this tick carried over to every candidate)
    python -I eval.py [--limit N] [--workers W]  -> oracle0/cands.parquet (one row per moment x candidate)"""
import argparse, glob, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; O = V + "oracle0/"
H = 48; DT = 0.1; CORRIDOR_M = 4.0
LAT = (-1.0, -0.6, -0.3, 0.3, 0.6, 1.0); BRAKE = (1.5, 3.0); KSC = (1.1, 1.25)


def yaw_q(q):
    q = np.asarray(q, float); x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def headings(xy, h0):
    """per pose: direction of the last step that moved >= 2 cm (else the previous heading; h0 at t0)"""
    d = np.diff(xy, axis=0); n = np.hypot(d[:, 0], d[:, 1]); h = np.empty(len(xy)); h[0] = h0
    for j in range(1, len(xy)):
        h[j] = np.arctan2(d[j - 1, 1], d[j - 1, 0]) if n[j - 1] > 0.02 else h[j - 1]
    return h


def end_direction(G):
    for p in G[-2::-1]:
        d = G[-1] - p; n = float(np.linalg.norm(d))
        if n >= 1.0: return d / n
    return None


def corridor_dist(Q, G, end_dir):
    """the scorer's _lateral_distance_to_gt for points Q (n, 2) (cand_outcomes.py)"""
    a = G[:-1]; ab = G[1:] - a; L2 = np.maximum((ab ** 2).sum(1), 1e-12)
    w = Q[:, None, :] - a[None]; t = np.clip((w * ab[None]).sum(-1) / L2[None], 0.0, 1.0)
    d = np.linalg.norm(w - t[..., None] * ab[None], axis=-1).min(1)
    if end_dir is not None:
        o = Q - G[-1]; lat = np.abs(o[:, 0] * end_dir[1] - o[:, 1] * end_dir[0])
        d = np.where(o @ end_dir > 0, np.minimum(d, lat), d)
    return d


def obb_overlap(c1, h1, a1, c2, h2, a2):
    """2D separating-axis test, broadcast over leading dims (cand_outcomes.py)"""
    ax = [np.stack([np.cos(h1), np.sin(h1)], -1), np.stack([-np.sin(h1), np.cos(h1)], -1),
          np.stack([np.cos(h2), np.sin(h2)], -1), np.stack([-np.sin(h2), np.cos(h2)], -1)]
    d = c2 - c1; sep = np.zeros(np.broadcast(c1[..., 0], c2[..., 0]).shape, bool)
    for u in ax:
        r1 = a1[..., 0] * np.abs((ax[0] * u).sum(-1)) + a1[..., 1] * np.abs((ax[1] * u).sum(-1))
        r2 = a2[..., 0] * np.abs((ax[2] * u).sum(-1)) + a2[..., 1] * np.abs((ax[3] * u).sum(-1))
        sep |= np.abs((d * u).sum(-1)) > r1 + r2
    return ~sep


def along(path, s):
    """points at arc lengths s along a polyline (straight on past its end)"""
    seg = np.hypot(*np.diff(path, axis=0).T); cum = np.concatenate([[0.0], np.cumsum(seg)])
    keep = np.concatenate([[True], seg > 1e-6]); path, cum = path[keep], cum[keep]
    if len(path) < 2: return np.repeat(path[:1], len(s), 0)
    pts = np.column_stack([np.interp(s, cum, path[:, 0]), np.interp(s, cum, path[:, 1])]); over = s > cum[-1]
    if over.any():
        d = path[-1] - path[-2]; d = d / max(np.hypot(*d), 1e-9); pts[over] = path[-1] + (s[over] - cum[-1])[:, None] * d
    return pts


def struct_variants(xy, h):
    """rule variants of the sent plan (65 x 2 world, headings h) -> {name: 65 x 2}"""
    seg = np.hypot(*np.diff(xy, axis=0).T); S = np.concatenate([[0.0], np.cumsum(seg)]); out = {}
    if S[16] >= 2.0:
        x = np.minimum(np.arange(65) * DT / 1.6, 1.0); ramp = 3 * x ** 2 - 2 * x ** 3; n = np.column_stack([-np.sin(h), np.cos(h)])
        for L in LAT: out[f"lat{L:+.1f}"] = xy + (L * ramp)[:, None] * n
    v = np.diff(S) / DT; v0 = v[0]
    for a in BRAKE:
        vc = np.maximum(0.0, np.minimum(v, v0 - a * DT * np.arange(1, 65))); Sc = np.concatenate([[0.0], np.cumsum(vc * DT)])
        out[f"brake{a:g}"] = np.vstack([xy[:1], along(xy, Sc[1:])])
    for k in KSC:
        ti = np.minimum(k * np.arange(65), 64.0)
        out[f"k{k:g}"] = np.column_stack([np.interp(ti, np.arange(65), xy[:, 0]), np.interp(ti, np.arange(65), xy[:, 1])])
    return out


class Road:
    """the scorer's offroad rule on one scene map; lane polygons cached"""
    def __init__(self, vmap):
        from eval.scorers.offroad import _closest_road_edge_distance_2d, _get_lane_polygon
        self.vm, self.ns, self.cache, self.edge, self.lp = vmap, SimpleNamespace(vec_map=vmap), {}, _closest_road_edge_distance_2d, _get_lane_polygon

    def off(self, xyzh, poly):
        import shapely.ops
        lanes = self.vm.get_current_lane(xyzh, max_dist=6, max_heading_error=2 * np.pi); ps = []
        for l in lanes:
            p = self.cache.get(l.id)
            if p is None: p = self.cache[l.id] = self.lp(l)
            if p.contains(poly): return False
            ps.append(p)
        if len(ps) > 1 and shapely.ops.unary_union(ps).contains(poly): return False
        return bool(self.edge(self.ns, xyzh, poly) < 1e-3)

    def off_m(self, xyzh, poly, m):
        """with a margin m: the box grown by m is not covered by the lanes and the box is within m of a same-level road edge"""
        import shapely.ops
        big = poly.buffer(m, join_style=2); lanes = self.vm.get_current_lane(xyzh, max_dist=6, max_heading_error=2 * np.pi); ps = []
        for l in lanes:
            p = self.cache.get(l.id)
            if p is None: p = self.cache[l.id] = self.lp(l)
            if p.contains(big): return False
            ps.append(p)
        if len(ps) > 1 and shapely.ops.unary_union(ps).contains(big): return False
        return bool(self.edge(self.ns, xyzh, poly) < m)


def box_poly(c, h, hl, hw):
    from shapely.geometry import Polygon
    u, n = np.array([np.cos(h), np.sin(h)]), np.array([-np.sin(h), np.cos(h)])
    return Polygon([c + hl * u + hw * n, c - hl * u + hw * n, c - hl * u - hw * n, c + hl * u - hw * n])


M_COLL, M_CORR, M_OFF = 0.5, 3.0, 0.3     # margin events (nuVAIL-style labels): ego box grown 0.5 m, corridor 3 m, road edge 0.3 m


def events(xy, z, t0, h0, W, road, full=False):
    """follow 65 world poses (xy, rig z) from t0 -> first collision (time, kind), corridor exit, offroad (s after t0, NaN = none within H),
    first event, progress; the same with margins (*_m: M_COLL / M_CORR / M_OFF; an actor already within the margin at t0 is not counted).
    Offroad is checked until the first other event unless full (the sent plan: every check to H)"""
    tt = t0 + np.arange(65, dtype=np.int64) * 100_000; h = headings(xy, h0)
    c = xy + np.column_stack([np.cos(h) * W.off[0] - np.sin(h) * W.off[1], np.sin(h) * W.off[0] + np.cos(h) * W.off[1]])
    r = dict(coll_t=np.nan, coll_kind="", corr_t=np.nan, off_t=np.nan, coll_m_t=np.nan, corr_m_t=np.nan, off_m_t=np.nan)
    first = None; first_m = None; eam = W.ea + M_COLL
    for at, ax, ay, dm in W.tracks:
        ok = (tt[1:H + 1] >= at[0]) & (tt[1:H + 1] <= at[-1])
        if not ok.any(): continue
        if at[0] <= t0 <= at[-1] and bool(obb_overlap(c[0], np.array(h[0]), W.ea, np.array([np.interp(t0, at, ax[:, 0]), np.interp(t0, at, ax[:, 1])]),
                                                     np.array(np.interp(t0, at, ay)), dm[:2] / 2)):
            continue
        q = np.column_stack([np.interp(tt[1:H + 1], at, ax[:, 0]), np.interp(tt[1:H + 1], at, ax[:, 1])]); qy = np.interp(tt[1:H + 1], at, ay)
        pre_m = at[0] <= t0 <= at[-1] and bool(obb_overlap(c[0], np.array(h[0]), eam, np.array([np.interp(t0, at, ax[:, 0]), np.interp(t0, at, ax[:, 1])]),
                                                           np.array(np.interp(t0, at, ay)), dm[:2] / 2))
        if not pre_m:
            hm = obb_overlap(c[1:H + 1], h[1:H + 1], eam, q, qy, dm[:2] / 2) & ok
            if hm.any() and (first_m is None or int(np.argmax(hm)) < first_m): first_m = int(np.argmax(hm))
        hit = obb_overlap(c[1:H + 1], h[1:H + 1], W.ea, q, qy, dm[:2] / 2) & ok
        if hit.any():
            j = int(np.argmax(hit))
            if first is None or j < first[0]:
                d = q[j] - c[j + 1]; u = np.array([np.cos(h[j + 1]), np.sin(h[j + 1])]); n = np.array([-u[1], u[0]]); dx, dy = float(d @ u), float(d @ n)
                kind = "front" if (dx > 0 and abs(dy) < W.ea[1] + dm[1] / 2) else "rear" if (dx < 0 and abs(dy) < W.ea[1] + dm[1] / 2) else "side"
                first = (j, kind)
    if first is not None: r.update(coll_t=round((first[0] + 1) * DT, 1), coll_kind=first[1])
    if first_m is not None: r["coll_m_t"] = round((first_m + 1) * DT, 1)
    cd = corridor_dist(c[1:H + 1], W.G, W.end_dir); cx = np.flatnonzero((cd >= CORRIDOR_M) & (tt[1:H + 1] <= W.gt_end))
    if len(cx): r["corr_t"] = round((cx[0] + 1) * DT, 1)
    cx = np.flatnonzero((cd >= M_CORR) & (tt[1:H + 1] <= W.gt_end))
    if len(cx): r["corr_m_t"] = round((cx[0] + 1) * DT, 1)
    stop = H if full else int(round(np.nanmin([r["coll_t"], r["corr_t"], H * DT]) / DT))
    if road is not None:
        for j in range(1, stop + 1):
            if road.off(np.array([c[j, 0], c[j, 1], z[j] + W.oz, h[j]]), box_poly(c[j], h[j], W.ea[0], W.ea[1])):
                r["off_t"] = round(j * DT, 1); break
        stop_m = H if full else int(round(np.nanmin([r["coll_m_t"], r["corr_m_t"], H * DT]) / DT))
        for j in range(1, stop_m + 1):
            if road.off_m(np.array([c[j, 0], c[j, 1], z[j] + W.oz, h[j]]), box_poly(c[j], h[j], W.ea[0], W.ea[1]), M_OFF):
                r["off_m_t"] = round(j * DT, 1); break
    ts = {"coll": r["coll_t"], "corridor": r["corr_t"], "offroad": r["off_t"]}; k0 = min(ts, key=lambda k: np.inf if np.isnan(ts[k]) else ts[k])
    r["first_t"] = ts[k0]; r["first"] = "" if np.isnan(ts[k0]) else (r["coll_kind"] if k0 == "coll" else k0)
    tm = {"coll": r["coll_m_t"], "corridor": r["corr_m_t"], "offroad": r["off_m_t"]}; k1 = min(tm, key=lambda k: np.inf if np.isnan(tm[k]) else tm[k])
    r["first_m_t"] = tm[k1]; r["first_m"] = "" if np.isnan(tm[k1]) else k1
    import shapely
    sv = shapely.line_locate_point(W.Gl, shapely.points(c[[0, 32, 48]]))
    r.update(adv32=float(sv[1] - sv[0]), adv48=float(sv[2] - sv[0]), cmax48=float(cd.max()), cmax32=float(cd[:32].max()))
    return r


def world(raw, x0, yaw0):
    """raw plan (64 x 3, t0 rig frame) -> 65 world poses xy from the t0 pose"""
    c, s = np.cos(yaw0), np.sin(yaw0); p = np.column_stack([x0[0] + c * raw[:, 0] - s * raw[:, 1], x0[1] + s * raw[:, 0] + c * raw[:, 1]])
    return np.vstack([x0[:2], p])


def scene_job(args):
    scene, M, pairs_of, gen_of = args
    try:
        from alpasim_utils.artifact import Artifact
        sys.path.insert(0, "<HOME>/jm/SFT/sft/dagger"); import rollout_io as rio
        t_l = time.time(); vmap = Artifact(source=rio.usdz_of(scene)).map; road = Road(vmap); t_l = time.time() - t_l
    except Exception as e:
        print(f"{scene}: no map ({type(e).__name__}: {str(e)[:100]}), offroad unchecked", flush=True); road = None; t_l = np.nan
    out = []
    for sess, g in M.groupby("session_uuid"):
        sl = np.load(g.slim.iloc[0])
        W = SimpleNamespace(off=sl["rig_to_aabb"][:2].astype(float), oz=float(sl["rig_to_aabb"][2]), ea=sl["ego_aabb"][:2].astype(float) / 2)
        gq = yaw_q(sl["gt_quat"]); gx = sl["gt_xyz"][:, :2].astype(float)
        G = gx + np.column_stack([np.cos(gq) * W.off[0] - np.sin(gq) * W.off[1], np.sin(gq) * W.off[0] + np.cos(gq) * W.off[1]])
        keep = np.concatenate([[True], np.hypot(*np.diff(G, axis=0).T) > 1e-6]); G = G[keep]
        import shapely
        W.G, W.end_dir, W.gt_end, W.Gl = G, end_direction(G), int(sl["gt_t"][-1]), shapely.LineString(G)
        ids = sl["act_ids"]; dims = sl["act_dims"].astype(float); ai, at, ax, ay = sl["act_idx"], sl["act_t"].astype(np.int64), sl["act_xyz"][:, :2].astype(float), sl["act_yaw"].astype(float)
        tr = []
        for j in range(len(ids)):
            m = ai == j
            if m.sum() < 2: continue
            o = np.argsort(at[m]); tr.append((at[m][o], ax[m][o], np.unwrap(ay[m][o]), dims[j]))
        W.tracks = tr
        pn = {int(t): i for i, t in enumerate(sl["plan_now"])}; et = {int(t): i for i, t in enumerate(sl["ego_t"])}
        for r in g.itertuples():
            t0 = int(r.t0_us)
            if t0 not in pn or t0 not in et: print(f"{r.key}: t0 not in the slim", flush=True); continue
            i, e = pn[t0], et[t0]; sxyz = sl["plan_xyz"][i].astype(float)
            if not np.isfinite(sxyz[:65]).all(): print(f"{r.key}: sent plan short", flush=True); continue
            sxy, sz = sxyz[:65, :2], sxyz[:65, 2]; x0 = sl["ego_xyz"][e].astype(float); yaw0 = float(yaw_q(sl["ego_quat"][e]))
            base = dict(key=r.key, pool=r.pool, kind=r.kind, dt_to_event=r.dt_to_event, session=sess, scene=scene, t0_us=t0,
                        sent_x0_err=float(np.hypot(*(sxy[0] - x0[:2]))), sent_t_ok=bool(np.all(sl["plan_t"][i][:65] == t0 + np.arange(65) * 100_000)))
            hs = headings(sxy, yaw0); C = {("sent", "sent"): sxy}
            for n, p in struct_variants(sxy, hs).items(): C[("struct", n)] = p
            P = pairs_of.get(r.key)
            if P is not None:
                for n, p in P.items(): C[("pair", n)] = world(p, x0, yaw0)
            Gn = gen_of.get(r.key)
            if Gn is not None:
                q3 = Gn["q3raw"]; C[("q3raw", "q3raw")] = world(q3, x0, yaw0)
                dq = lambda p: np.vstack([sxy[:1], sxy[1:] + world(p - q3, np.zeros(2), yaw0)[1:]])
                for n, p in Gn["seed"].items(): C[("seed", n)] = world(p, x0, yaw0); C[("seed_d", n)] = dq(p)
                for n, p in Gn["coc"].items(): C[("coc", n)] = world(p, x0, yaw0); C[("coc_d", n)] = dq(p)
                if P is not None:
                    for n, p in P.items(): C[("pair_d", n)] = dq(p)
            for (fam, n), p in C.items():
                if not np.isfinite(p).all(): continue
                ev = events(p, sz, t0, yaw0, W, road, full=(fam == "sent")); ev.update(base, family=fam, cand=n); out.append(ev)
    return out, t_l


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=None); ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default=O + "cands.parquet"); ap.add_argument("--rows", default=O + "rows_moments.parquet"); a = ap.parse_args()
    D = pd.read_parquet(a.rows)
    pairs_of = {}
    for pool in D.pool.unique():
        L = pd.read_parquet(V + f"label10_{pool}.parquet", columns=["key"]); Z = np.load(V + f"label10_{pool}.npz"); names = [str(x) for x in Z["pairs"]]
        idx = {k: i for i, k in enumerate(L.key)}; plans = Z["plans"]
        for k in D.key[D.pool == pool]:
            if k in idx: pairs_of[k] = {n: plans[idx[k], j].astype(float) for j, n in enumerate(names)}
    gen_of = {}
    for f in sorted(glob.glob(O + "gen_s*.npz") + glob.glob(O + "gen_ctrl_s*.npz")):
        z = np.load(f, allow_pickle=True); ss, cs = list(z["seeds"]), list(z["coc_seeds"])
        for i, k in enumerate(z["key"]):
            gen_of[str(k)] = {"q3raw": z["plans_seed"][i, 0].astype(float), "seed": {f"s{s}": z["plans_seed"][i, j].astype(float) for j, s in enumerate(ss) if j > 0},
                              "coc": {f"c{s}": z["plans_coc"][i, j].astype(float) for j, s in enumerate(cs)}}
    scenes = list(D.scene_id.unique())
    if a.limit: scenes = scenes[:a.limit]
    print(f"{len(D)} moments, {len(scenes)} scenes; pair plans for {len(pairs_of)}, gen plans for {len(gen_of)}", flush=True)
    jobs = [(s, D[D.scene_id == s], {k: pairs_of[k] for k in D.key[D.scene_id == s] if k in pairs_of}, {k: gen_of[k] for k in D.key[D.scene_id == s] if k in gen_of}) for s in scenes]
    rows, tl, t_s = [], [], time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for n, (o, t_l) in enumerate(ex.map(scene_job, jobs)):
            rows += o; tl.append(t_l)
            if n % 20 == 0: print(f"{n + 1}/{len(jobs)} scenes, {time.time() - t_s:.0f} s, map load median {np.nanmedian(tl):.1f} s", flush=True)
    R = pd.DataFrame(rows); R.to_parquet(a.out, index=False)
    print(f"wrote {a.out}: {len(R)} candidate rows, {R.key.nunique()} moments, {time.time() - t_s:.0f} s", flush=True)


if __name__ == "__main__":
    main()
