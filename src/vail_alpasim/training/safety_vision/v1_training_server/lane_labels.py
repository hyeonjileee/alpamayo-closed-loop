#!/usr/bin/env python3
"""Lane-relative perception labels for the vision module v1 (D380,
teammates build a rule-based guard on it). From the logged tracks (rollout_slim) + the scene's HD map (trajdata VectorMap in the usdz,
same local frame as the logs: human path 0.4-0.5 m from lane centres, checked 10-26 16:5x):
  reference line = the ego's own lane centre (map lane matched to the ego box centre and heading) chained forward 100 m / back 60 m
  through next / prev lanes (at a fork the lane closest to where the ego actually went, else to the human path); every actor is
  projected onto it -> s (along, m), l (lateral, left +), lane index round(l / lane width) in -2..2 (0 = our lane, +1 = left next lane).
Per frame time (one row; NaN / pres 0 when empty):
  ego:   map_ok, ego_v, ego_l (box centre offset from lane centre, left +), ego_psi (heading error, rad, left +), lane_w,
         d_lane_left / d_lane_right (box centre to lane edges), d_road_left / d_road_right (to the nearest road edge, cap 15 m),
         adj_left / adj_right (a same-direction lane next to ours), onc_left (an oncoming lane within 7 m on the left),
         stop_pres / stop_dist (next wait line on our lane chain, front bumper to line, <= 80 m)
  slots: F<k> / R<k> for k in -2..2 (front / rear of us in lane k; -1 = right next lane): pres, gap (bumper to bumper along the lane;
         negative = overlapping / alongside), l, spd (|v|), vs (velocity along the lane), vl (lateral velocity, left +), close (closing
         speed, + = gap shrinking), acc (along-track accel), ryaw (heading vs lane, deg), ds16 / ds32 (its s change after 1.6 / 3.2 s,
         from the log), big (length > 7 m), aid (actor id)
         front slots up to 80 m, rear up to 50 m; vehicles only (length >= 2.5 m or width >= 1.2 m)
  vru:   nearest pedestrian / cyclist (smaller boxes) with |l| < 1.5 lane widths and -5 < s < 40 m: vru_pres, vru_gap, vru_l, vru_spd
    python -I lane_labels.py dg6|dg6r [--workers 40] [--limit N]   -> <SFT_ROOT>/vf_frames/<set>/lane_labels2.parquet (+ parts_lane2/)"""
import argparse, glob, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

sys.path.insert(0, "<HOME>/jm/SFT/sft/dagger")
FR = "<SFT_ROOT>/vf_frames"; AHEAD, BEHIND = 100.0, 60.0; FMAX, RMAX = 80.0, 50.0
# v2 (10-26 19:0x): the map is laterally off the rendered scene by a per-scene constant (the human's offset from the matched lane centre:
# per-scene median |.| 0.21 m, 90th pct 0.86 m, within-scene spread 0.12 m). The reference line is shifted by that median (GT-follow
# drives, moving), so offsets are against the lane the cameras see; scenes with |median| > 1.2 m (the matched lane is not the human's)
# get lane_ok 0 (no ego-in-lane labels). BIAS = dg6/scene_lane_bias.parquet; outputs lane_labels2.parquet / parts_lane2/.
BIAS = {}
SLOTS = [f"{d}{k}" for k in (-2, -1, 0, 1, 2) for d in ("F", "R")]
SF = ["pres", "gap", "l", "spd", "vs", "vl", "close", "acc", "ryaw", "ds16", "ds32", "big", "aid"]


def yaw_of(q):
    q = np.asarray(q, float)
    return np.arctan2(2 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]), 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2))


class Ref:
    """densified reference polyline (1 m) with s, heading and lane width"""
    def __init__(self, xy, w):
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
        keep = np.r_[True, np.diff(d) > 1e-3]; xy, w, d = xy[keep], w[keep], d[keep]
        n = max(int(d[-1]) + 1, 2); s = np.linspace(0, d[-1], n)
        self.xy = np.stack([np.interp(s, d, xy[:, 0]), np.interp(s, d, xy[:, 1])], 1); self.w = np.interp(s, d, w); self.s = s
        t = np.gradient(self.xy, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9); self.t = t
        self.h = np.arctan2(t[:, 1], t[:, 0])

    def project(self, p):
        """p (n, 2) -> s, l, segment index (nearest densified segment)"""
        a, b = self.xy[:-1], self.xy[1:]; ab = b - a; L2 = np.maximum((ab ** 2).sum(1), 1e-9)
        ap = p[:, None, :] - a[None]; u = np.clip((ap * ab[None]).sum(2) / L2[None], 0, 1)
        q = a[None] + u[..., None] * ab[None]; dd = ((p[:, None, :] - q) ** 2).sum(2); i = dd.argmin(1)
        uu = u[np.arange(len(p)), i]; s = self.s[i] + uu * (self.s[i + 1] - self.s[i])
        cr = ab[i, 0] * ap[np.arange(len(p)), i, 1] - ab[i, 1] * ap[np.arange(len(p)), i, 0]
        l = np.sign(cr) * np.sqrt(dd[np.arange(len(p)), i])
        return s, l, i


class MapCtx:
    def __init__(self, scene):
        import rollout_io as rio
        from alpasim_utils.artifact import Artifact
        self.m = Artifact(source=rio.usdz_of(scene)).map; self.wcache = {}
        self.lanes = {l.id: l for l in self.m.lanes}

    def width(self, lane):
        if lane.id not in self.wcache:
            c = lane.center.points[:, :2]; w = np.full(len(c), 3.5)
            if lane.left_edge is not None and lane.right_edge is not None and len(lane.left_edge.points) and len(lane.right_edge.points):
                le, re_ = lane.left_edge.points[:, :2], lane.right_edge.points[:, :2]
                dl = np.min(np.hypot(*(c[:, None] - le[None]).transpose(2, 0, 1)), 1); dr = np.min(np.hypot(*(c[:, None] - re_[None]).transpose(2, 0, 1)), 1)
                w = np.clip(dl + dr, 2.2, 6.0)
            self.wcache[lane.id] = w
        return self.wcache[lane.id]

    def ids(self, xs):
        return [x for x in (xs or []) if x not in ("-1", "", None) and x in self.lanes]

    def chain(self, lane, guide_fwd, guide_bwd, i0):
        """lane centre points chained forward AHEAD m and backward BEHIND m from point index i0"""
        c = lane.center.points[:, :2]; w = self.width(lane)
        fx, fw = [c[i0:]], [w[i0:]]; length = np.hypot(*np.diff(c[i0:], axis=0).T).sum(); cur = lane; seen = {lane.id}
        while length < AHEAD:
            nx = [self.lanes[i] for i in self.ids(cur.next_lanes) if i not in seen]
            if not nx:
                break
            cur = min(nx, key=lambda L: self._gd(L, guide_fwd, head=True)); seen.add(cur.id)
            cc = cur.center.points[:, :2]; fx.append(cc); fw.append(self.width(cur)); length += np.hypot(*np.diff(cc, axis=0).T).sum()
        bx, bw = [c[: i0 + 1]], [w[: i0 + 1]]; length = np.hypot(*np.diff(c[: i0 + 1], axis=0).T).sum(); cur = lane
        while length < BEHIND:
            pv = [self.lanes[i] for i in self.ids(cur.prev_lanes) if i not in seen]
            if not pv:
                break
            cur = min(pv, key=lambda L: self._gd(L, guide_bwd, head=False)); seen.add(cur.id)
            cc = cur.center.points[:, :2]; bx.insert(0, cc); bw.insert(0, self.width(cur)); length += np.hypot(*np.diff(cc, axis=0).T).sum()
        xy = np.concatenate(bx[:-1] + [bx[-1][:-1]] + fx) if len(bx[-1]) > 1 else np.concatenate(bx[:-1] + fx)
        ww = np.concatenate(bw[:-1] + [bw[-1][:-1]] + fw) if len(bw[-1]) > 1 else np.concatenate(bw[:-1] + fw)
        return xy, ww, seen

    @staticmethod
    def _gd(L, guide, head):
        if guide is None or len(guide) == 0:
            return 0.0
        c = L.center.points[:, :2]; c = c[: max(3, len(c) // 2)] if head else c[-max(3, len(c) // 2):]
        return float(np.min(np.hypot(*(c[:, None] - guide[None]).transpose(2, 0, 1)), 1).mean())


def tracks(z):
    T = []
    for j in range(len(z["act_ids"])):
        k = z["act_idx"] == j; at = z["act_t"][k].astype(np.int64)
        if len(at) < 2:
            continue
        o = np.argsort(at); T.append((str(z["act_ids"][j]), at[o], z["act_xyz"][k][o][:, :2].astype(float), np.unwrap(z["act_yaw"][k][o].astype(float)), z["act_dims"][j].astype(float)))
    return T


def at_time(tr, t):
    aid, at, ax, ay, dm = tr
    x = np.array([np.interp(t, at, ax[:, 0]), np.interp(t, at, ax[:, 1])]); h = float(np.interp(t, at, ay))
    t0, t1 = max(t - 100_000, at[0]), min(t + 100_000, at[-1]); t1 = max(t1, t0 + 1)
    v = (np.array([np.interp(t1, at, ax[:, 0]), np.interp(t1, at, ax[:, 1])]) - np.array([np.interp(t0, at, ax[:, 0]), np.interp(t0, at, ax[:, 1])])) / ((t1 - t0) / 1e6)
    return x, h, v


def speed_at(tr, t):
    return float(np.hypot(*at_time(tr, t)[2]))


def drive_labels(args):
    sess, slim, times, scene, mctx_cache = args
    hb, bad = BIAS.get(scene, (0.0, False))
    z = np.load(slim); ts = np.asarray(sorted(times), np.int64)
    mc = mctx_cache
    et = z["ego_t"].astype(np.int64); ex = z["ego_xyz"].astype(float); ey = np.unwrap(yaw_of(z["ego_quat"]))
    off = z["rig_to_aabb"][:2].astype(float) if len(z["rig_to_aabb"]) else np.zeros(2); Le, We = float(z["ego_aabb"][0]), float(z["ego_aabb"][1])
    gx = z["gt_xyz"][:, :2].astype(float); TR = tracks(z); rows = []
    for t in ts:
        r = {"session": sess, "t": int(t)}
        x = np.array([np.interp(t, et, ex[:, 0]), np.interp(t, et, ex[:, 1])]); z0 = float(np.interp(t, et, ex[:, 2])); a = float(np.interp(t, et, ey))
        h = np.array([np.cos(a), np.sin(a)]); c = x + np.array([h[0] * off[0] - h[1] * off[1], h[1] * off[0] + h[0] * off[1]])
        t0, t1 = max(t - 200_000, et[0]), max(min(t + 200_000, et[-1]), max(t - 200_000, et[0]) + 1)
        ve = (np.array([np.interp(t1, et, ex[:, 0]), np.interp(t1, et, ex[:, 1])]) - np.array([np.interp(t0, et, ex[:, 0]), np.interp(t0, et, ex[:, 1])])) / ((t1 - t0) / 1e6)
        r["ego_v"] = float(np.hypot(*ve))
        lanes = mc.m.get_current_lane(np.array([c[0], c[1], z0, a]), max_dist=3.0, max_heading_error=np.pi / 4) if mc else []
        ref = None
        if lanes:
            best = None
            for L in lanes:
                cp = L.center.points[:, :2]; dd = np.hypot(*(cp - c).T); i0 = int(dd.argmin())
                if best is None or dd[i0] < best[0]:
                    best = (dd[i0], L, i0)
            _, L, i0 = best
            fut = ex[(et > t) & (et < t + 15_000_000)][:, :2]; past = ex[(et < t) & (et > t - 10_000_000)][:, :2]
            if len(fut) < 2 or np.hypot(*(fut[-1] - fut[0])) < 5:          # ego barely moves: guide with the human path
                k = int(np.hypot(*(gx - c).T).argmin()); fut = gx[k:k + 150]; past = gx[max(k - 100, 0):k + 1]
            xy, ww, chain_ids = mc.chain(L, fut, past, i0)
            if len(xy) >= 2:
                tg0 = np.gradient(xy, axis=0); tg0 /= np.maximum(np.linalg.norm(tg0, axis=1, keepdims=True), 1e-9)
                ref = Ref(xy + hb * np.stack([-tg0[:, 1], tg0[:, 0]], 1), ww); r["map_ok"] = 1.0
        if ref is None:                                                   # unmapped: straight line along the heading, 3.5 m lanes
            sline = np.linspace(-BEHIND, AHEAD, int(AHEAD + BEHIND) + 1); ref = Ref(c + sline[:, None] * h[None], np.full(len(sline), 3.5))
            r["map_ok"] = 0.0; chain_ids = set()
        (se,), (le,), (ie,) = ref.project(c[None]); w = float(ref.w[ie]); psi = float(np.angle(np.exp(1j * (a - ref.h[ie]))))
        r.update(ego_l=float(le), ego_psi=psi, lane_w=w, d_lane_left=w / 2 - float(le), d_lane_right=w / 2 + float(le))
        tg, nm = ref.t[ie], np.array([-ref.t[ie][1], ref.t[ie][0]]); ves, vel_ = float(ve @ tg), float(ve @ nm)
        # road edges, adjacent / oncoming lanes, wait line (map only)
        r.update(d_road_left=15.0, d_road_right=15.0, adj_left=np.nan, adj_right=np.nan, onc_left=np.nan, stop_pres=0.0, stop_dist=np.nan)
        if r["map_ok"]:
            for E in mc.m.get_road_edges_within(np.array([c[0], c[1], z0]), 25.0):
                p = E.polyline.points[:, :2]
                if len(p) >= 2:
                    pd_ = np.linspace(0, 1, 1)
                    dpts = np.concatenate([p[i] + np.linspace(0, 1, max(2, int(np.hypot(*(p[i + 1] - p[i])) / 0.5) + 1))[:, None] * (p[i + 1] - p[i]) for i in range(len(p) - 1)])
                    rel = dpts - c; lon = rel @ h; lat = rel @ np.array([-h[1], h[0]]); m_ = np.abs(lon) < 3.0
                    if m_.any():
                        lp, ln = lat[m_ & (lat > 0)], lat[m_ & (lat < 0)]
                        if len(lp):
                            r["d_road_left"] = min(r["d_road_left"], float(lp.min()))
                        if len(ln):
                            r["d_road_right"] = min(r["d_road_right"], float(-ln.max()))
            own = mc.lanes.get(best[1].id)
            adjL, adjR, onc = len(mc.ids(own.adj_lanes_left)) > 0, len(mc.ids(own.adj_lanes_right)) > 0, False
            for L2 in mc.m.get_lanes_within(np.array([c[0], c[1], z0]), 8.0):
                if L2.id == own.id:
                    continue
                cp = L2.center.points; d2 = np.hypot(*(cp[:, :2] - c).T); i2 = int(d2.argmin()); rel = cp[i2, :2] - c
                lat = float(rel @ np.array([-h[1], h[0]])); lon = float(rel @ h); dh = abs(float(np.angle(np.exp(1j * (cp[i2, 3] - a)))))
                if abs(lon) > 6:
                    continue
                if dh < np.pi / 6 and w / 2 + 0.5 < abs(lat) < 1.5 * w + 1.0:
                    adjL |= lat > 0; adjR |= lat < 0
                if dh > 5 * np.pi / 6 and 1.0 < lat < 7.0:
                    onc = True
            r.update(adj_left=float(adjL), adj_right=float(adjR), onc_left=float(onc))
            r["d_road_left"] = min(15.0, max(0.0, r["d_road_left"] + hb)) if r["d_road_left"] < 15.0 else 15.0     # edges move with the map shift
            r["d_road_right"] = min(15.0, max(0.0, r["d_road_right"] - hb)) if r["d_road_right"] < 15.0 else 15.0
            best_s = None
            for lid in chain_ids:
                for WL in mc.m.get_wait_lines(lid) if mc.lanes[lid].wait_line_ids else []:
                    mid = WL.polyline.points[:, :2].mean(0); (sw,), (lw,), _ = ref.project(mid[None])
                    dist = sw - se - Le / 2
                    if abs(lw) < 0.75 * w + 2.0 and -2.0 < dist < 80.0 and (best_s is None or dist < best_s):
                        best_s = dist
            if best_s is not None:
                r.update(stop_pres=1.0, stop_dist=float(best_s))
        # actors
        cand = {sl: None for sl in SLOTS}; vru = None
        for tr in TR:
            aid, at, ax, ay, dm = tr
            if t < at[0] or t > at[-1]:
                continue
            p, ha, va = at_time(tr, t); (sa,), (la,), (ia,) = ref.project(p[None]); ds = sa - se
            wa = float(ref.w[ia]); ry = float(np.angle(np.exp(1j * (ha - ref.h[ia]))))
            La, Wa = float(dm[0]), float(dm[1]); vru_like = La < 2.5 and Wa < 1.2
            if vru_like:
                gap = abs(ds) - Le / 2 - 0.5 * (La * abs(np.cos(ry)) + Wa * abs(np.sin(ry)))
                if abs(la) < 1.5 * wa and -5 < ds < 40 and (vru is None or gap < vru[0]):
                    vru = (gap, la, float(np.hypot(*va)))
                continue
            if abs(la) > 2.5 * wa or not (-RMAX - 10 < ds < FMAX + 10):
                continue
            k = int(np.clip(np.round(la / wa), -2, 2)); d = "F" if ds >= 0 else "R"
            gap = abs(ds) - Le / 2 - 0.5 * (La * abs(np.cos(ry)) + Wa * abs(np.sin(ry)))
            if gap > (FMAX if d == "F" else RMAX):
                continue
            sl = f"{d}{k}"
            if cand[sl] is None or gap < cand[sl][0]:
                cand[sl] = (gap, tr, p, ha, va, sa, la, ia, ry)
        for sl in SLOTS:
            if cand[sl] is None:
                r[f"{sl}_pres"] = 0.0; continue
            gap, tr, p, ha, va, sa, la, ia, ry = cand[sl]; tg2 = ref.t[ia]; nm2 = np.array([-tg2[1], tg2[0]])
            vs, vl = float(va @ tg2), float(va @ nm2)
            close = (ves - vs) if sl[0] == "F" else (vs - ves)
            sp0, sp1 = speed_at(tr, max(t - 400_000, tr[1][0])), speed_at(tr, min(t + 400_000, tr[1][-1]))
            dtacc = (min(t + 400_000, tr[1][-1]) - max(t - 400_000, tr[1][0])) / 1e6
            acc = (sp1 - sp0) / dtacc if dtacc > 0.3 else np.nan
            fut = []
            for dt in (1_600_000, 3_200_000):
                if t + dt <= tr[1][-1]:
                    pf = at_time(tr, t + dt)[0]; (sf,), _, _ = ref.project(pf[None]); fut.append(float(sf - sa))
                else:
                    fut.append(np.nan)
            r.update({f"{sl}_pres": 1.0, f"{sl}_gap": float(gap), f"{sl}_l": float(la), f"{sl}_spd": float(np.hypot(*va)), f"{sl}_vs": vs, f"{sl}_vl": vl,
                      f"{sl}_close": float(close), f"{sl}_acc": float(acc), f"{sl}_ryaw": float(np.degrees(ry)), f"{sl}_ds16": fut[0], f"{sl}_ds32": fut[1],
                      f"{sl}_big": float(tr[4][0] > 7.0), f"{sl}_aid": tr[0]})
        r["lane_ok"] = float(r["map_ok"] == 1.0 and not bad); r["lane_bias"] = hb
        r.update(vru_pres=float(vru is not None), vru_gap=vru[0] if vru else np.nan, vru_l=vru[1] if vru else np.nan, vru_spd=vru[2] if vru else np.nan)
        rows.append(r)
    return pd.DataFrame(rows)


def scene_job(args):
    scene, jobs, out, bias = args
    BIAS.update(bias)
    try:
        mc = MapCtx(scene)
    except Exception as e:
        print(f"map failed {scene}: {e}", flush=True); mc = None
    n = 0
    for sess, slim, times in jobs:
        f = f"{out}/{sess}.parquet"
        if os.path.exists(f):
            continue
        try:
            drive_labels((sess, slim, times, scene, mc)).to_parquet(f, index=False); n += 1
        except Exception as e:
            print(f"label failed {sess}: {type(e).__name__}: {str(e)[:150]}", flush=True)
    return scene, n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("set"); ap.add_argument("--workers", type=int, default=40); ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    base = f"{FR}/{a.set}"; out = f"{base}/parts_lane2"; os.makedirs(out, exist_ok=True)
    Bt = pd.read_parquet(f"{FR}/dg6/scene_lane_bias.parquet"); bias = {r.scene: (float(r.bias_used), abs(r.bias) > 1.2) for r in Bt.itertuples()}
    T = pd.read_parquet(f"{base}/truth.parquet") if a.set == "dg6" else pd.concat([pd.read_parquet(f) for f in glob.glob(f"{base}/parts/*.truth.parquet")])
    T["session"] = T.session.astype(str)
    if a.set == "dg6":
        Dv = pd.read_parquet(f"{base}/drives.parquet")[["session", "scene"]]
    else:
        S = pd.read_parquet(f"{base}/samples.parquet"); S = S[S.note == "ok"]; Dv = S.rename(columns={"sid": "session"})[["session", "scene"]]
    sc = dict(zip(Dv.session, Dv.scene)); by = {}
    for s, g in T.groupby("session"):
        if s in sc and os.path.exists(f"{base}/slim/{s}.npz"):
            by.setdefault(sc[s], []).append((s, f"{base}/slim/{s}.npz", g.t.to_numpy()))
    jobs = sorted(by.items())[: a.limit]; t0 = time.time()
    print(f"{a.set}: {sum(len(j) for _, j in jobs)} drives in {len(jobs)} scenes", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (scene, n) in enumerate(ex.map(scene_job, [(s, j, out, {s: bias[s]} if s in bias else {}) for s, j in jobs], chunksize=1)):
            if (i + 1) % 100 == 0:
                print(f"{time.strftime('%H:%M')} {i + 1}/{len(jobs)} scenes, {(time.time() - t0) / 60:.1f} min", flush=True)
    parts = sorted(glob.glob(f"{out}/*.parquet"))
    L = pd.concat([pd.read_parquet(f) for f in parts], ignore_index=True); L.to_parquet(f"{base}/lane_labels2.parquet", index=False)
    print(f"wrote {base}/lane_labels2.parquet: {len(L)} rows, {L.session.nunique()} drives; map_ok {L.map_ok.mean():.3f}, lane_ok {L.lane_ok.mean():.3f}", flush=True)
    print("LANE_LABELS_DONE", flush=True)


if __name__ == "__main__":
    main()
