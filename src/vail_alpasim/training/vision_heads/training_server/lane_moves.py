#!/usr/bin/env python3
"""D329 sideways movement on the lane map (the drive's own trajdata vector map, as dagger/nav_conflict.py): per decision, for the
default plan (the sent plan, car now -> its 3.2 s pose) and for the human on the same stretch of road (the human path from the car's
station to the station of that 3.2 s pose):
  lane of each end (get_current_lane, 2.5 m, 45 deg), relation of the end lane to the start lane: same / successor (next_lanes within
  3 hops) = same corridor, movement = change of the signed offset from the lane centre; a left / right neighbour of the start lane or of
  one of those successors = lane change (movement = that change plus the lane-to-lane step); anything else (junction areas, off the map)
  = unknown (NaN).
    python -I lane_moves.py --rows R --roots ROOT [ROOT ...] --out OUT.parquet [--workers 8]"""
import argparse, glob, math, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, "<HOME>/jm/SFT/sft/dagger")
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
sys.path.insert(0, V)
import hazard_data as HD  # noqa: E402


def signed_offset(xy, line):
    a, b = line[:-1], line[1:]; d = b - a; L2 = np.maximum((d ** 2).sum(1), 1e-12)
    t = np.clip(((xy - a) * d).sum(1) / L2, 0, 1); f = a + d * t[:, None]; dist = np.hypot(*(xy - f).T); i = int(np.argmin(dist))
    cr = d[i, 0] * (xy[1] - a[i, 1]) - d[i, 1] * (xy[0] - a[i, 0])
    return float(dist[i] if cr >= 0 else -dist[i])


def lane_at(vm, x, y, z, h):
    lanes = vm.get_current_lane(np.array([x, y, z, h]), max_dist=2.5, max_heading_error=math.radians(45))
    return lanes[0] if lanes else None


def movement(vm, L, p0, h0, p1, h1, z):
    """signed sideways movement from p0 to p1 relative to the lanes (left +), and the relation"""
    a = lane_at(vm, p0[0], p0[1], z, h0); b = lane_at(vm, p1[0], p1[1], z, h1)
    if a is None or b is None: return np.nan, "unknown"
    da = signed_offset(np.asarray(p0, float), a.center.xy); db = signed_offset(np.asarray(p1, float), b.center.xy)
    chain, frontier = {a.id}, {a.id}
    for _ in range(3):
        frontier = {n for f in frontier if f in L for n in L[f].next_lanes} - chain; chain |= frontier
    if b.id in chain: return db - da, "same"
    for c in chain:
        if c not in L: continue
        if b.id in set(L[c].adj_lanes_left): return db - da + 3.5, "left"
        if b.id in set(L[c].adj_lanes_right): return db - da - 3.5, "right"
    return np.nan, "unknown"


def drive(args):
    sess, rows, rdir = args
    try:
        import rollout_io as rio, planner as PL
        from trajdata.maps.vec_map_elements import MapElementType
        asl = f"{rdir}/rollout.asl"; run_dir = rdir.split("/rollouts/")[0]
        R = rio.load_rollout(asl, run_dir); T = PL.Teacher(R); vm = T.vmap; L = vm.elements[MapElementType.ROAD_LANE]
        z = np.load(f"{rows.pack.iloc[0]}/scene.npz"); sl = np.load(f"{rdir}/rollout_slim.npz")
        yaw = HD.yaw_of(z["ego_quat"].astype(float)); et = z["ego_t"].astype(np.int64); exyz = z["ego_xyz"].astype(float)
        sent = {int(n): sl["plan_xyz"][i, :, :2] for i, n in enumerate(sl["plan_now"])}
        P, s, u = HD.path_frame(sl["gt_xyz"][:, :2].astype(float))
        hp = lambda st_: np.array([np.interp(st_, s, P[:, 0]), np.interp(st_, s, P[:, 1])])
        hh = lambda st_: float(np.arctan2(*u[int(np.clip(np.searchsorted(s, st_) - 1, 0, len(u) - 1))][::-1]))
        out = []
        for r in rows.itertuples():
            t = int(r.t0_us)
            if t not in sent: continue
            j = int(np.argmin(np.abs(et - t))); x, y, zz, h = exyz[j, 0], exyz[j, 1], exyz[j, 2], float(yaw[j])
            base = sent[t][:65].astype(float)
            if not np.isfinite(base).all(): continue
            d32 = base[33] - base[31]; h32 = math.atan2(d32[1], d32[0]) if np.hypot(*d32) > 0.05 else h
            md, rd_ = movement(vm, L, (x, y), h, base[32], h32, zz)
            st0 = HD.project(np.array([x, y]), P, s, u)[0]; sb = HD.project(base[32], P, s, u)[0]
            mh, rh = movement(vm, L, hp(st0), hh(st0), hp(sb), hh(sb), zz)
            out.append({"key": r.key, "lane_move_default": md, "lane_rel_default": rd_, "lane_move_human": mh, "lane_rel_human": rh})
        gd = [abs(signed_offset(p, a.center.xy)) for p in P[::20] for a in [lane_at(vm, p[0], p[1], float(exyz[0, 2]), 0.0)] if a is not None][:0]
        return out
    except Exception as e:
        print(f"skip {sess}: {type(e).__name__}: {str(e)[:150]}", flush=True); return []


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rows", required=True); ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    R = pd.read_parquet(a.rows); rd = {}
    for r in a.roots:
        for d in glob.glob(f"{r}/c*/rollouts/*/*/rollout_slim.npz"):
            if os.path.exists(os.path.join(os.path.dirname(d), "rollout.asl")): rd[os.path.basename(os.path.dirname(d))] = os.path.dirname(d)
    jobs = [(sess, R.iloc[idx].sort_values("t0_us"), rd[sess]) for sess, idx in R.groupby("session_uuid").indices.items() if sess in rd]
    if a.limit: jobs = jobs[:a.limit]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for o in ex.map(drive, jobs, chunksize=1): rows += o
    D = pd.DataFrame(rows); D.to_parquet(a.out, index=False)
    print(f"{len(jobs)} drives, {len(D)} decisions; relation default {D.lane_rel_default.value_counts().to_dict()}, human {D.lane_rel_human.value_counts().to_dict()}", flush=True)


if __name__ == "__main__":
    main()
