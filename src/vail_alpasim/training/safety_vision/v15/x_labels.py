#!/usr/bin/env python3
"""Vision v1.5 stage 2: the extra training targets of the x query (vm_spec.X_FIELDS) for every end time of the
vm4 index (225,387 ends: dg6 / dg6r train, val_in, h3, b2hold; 0 val182 scenes), appended to the vm4 targets -> vm5 index.
  x_road_left / x_road_right  road-edge distance from the ego box centre as lane_labels.py (smallest lateral offset of a map road-edge
            point within |lon| < 3 m, + the scene lane bias, cap 15 m, NaN where lane_ok 0) but only edge segments within 30 deg of our
            heading and within 2.5 m of our height. The v1 label also took crossing / corner edges and edges of another level (bridges,
            ramps): 51 % of the H3 rows whose left label is < 2 m with a v1.4 error > 2 m came from those (edge_label_diag.py).
  x_cross_pres / x_cross_gap  a vehicle 0-40 m ahead along our heading, |lateral| < 20 m, heading 50-130 deg off ours, moving > 1 m/s
            toward our path or already inside |lat| < 2.5 m (label_val182.crossing, the same rule as the val182 truth); gap = its distance
            ahead (m), NaN when none
  x_F0_close / x_R0_close     = the v1 F0_close / R0_close labels (trained again in the x query with closing rows weighted, vm_model.loss_fn)
  x_F0_ttc2 / x_R0_ttc2       1 if the slot is occupied, closing > 0.3 m/s and gap / closing < 2 s, else 0 (NaN when the slot label is unknown)
    nice -n 19 python -I x_labels.py [--workers 10] [--limit N]  -> <SFT_ROOT>/vf_frames/vm5/ (targets.npy = vm4 144 columns + 8; hard links)"""
import argparse, glob, json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, "<SFT_ROOT>/analysis/perc"); sys.path.insert(0, "<SFT_ROOT>/analysis/perc/vm_v15")
import lane_labels as LL  # noqa: E402
import vm_spec as SP  # noqa: E402

FR = "<SFT_ROOT>/vf_frames"; SRC = f"{FR}/vm4"; OUT = f"{FR}/vm5"; PARTS = f"{OUT}/parts"
COS30 = math.cos(math.radians(30.0))


def edge_points(mc):
    """every road edge densified to 0.5 m: points (M, 2), height (M,), unit segment direction (M, 2)"""
    Q, Z, U = [], [], []
    for E in mc.m.road_edges if hasattr(mc.m, "road_edges") else []:
        P = E.polyline.points; p = P[:, :2].astype(float); zz = P[:, 2].astype(float) if P.shape[1] > 2 else np.zeros(len(P))
        for i in range(len(p) - 1):
            seg = p[i + 1] - p[i]; L = float(np.hypot(*seg))
            if L < 1e-6: continue
            n = max(2, int(L / 0.5) + 1); u = np.linspace(0, 1, n)[:, None]
            Q.append(p[i] + u * seg); Z.append(zz[i] + u[:, 0] * (zz[i + 1] - zz[i])); U.append(np.repeat((seg / L)[None], n, 0))
    if not Q: return np.zeros((0, 2)), np.zeros(0), np.zeros((0, 2))
    return np.concatenate(Q), np.concatenate(Z), np.concatenate(U)


def crossing_vec(z, ts):
    """label_val182.crossing, vectorised over the times of one drive"""
    et = z["ego_t"].astype(np.int64); ex = z["ego_xyz"][:, :2].astype(float); ey = np.unwrap(LL.yaw_of(z["ego_quat"]))
    x = np.stack([np.interp(ts, et, ex[:, 0]), np.interp(ts, et, ex[:, 1])], 1); a = np.interp(ts, et, ey); c, s = np.cos(a), np.sin(a)
    best = np.full(len(ts), np.inf)
    for aid, at, ax, ay, dm in LL.tracks(z):
        if dm[0] < 2.5 and dm[1] < 1.2: continue                                   # vehicles only
        alive = (ts >= at[0] - 100_000) & (ts <= at[-1] + 100_000)
        if not alive.any(): continue
        px, py = np.interp(ts, at, ax[:, 0]), np.interp(ts, at, ax[:, 1]); h = np.interp(ts, at, ay)
        t0 = np.maximum(ts - 100_000, at[0]); t1 = np.maximum(np.minimum(ts + 100_000, at[-1]), t0 + 1); dt = (t1 - t0) / 1e6
        vx = (np.interp(t1, at, ax[:, 0]) - np.interp(t0, at, ax[:, 0])) / dt; vy = (np.interp(t1, at, ax[:, 1]) - np.interp(t0, at, ax[:, 1])) / dt
        dx, dy = px - x[:, 0], py - x[:, 1]; fx, fy = c * dx + s * dy, -s * dx + c * dy
        rel = np.abs((np.degrees(h - a) + 180) % 360 - 180); v = np.hypot(vx, vy); vl = -s * vx + c * vy
        ok = alive & (fx > 0) & (fx < 40) & (np.abs(fy) < 20) & (rel >= 50) & (rel <= 130) & ((np.abs(fy) < 2.5) | ((v > 1.0) & (fy * vl < 0)))
        best = np.where(ok, np.minimum(best, fx), best)
    return best


def drive(args):
    sess, set_, slim, ts, hb, Q, QZ, U = args
    z = np.load(slim); ts = np.asarray(ts, np.int64)
    et = z["ego_t"].astype(np.int64); ex = z["ego_xyz"].astype(float); ey = np.unwrap(LL.yaw_of(z["ego_quat"]))
    off = z["rig_to_aabb"][:2].astype(float) if len(z["rig_to_aabb"]) else np.zeros(2)
    out = {"left": np.full(len(ts), np.nan), "right": np.full(len(ts), np.nan), "raw_left": np.full(len(ts), np.nan), "raw_right": np.full(len(ts), np.nan)}
    if len(Q):
        for i, t in enumerate(ts):
            x = np.array([np.interp(t, et, ex[:, 0]), np.interp(t, et, ex[:, 1])]); z0 = float(np.interp(t, et, ex[:, 2])); a = float(np.interp(t, et, ey))
            h = np.array([math.cos(a), math.sin(a)]); nrm = np.array([-h[1], h[0]]); c = x + np.array([h[0] * off[0] - h[1] * off[1], h[1] * off[0] + h[0] * off[1]])
            near = np.abs(Q[:, 0] - c[0]) + np.abs(Q[:, 1] - c[1]) < 25
            if not near.any():
                for k in out: out[k][i] = 15.0
                continue
            rel = Q[near] - c; lon = rel @ h; lat = rel @ nrm; m = np.abs(lon) < 3.0
            good = m & (np.abs(U[near] @ h) >= COS30) & (np.abs(QZ[near] - z0) <= 2.5)
            for side, sg in (("left", lat > 0), ("right", lat < 0)):
                v = np.abs(lat[good & sg]); w = np.abs(lat[m & sg])
                out[side][i] = min(15.0, float(v.min())) if len(v) else 15.0
                out["raw_" + side][i] = min(15.0, float(w.min())) if len(w) else 15.0
        # the scene lane bias, as lane_labels (edges move with the map shift)
        for side, sgn in (("left", 1.0), ("right", -1.0)):
            for k in (side, "raw_" + side):
                v = out[k]; out[k] = np.where(v < 15.0, np.clip(v + sgn * hb, 0.0, 15.0), 15.0)
    cg = crossing_vec(z, ts)
    return pd.DataFrame({"set": set_, "session": sess, "t": ts, "x_road_left": out["left"], "x_road_right": out["right"],
                         "raw_road_left": out["raw_left"], "raw_road_right": out["raw_right"], "x_cross_gap": np.where(np.isfinite(cg), cg, np.nan),
                         "x_cross_pres": np.isfinite(cg).astype(float)})


def scene_job(args):
    scene, items, hb = args
    f = f"{PARTS}/{scene}.parquet"
    if os.path.exists(f): return scene, 0
    try:
        mc = LL.MapCtx(scene); Q, QZ, U = edge_points(mc)
    except Exception as e:
        print(f"map failed {scene}: {type(e).__name__}: {str(e)[:120]}", flush=True); Q, QZ, U = np.zeros((0, 2)), np.zeros(0), np.zeros((0, 2))
    parts = []
    for set_, sess, ts in items:
        slim = f"{FR}/{set_}/slim/{sess}.npz"
        if not os.path.exists(slim): continue
        try: parts.append(drive((sess, set_, slim, ts, hb, Q, QZ, U)))
        except Exception as e: print(f"drive failed {sess}: {type(e).__name__}: {str(e)[:120]}", flush=True)
    if parts: pd.concat(parts, ignore_index=True).to_parquet(f, index=False)
    return scene, len(parts)


def build(E, Y):
    """vm4 targets + the 8 x columns in SP.X_FIELDS order -> vm5"""
    F = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{PARTS}/*.parquet")], ignore_index=True)
    M = E[["set", "session", "t", "row"]].merge(F, on=["set", "session", "t"], how="left", validate="one_to_one").sort_values("row")
    nm = {n: j for j, n in enumerate(json.load(open(f"{SRC}/meta.json"))["targets"])}
    ok = np.isfinite(Y[:, nm["d_road_left"]])                                    # lane_ok rows (v1 masks the edge targets elsewhere)
    X = {"x_road_left": np.where(ok, M.x_road_left, np.nan), "x_road_right": np.where(ok, M.x_road_right, np.nan),
         "x_cross_pres": M.x_cross_pres.to_numpy(float), "x_cross_gap": M.x_cross_gap.to_numpy(float)}
    for s in ("F0", "R0"):
        pres, gap, cl = Y[:, nm[f"{s}_pres"]], Y[:, nm[f"{s}_gap"]], Y[:, nm[f"{s}_close"]]
        X[f"x_{s}_close"] = cl
        ttc2 = np.where(pres == 1, ((cl > 0.3) & (gap / np.maximum(cl, 1e-3) < 2.0)).astype(float), np.where(pres == 0, 0.0, np.nan))
        X[f"x_{s}_ttc2"] = np.where(np.isfinite(pres), ttc2, np.nan)
    L = np.stack([np.asarray(X[n], np.float32) for n, _, _ in SP.X_FIELDS], 1)
    np.save(f"{OUT}/targets.npy", np.concatenate([Y, L], 1).astype(np.float32))
    for f in ("ends.parquet", "clips.parquet", "egomo.npy"):
        if not os.path.exists(f"{OUT}/{f}"): os.link(f"{SRC}/{f}", f"{OUT}/{f}")
    meta = json.load(open(f"{SRC}/meta.json")); meta["targets"] = meta["targets"] + [n for n, _, _ in SP.X_FIELDS]; meta["x_fields_from"] = "x_labels.py (vm_v15)"
    json.dump(meta, open(f"{OUT}/meta.json", "w"), indent=1)
    raw_ok = np.isfinite(M.raw_road_left.to_numpy()) & ok
    agree = np.abs(M.raw_road_left.to_numpy()[raw_ok] - Y[raw_ok, nm["d_road_left"]]) < 0.3
    print(f"recomputed v1 left-edge label agrees within 0.3 m on {agree.mean():.1%} of {raw_ok.sum()} rows", flush=True)
    sp = E.sort_values("row").split.to_numpy()
    for s in ("train", "val_in", "h3", "b2hold"):
        m = sp == s
        print(f"{s}: " + ", ".join(f"{n} known {np.isfinite(L[m, j]).mean():.0%}" + (f" (mean {np.nanmean(L[m, j]):.2%})" if k == "bce" else f" (median {np.nanmedian(L[m, j]):.2f})")
                                  for j, (n, k, _) in enumerate(SP.X_FIELDS)), flush=True)
    d = M.x_road_left.to_numpy() - M.raw_road_left.to_numpy(); print(f"left edge: fixed label > v1 label by > 1 m on {np.nanmean(d > 1):.2%} of rows; right: "
                                                                    f"{np.nanmean(M.x_road_right.to_numpy() - M.raw_road_right.to_numpy() > 1):.2%}", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=10); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    os.makedirs(PARTS, exist_ok=True); SP.enable_x()
    E = pd.read_parquet(f"{SRC}/ends.parquet"); Y = np.load(f"{SRC}/targets.npy"); assert Y.shape[1] == 144, Y.shape
    Bt = pd.read_parquet(f"{FR}/dg6/scene_lane_bias.parquet"); bias = {r.scene: float(r.bias_used) for r in Bt.itertuples()}
    jobs = []
    for sc, g in E.groupby("scene"):
        items = [(st, se, gg.t.to_numpy()) for (st, se), gg in g.groupby(["set", "session"])]; jobs.append((sc, items, bias.get(sc, 0.0)))
    jobs = jobs[: a.limit] if a.limit else jobs; t0 = time.time(); print(f"{len(jobs)} scenes, {len(E)} ends", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (sc, n) in enumerate(ex.map(scene_job, jobs, chunksize=1)):
            if (i + 1) % 50 == 0: print(f"{time.strftime('%H:%M')} {i + 1}/{len(jobs)} scenes, {(time.time() - t0) / 60:.1f} min", flush=True)
    if not a.limit: build(E.sort_values("row"), Y)
    print("XLABELS_DONE", flush=True)


if __name__ == "__main__":
    main()
