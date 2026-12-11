#!/usr/bin/env python3
"""Red-light proxy validation, step 4: image-free consistency features for every P / N1 standing event of red_proxy_events.py
(GT-follow drives, ego = human):
  cross_n     distinct vehicles crossing in front during the standing episode: 0-40 m ahead along our heading, |lateral| < 25 m,
              heading 50-130 deg off ours, speed > 2 m/s (log-replayed tracks, rollout_slim) - cross traffic flowing = a light / priority
              for the other road
  stop_sign   a map TRAFFIC_SIGN_REGULATORY_R1_STOP (or YIELD) on a lane that owns the wait line ahead, or within 20 m ahead / 8 m beside
  wl_type     type of the wait line ahead (map: STOP / YIELD / UNKNOWN, is_implicit)
  dur, start  standing duration (s, truncated by the 20 s window) and whether the human drives off inside the window
    nice -n 19 python -I red_proxy_features.py [--workers 6] -> <SFT_ROOT>/vf_frames/vm_runs/vm_v15/red_proxy_features.parquet"""
import argparse, math, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, "<SFT_ROOT>/analysis/perc"); sys.path.insert(0, "<HOME>/jm/SFT/sft/dagger")
import lane_labels as LL  # noqa: E402
DG = "<SFT_ROOT>/vf_frames/dg6"; VR = "<SFT_ROOT>/vf_frames/vm_runs/vm_v15"


def job(args):
    scene, evs = args
    from trajdata.maps.vec_map_elements import MapElementType as T
    try: mc = LL.MapCtx(scene); m = mc.m
    except Exception as e: print("map failed", scene, e, flush=True); m = None
    out = []
    for e in evs:
        z = np.load(f"{DG}/slim/{e['session']}.npz"); et = z["ego_t"].astype(np.int64); ex = z["ego_xyz"].astype(float); ey = np.unwrap(LL.yaw_of(z["ego_quat"]))
        TR = LL.tracks(z); t0, t1 = e["t_start"], e["t_end"]
        x = np.array([np.interp(t0, et, ex[:, 0]), np.interp(t0, et, ex[:, 1])]); a = float(np.interp(t0, et, ey)); c, s = math.cos(a), math.sin(a)
        seen = set()
        for tr in TR:
            if tr[4][0] < 2.5 and tr[4][1] < 1.2: continue
            for t in np.arange(t0, t1 + 1, 400_000):
                if t < tr[1][0] or t > tr[1][-1]: continue
                p, h, vv = LL.at_time(tr, int(t)); d = p - x; fx, fy = c * d[0] + s * d[1], -s * d[0] + c * d[1]
                rel = abs((math.degrees(h - a) + 180) % 360 - 180)
                if 0 < fx < 40 and abs(fy) < 25 and 50 <= rel <= 130 and float(np.hypot(*vv)) > 2.0: seen.add(tr[0]); break
        r = dict(session=e["session"], t_mid=e["t_mid"], cross_n=len(seen), stop_sign=np.nan, yield_sign=np.nan, wl_type=None, wl_implicit=np.nan)
        if m is not None:
            z0 = float(np.interp(t0, et, ex[:, 2])); best = None
            for W in m.elements[T.WAIT_LINE].values():
                mid = W.polyline.points[:, :2].mean(0); d = mid - x; fx, fy = c * d[0] + s * d[1], -s * d[0] + c * d[1]
                if -2 < fx < 20 and abs(fy) < 5 and (best is None or fx < best[0]): best = (fx, W)
            ss, ys = False, False
            if best:
                W = best[1]; r.update(wl_type=str(W.wait_line_type), wl_implicit=float(bool(W.is_implicit)))
                for L in m.elements[T.ROAD_LANE].values():
                    if L.wait_line_ids and W.id in L.wait_line_ids and L.traffic_sign_ids:
                        for sid in L.traffic_sign_ids:
                            st = m.elements[T.TRAFFIC_SIGN][sid].sign_type if sid in m.elements[T.TRAFFIC_SIGN] else ""
                            ss |= "R1_STOP" in st; ys |= "YIELD" in st and "PEDESTRIAN" not in st
            for S_ in m.elements[T.TRAFFIC_SIGN].values():
                st = S_.sign_type
                if "R1_STOP" in st or ("YIELD" in st and "PEDESTRIAN" not in st):
                    d = np.asarray(S_.position)[:2] - x; fx, fy = c * d[0] + s * d[1], -s * d[0] + c * d[1]
                    if -2 < fx < 20 and abs(fy) < 8: ss |= "R1_STOP" in st; ys |= "YIELD" in st
            r.update(stop_sign=float(ss), yield_sign=float(ys))
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    E = pd.read_parquet(f"{VR}/red_proxy_events.parquet"); E = E[E.kind.isin(["P", "N1"])].copy()
    fr = pd.read_parquet(f"{DG}/frames.parquet", columns=["session", "t"]).drop_duplicates()
    T_ = {s: np.sort(g.t.to_numpy()) for s, g in fr[fr.session.isin(E.session)].groupby("session")}
    E["t_start"] = [int(T_[s][int(i)]) for s, i in zip(E.session, E.i0)]; E["t_end"] = [int(T_[s][int(i)]) for s, i in zip(E.session, E.i1)]
    jobs = [(sc, g[["session", "t_mid", "t_start", "t_end"]].to_dict("records")) for sc, g in E.groupby("scene")]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(job, jobs): rows += r
    F = E.merge(pd.DataFrame(rows), on=["session", "t_mid"], how="left"); F.to_parquet(f"{VR}/red_proxy_features.parquet", index=False)
    print(F.groupby("kind")[["cross_n", "stop_sign", "yield_sign", "dur"]].mean().round(2).to_string()); print(F.wl_type.value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
