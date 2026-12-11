#!/usr/bin/env python3
"""Red-light proxy validation, step 1:
standing episodes of the HUMAN on the GT-follow drives of dg6 (gtfollow_off / _part2: the car replays the human path, so the ego =
the human and the frames are the human's view; 50 frames per drive at 0.4 s, lane_labels2 labels at the frame times).
  episode   consecutive frames with ego_v < 0.3 m/s (0.4 s spacing; duration = n x 0.4 s, truncated by the 20 s window)
  P   proxy positive: episode >= 2.0 s, at its first frame a map wait line on our lane chain -2..15 m ahead (stop_dist), no lead in our
      lane within 15 m (F0 absent or F0_gap > 15)
  N1  same but a lead within 15 m (queue)            N2  slows near a line (stop_dist < 15) to a min speed 0.3-3 m/s without stopping
  N3  passes a line at > 5 m/s (stop_dist < 8)       also: start = the episode ends inside the window (the human drives off)
Writes <SFT_ROOT>/vf_frames/vm_runs/vm_v15/red_proxy_events.parquet (one row per event, with the mid / last-standing / after-start
frame times and the front wide / tele image paths).
    nice -n 19 python -I red_proxy_events.py"""
import numpy as np, pandas as pd
DG = "<SFT_ROOT>/vf_frames/dg6"; OUT = "<SFT_ROOT>/vf_frames/vm_runs/vm_v15/red_proxy_events.parquet"


def main():
    d = pd.read_parquet(f"{DG}/drives.parquet"); d = d[d.run.str.startswith("gtfollow")]
    sp = pd.read_parquet(f"{DG}/split.parquet").set_index("scene").split
    L = pd.read_parquet(f"{DG}/lane_labels2.parquet", columns=["session", "t", "ego_v", "map_ok", "stop_pres", "stop_dist", "F0_pres", "F0_gap", "vru_pres", "vru_gap"])
    L = L[L.session.isin(d.session)].sort_values(["session", "t"]); sc = d.set_index("session").scene
    ev = []
    for s, g in L.groupby("session"):
        g = g.reset_index(drop=True); v = g.ego_v.to_numpy(); stand = v < 0.3; ts = g.t.to_numpy()
        lead15 = (g.F0_pres.to_numpy() > 0) & (g.F0_gap.fillna(99).to_numpy() <= 15)
        line15 = (g.stop_pres.to_numpy() > 0) & (g.stop_dist.fillna(99).to_numpy() < 15)
        i = 0; n = len(g)
        while i < n:
            if not stand[i]: i += 1; continue
            j = i
            while j + 1 < n and stand[j + 1]: j += 1
            dur = (j - i + 1) * 0.4
            if dur >= 2.0 and line15[i]:
                kind = "N1" if lead15[i] else "P"
                ev.append(dict(session=s, kind=kind, i0=i, i1=j, dur=dur, trunc_start=i == 0, trunc_end=j == n - 1, stop_dist=float(g.stop_dist[i]),
                               lead_gap=float(g.F0_gap[i]) if g.F0_pres[i] > 0 else np.nan, vru=bool(g.vru_pres[i] > 0 and g.vru_gap[i] < 15),
                               t_mid=int(ts[(i + j) // 2]), t_last=int(ts[j]), t_after=int(ts[min(j + 3, n - 1)]) if j < n - 1 else None))
            i = j + 1
        near = line15 & (g.stop_dist.fillna(99).to_numpy() > -2)
        if near.any():                                                   # N2: slow-down near a line without a stop
            k = np.where(near)[0]; seg = v[k]
            if not stand[k].any() and 0.3 <= seg.min() <= 3.0:
                m = k[int(seg.argmin())]; ev.append(dict(session=s, kind="N2", i0=int(m), i1=int(m), dur=0.0, stop_dist=float(g.stop_dist[m]), t_mid=int(ts[m])))
            k2 = np.where(near & (g.stop_dist.fillna(99).to_numpy() < 8) & (v > 5))[0]
            if len(k2) and not stand.any():
                m = int(k2[0]); ev.append(dict(session=s, kind="N3", i0=m, i1=m, dur=0.0, stop_dist=float(g.stop_dist[m]), t_mid=int(ts[m])))
    E = pd.DataFrame(ev); E["scene"] = E.session.map(sc); E["split"] = E.scene.map(sp).fillna("none")
    for c in ("t_mid", "t_last", "t_after"):
        if c in E:
            for cam, tag in (("camera_front_wide_120fov", "wide"), ("camera_front_tele_30fov", "tele")):
                E[f"{c}_{tag}"] = [f"{DG}/frames/{s}/{cam}_{int(t)}.jpg" if t == t and t is not None else None for s, t in zip(E.session, E[c])]
    E.to_parquet(OUT, index=False)
    print(E.groupby("kind").agg(events=("session", "size"), drives=("session", "nunique"), scenes=("scene", "nunique"), dur_med=("dur", "median")).to_string())
    print(E[E.kind == "P"].dur.describe().round(1).to_string()); print("P with start inside window:", int((~E[E.kind == "P"].trunc_end.astype(bool)).sum()))
    print("P split:", E[E.kind == "P"].split.value_counts().to_dict())


if __name__ == "__main__":
    main()
