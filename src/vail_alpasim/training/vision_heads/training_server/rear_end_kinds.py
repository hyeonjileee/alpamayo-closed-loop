#!/usr/bin/env python3
"""The rear-end endings of the development drives (gcol / b1 / b2, <SRV>-75's fail_<pool>.parquet): what was going on in the 5 s before the
hit (truth tracks)? Which of them a 'lead has left' start signal could fix at all. Kinds, first match:
  departure lag      ego < 2 m/s while the lead (< 40 m) was moving > 1 m/s at some point in the 5 s (we sat while it left)
  boxed in           ego < 2 m/s and the lead stood within 10 m at the hit (nowhere to go)
  slow, no lead      ego < 2 m/s, no lead within 40 m at any point (stop line / red light / yield?)
  moving             ego >= 2 m/s at the hit (the follower was faster)
    python -I rear_end_kinds.py"""
import numpy as np, pandas as pd
M = "<SCRATCH>/micro/"
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"


def main():
    allk = []
    for pool in ("gcol", "b1", "b2"):
        F = pd.read_parquet(M + f"fail_{pool}.parquet"); F = F[F.kind.astype(str).str.endswith("collision_rear")]
        R = pd.read_parquet(V + f"rows_{pool}.parquet")[["scene_id", "session_uuid", "coc", "t0_us"]]
        T = pd.read_parquet(f"<SFT_ROOT>/vf_frames/{pool}/truth.parquet").drop_duplicates(["session", "t"]).sort_values(["session", "t"])
        for r in F.itertuples():
            ss = R[R.scene_id == r.scene]
            if not len(ss): continue
            sid = str(ss.session_uuid.iloc[0]); g = T[T.session.astype(str) == sid]
            if not len(g): continue
            t = (g.t.to_numpy() - g.t.to_numpy()[0]) / 1e6; te = float(r.t_event)
            w = g[(t >= te - 5) & (t <= te)]; at = g.iloc[[int(np.argmin(np.abs(t - te)))]]
            if not len(w): continue
            ev, fg, fs = at.ego_speed.iloc[0], at.front_gap.iloc[0], at.front_speed.iloc[0]
            slow = w.ego_speed < 2
            lag = bool((slow & (w.front_gap < 40) & (w.front_speed > 1)).any())
            if ev >= 2: kind = "moving"
            elif lag: kind = "departure lag"
            elif fg < 10 and fs < 1: kind = "boxed in"
            elif not (w.front_gap < 40).any(): kind = "slow, no lead"
            else: kind = "slow, lead standing farther"
            cc = ss.sort_values("t0_us"); c = str(cc[cc.t0_us <= g.t.to_numpy()[0] + te * 1e6].coc.iloc[-1]) if (cc.t0_us <= g.t.to_numpy()[0] + te * 1e6).any() else ""
            allk.append(dict(pool=pool, scene=r.scene[7:15], t=te, score=float(r.score), kind=kind, ego=ev, lead_gap=fg, lead_v=fs, rear_close=at.rear_close.iloc[0], coc=c[:70]))
    K = pd.DataFrame(allk)
    print(f"{len(K)} rear-end endings (gcol + b1 + b2)\n")
    print(K.groupby("kind").agg(n=("scene", "size"), score_mean=("score", "mean")).sort_values("n", ascending=False).to_string())
    print()
    for k, g in K.groupby("kind"):
        print(f"--- {k}")
        for r in g.itertuples():
            print(f"   {r.pool:4s} {r.scene} t {r.t:4.1f} score {r.score:.2f} | ego {r.ego:4.1f} m/s, lead {r.lead_gap:5.1f} m @ {r.lead_v:4.1f}, follower closing {r.rear_close:4.1f} | {r.coc}")


if __name__ == "__main__":
    main()
