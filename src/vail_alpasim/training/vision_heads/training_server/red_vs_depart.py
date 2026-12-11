#!/usr/bin/env python3
"""CoC says red light while the departure head v2 says the lead has started (p > 0.9), our car stopped (< 2 m/s), at the real decision times of
the development drives (b2 final heads / gcol, b1 out of fold): what actually happened?
  - the human (GT path of the same drive): moving at that time / moving off within 3 s (>= 1 m/s), how far ahead of our car
  - the truth in-lane lead (truth.parquet, |dy| < 1.8 m): within 40 m and moving > 1 m/s (the head's target)
  - a rear-end ending later in the drive (<SRV>-75's fail_<pool>.parquet)
    python -I red_vs_depart.py"""
import glob, re, sys
from pathlib import Path
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; sys.path.insert(0, V)
import trigger_cadence as TC  # noqa: E402
M = "<SCRATCH>/micro/"
RED = re.compile(r"\bred\b", re.I)
TAGS = {"b2": ["cl_vfg_b2", "cl_vfg_b2_rerun"], "gcol": ["cl_vfg_gcol", "cl_vfg_gcol_rerun"], "b1": ["cl_vfg_b1", "cl_vfg_b1e", "cl_vfg_b1e_rerun"]}


def main():
    out = []
    for pool in ("b2", "gcol", "b1"):
        R = pd.read_parquet(V + f"rows_{pool}.parquet")[["scene_id", "session_uuid", "t0_us", "coc"]].rename(columns={"session_uuid": "session", "t0_us": "t"})
        R = R.assign(session=R.session.astype(str), t=R.t.astype(np.int64)).drop_duplicates(["session", "t"])
        T = pd.read_parquet(f"<SFT_ROOT>/vf_frames/{pool}/truth.parquet").drop_duplicates(["session", "t"]); T = T.assign(session=T.session.astype(str), t=T.t.astype(np.int64))
        P = pd.read_parquet(f"<SFT_ROOT>/vf_frames/depart_head_v2/preds_{pool}.parquet")[["session", "t", "p_dep"]]; P = P.assign(session=P.session.astype(str), t=P.t.astype(np.int64))
        D = TC.asof(TC.asof(R, T, tol=200_000), P, tol=200_000)
        S = D[(D.ego_speed < 2) & (D.p_dep.fillna(0) > 0.9) & D.coc.fillna("").str.contains(RED)]
        F = pd.read_parquet(M + f"fail_{pool}.parquet").set_index("scene")
        slim = {}
        for r in TAGS[pool]:
            for f in sorted(glob.glob(f"<SFT_ROOT>/{r}/c*/rollouts/*/*/rollout_slim.npz")): slim[Path(f).parts[-2]] = f
        for r in S.itertuples():
            f = slim.get(r.session)
            if f is None: continue
            z = np.load(f, allow_pickle=True); t0 = int(z["ego_t"][0]); gt = (z["gt_t"].astype(np.int64) - t0) / 1e6; gx = z["gt_xyz"][:, :2]
            et = (z["ego_t"].astype(np.int64) - t0) / 1e6; ex = z["ego_xyz"][:, :2]; tt = (int(r.t) - t0) / 1e6
            def hs(t):
                i = int(np.argmin(abs(gt - t))); j = max(i - 5, 0); return float(np.hypot(*(gx[i] - gx[j])) / max(gt[i] - gt[j], 1e-3))
            h_now = hs(tt); h_3 = max(hs(tt + k * 0.5) for k in range(1, 7)); ie = int(np.argmin(abs(et - tt))); ig = int(np.argmin(abs(gt - tt)))
            kind = str(F.loc[r.scene_id, "kind"]) if r.scene_id in F.index else "?"
            out.append(dict(pool=pool, scene=r.scene_id[7:15], t=round(tt, 1), human_now=round(h_now, 1), human_3s=round(h_3, 1), human_ahead=round(float(np.hypot(*(gx[ig] - ex[ie]))), 1),
                            lead_moving=bool((r.front_gap < 40) and (r.front_speed > 1.0)), lead_gap=round(float(r.front_gap), 1), lead_v=round(float(r.front_speed), 1),
                            rear_close=round(float(r.rear_close), 1), rear_end_later=kind.endswith("collision_rear"), coc=str(r.coc)[:70]))
    K = pd.DataFrame(out)
    print(f"{len(K)} decisions (stopped, CoC names red, departure head p > 0.9) in {K.scene.nunique()} scenes")
    if len(K):
        print(f"  human moving then (>= 1 m/s): {int((K.human_now >= 1).sum())}; human moving within 3 s: {int((K.human_3s >= 1).sum())}; human waits the whole 3 s: {int((K.human_3s < 1).sum())}")
        print(f"  truth in-lane lead within 40 m moving > 1 m/s: {int(K.lead_moving.sum())}; scenes that later end in a rear-end hit: {K[K.rear_end_later].scene.nunique()}")
        print(K.sort_values(["pool", "scene", "t"]).to_string(index=False, max_colwidth=70))


if __name__ == "__main__":
    main()
