#!/usr/bin/env python3
"""Step 0 of the risk-head plan: the decision moments right before every failure of the
development drives (gcol / b1 / b2 = G1 225 hyb gv4 / gv5e on training scenes; <SRV>-75's fail_<pool>.parquet). Kinds: corridor exit
(fail: lat_exit), offroad, at-fault front / side collision, rear-end hit (partial). For each, the fresh-plan decisions with
t_event - 4.8 s <= t < t_event - 0.2 s (at most the last 3), as labeler rows (key, scene_id, session_uuid, t0_us, pack, nav_text, coc,
ppl) plus pool, kind, t_rel, dt_to_event.    python -I moments.py  -> oracle0/rows_moments.parquet (+ _s<i> shards)"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; O = V + "oracle0/"
M = "<SCRATCH>/micro/"
TAGS = {"gcol": ["cl_vfg_gcol", "cl_vfg_gcol_rerun"], "b1": ["cl_vfg_b1", "cl_vfg_b1e", "cl_vfg_b1e_rerun"], "b2": ["cl_vfg_b2", "cl_vfg_b2_rerun"]}
KINDS = {"fail: lat_exit": "corridor", "fail: offroad": "offroad", "fail: collision_front": "front", "fail: collision_lateral": "side", "partial: collision_rear": "rear"}


def main():
    out = []
    for pool, roots in TAGS.items():
        F = pd.read_parquet(M + f"fail_{pool}.parquet"); F = F[F.kind.isin(KINDS)]
        R = pd.read_parquet(V + f"rows_{pool}.parquet")
        slim = {}
        for r in roots:
            for f in sorted(glob.glob(f"<SFT_ROOT>/{r}/c*/rollouts/*/*/rollout_slim.npz")): slim[Path(f).parts[-2]] = f
        for f in F.itertuples():
            s = str(f.session); g = R[R.session_uuid.astype(str) == s].sort_values("t0_us")
            if s not in slim or not len(g): continue
            t_start = int(np.load(slim[s], allow_pickle=True)["ego_t"][0]); tr = (g.t0_us.to_numpy(np.int64) - t_start) / 1e6
            m = (tr >= f.t_event - 4.8) & (tr < f.t_event - 0.2); sel = g[m].tail(3)
            for r, t in zip(sel.itertuples(), tr[m][-3:]):
                out.append(dict(key=r.key, scene_id=r.scene_id, session_uuid=s, t0_us=int(r.t0_us), pack=r.pack, nav_text=r.nav_text, coc=r.coc, ppl=float(r.ppl),
                                pool=pool, kind=KINDS[f.kind], t_event=float(f.t_event), t_rel=round(float(t), 2), dt_to_event=round(float(f.t_event - t), 2), slim=slim[s]))
    D = pd.DataFrame(out).sort_values(["pool", "session_uuid", "t0_us"]).reset_index(drop=True)
    D.to_parquet(O + "rows_moments.parquet", index=False)
    print(f"{len(D)} decision moments from {D.session_uuid.nunique()} failing drives; by kind:", D.groupby("kind").session_uuid.nunique().to_dict(), "drives,", D.kind.value_counts().to_dict(), "moments")
    sess = D.session_uuid.unique()
    for i in range(4):                       # whole drives per shard
        D[D.session_uuid.isin(sess[i::4])].to_parquet(O + f"rows_moments_s{i}.parquet", index=False)


if __name__ == "__main__":
    main()
