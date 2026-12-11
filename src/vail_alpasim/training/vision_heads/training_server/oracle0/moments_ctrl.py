#!/usr/bin/env python3
"""Control moments for step 0 (D426): fresh-plan decisions of the development drives that PASSED (fail_<pool>.parquet kind 'pass'), 200 per
pool, at most 2 per drive, t >= 3 s after the start (seed 0) - to measure what the candidate variants do where nothing was going wrong
(the false-alarm cost of a trigger).    python -I moments_ctrl.py -> oracle0/rows_ctrl.parquet (same columns as rows_moments)"""
import glob
from pathlib import Path
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; O = V + "oracle0/"
M = "<SCRATCH>/micro/"
TAGS = {"gcol": ["cl_vfg_gcol", "cl_vfg_gcol_rerun"], "b1": ["cl_vfg_b1", "cl_vfg_b1e", "cl_vfg_b1e_rerun"], "b2": ["cl_vfg_b2", "cl_vfg_b2_rerun"]}
rng = np.random.default_rng(0); out = []
for pool, roots in TAGS.items():
    F = pd.read_parquet(M + f"fail_{pool}.parquet"); ok = set(F.session[F.kind == "pass"].astype(str))
    R = pd.read_parquet(V + f"rows_{pool}.parquet"); R = R[R.session_uuid.astype(str).isin(ok)]
    slim = {}
    for r in roots:
        for f in sorted(glob.glob(f"<SFT_ROOT>/{r}/c*/rollouts/*/*/rollout_slim.npz")): slim[Path(f).parts[-2]] = f
    picks = []
    for s, g in R.groupby("session_uuid"):
        if str(s) not in slim: continue
        t_start = int(np.load(slim[str(s)])["ego_t"][0]); g = g[(g.t0_us - t_start) / 1e6 >= 3.0]
        if len(g): picks.append(g.sample(min(2, len(g)), random_state=int(rng.integers(1 << 30))).assign(slim=slim[str(s)], t_rel=lambda d: (d.t0_us - t_start) / 1e6))
    P = pd.concat(picks); P = P.sample(min(200, len(P)), random_state=0)
    for r in P.itertuples():
        out.append(dict(key=r.key, scene_id=r.scene_id, session_uuid=str(r.session_uuid), t0_us=int(r.t0_us), pack=r.pack, nav_text=r.nav_text, coc=r.coc,
                        ppl=float(r.ppl), pool=pool, kind="pass", t_event=np.nan, t_rel=round(float(r.t_rel), 2), dt_to_event=np.nan, slim=r.slim))
D = pd.DataFrame(out).sort_values(["pool", "session_uuid", "t0_us"]).reset_index(drop=True); D.to_parquet(O + "rows_ctrl.parquet", index=False)
print(len(D), "control moments from", D.session_uuid.nunique(), "passing drives")
