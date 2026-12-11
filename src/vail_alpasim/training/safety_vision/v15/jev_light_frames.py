#!/usr/bin/env python3
"""Frame set for the Jev traffic-light labels (JEV_LIGHT_LABELS.md). Rows of the vision v1.5 index
(vm5/ends.parquet: dg6 + dg6r, splits train / val_in / h3 / b2hold, no val182 / 441 scenes; one row = one 0.4 s vision frame):
  near   a map wait line on our lane chain within -2..80 m ahead (vm5 targets stop_pres > 0; stop_dist is bounded to 80 m) - any speed,
         so standing frames there are included
  neg    a 5 % random sample (seed 0, drawn per scene so every scene contributes evenly) of the other rows - mostly "no light"
Each row keeps the front tele 30fov + front wide 120fov jpg paths of that frame. Writes vm_runs/vm_v15/jev_light/frames.parquet.
    nice -n 19 python -I jev_light_frames.py"""
import json, os
import numpy as np, pandas as pd

V = "<SFT_ROOT>/vf_frames"; OUT = f"{V}/vm_runs/vm_v15/jev_light/frames.parquet"


def main():
    m = json.load(open(f"{V}/vm5/meta.json")); ix = {k: i for i, k in enumerate(m["targets"])}
    T = np.load(f"{V}/vm5/targets.npy", mmap_mode="r"); E = pd.read_parquet(f"{V}/vm5/ends.parquet")
    E["stop_pres"] = np.asarray(T[:, ix["stop_pres"]]); E["stop_dist"] = np.asarray(T[:, ix["stop_dist"]]); E["F0_pres"] = np.asarray(T[:, ix["F0_pres"]])
    E["F0_gap"] = np.asarray(T[:, ix["F0_gap"]]); E["end_row"] = np.arange(len(E))
    near = E.stop_pres.to_numpy() > 0
    rng = np.random.default_rng(0); key = rng.random(len(E))
    neg = (~near) & (key < 0.05)
    F = E[near | neg].copy(); F["near"] = near[near | neg]
    base = f"{V}/" + F.set + "/frames/" + F.session
    F["tele"] = base + "/camera_front_tele_30fov_" + F.t.astype(str) + ".jpg"
    F["wide"] = base + "/camera_front_wide_120fov_" + F.t.astype(str) + ".jpg"
    F["frame_id"] = F.set + ":" + F.session + ":" + F.t.astype(str)
    ok = np.array([os.path.exists(a) and os.path.exists(b) for a, b in zip(F.tele, F.wide)])
    print(f"frames {len(F)} (near {int(F.near.sum())}, neg {int((~F.near).sum())}); missing jpg {int((~ok).sum())}")
    F = F[ok]; F.to_parquet(OUT, index=False)
    print(F.groupby(["split", "near"]).size().unstack().to_string())
    print("standing near-line frames:", int(((F.ego_v < 0.3) & F.near).sum()), " scenes:", F.scene.nunique(), " drives:", F.session.nunique())
    n = len(F); tok = n * 2 * 1350
    print(f"calls {2 * n}, input tokens {tok / 1e6:.0f} M, cost ${tok / 1e6 * 0.042:.1f}; at 60 % of 100K tok/s: {tok / 6e4 / 3600:.2f} h, at 48 req/s: {2 * n / 48 / 3600:.2f} h")


if __name__ == "__main__":
    main()
