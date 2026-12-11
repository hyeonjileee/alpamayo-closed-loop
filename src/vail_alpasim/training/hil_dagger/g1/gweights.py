#!/usr/bin/env python3
"""Guard tags and weights for the G1 lateral DAgger rows (D254 design, kept by D255/D257). Per row (fresh plan t0 of the
guard-on collection):
  guard_fire_t0   the v1 guard changed this plan (route-guard.jsonl of the chunk)
  guard_onset     not fired at t0 but fired within (t0, t0 + 2 s]: the drift is starting
  route_off       the route the driver held at t0 is > 1 m from the human path beside the car (replayed route, GT of the
                  drive): there the guard may have pulled the wrong way, so the row is not boosted
weight' = weight x BOOST (1.5) for (fire or onset) and not route_off; then no scene above max(1 %, 2 / scenes) of the total
(the build_lat_manifest.py rule), and the total is scaled back to the input total (only the shares move).
    python -I gweights.py <dag.parquet> <out.parquet> [--boost 1.5] [--workers 12]"""
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "<SFT_ROOT>/analysis/qsel/gdagger")
from b_residual import feeder, fired_ticks


def tags_of(asl, run_dir, rows):
    import rollout_io as rio
    out = {}
    try:
        R = rio.load_rollout(asl, run_dir, with_map=False)
        fired = fired_ticks(run_dir, Path(asl).parent.name)
        if fired is None: return {r["moment_id"]: (None, None, None) for r in rows}
        e, upto = feeder(R); gx = np.asarray(R.gt_rig().positions)[:, :2]
        ft = np.array(sorted(fired), np.int64)
    except Exception:
        return {r["moment_id"]: (None, None, None) for r in rows}
    for r in sorted(rows, key=lambda x: int(x["t0_us"])):
        t0 = int(r["t0_us"]); route = upto(t0)
        fire = t0 in fired
        k = int(np.searchsorted(ft, t0, side="right")); onset = (not fire) and k < len(ft) and ft[k] <= t0 + 2_000_000
        off = None
        if route is not None:
            car = np.asarray(e.interpolate_pose(t0).vec3)[:2]
            j = int(np.argmin(np.hypot(*(gx - car).T))); st, hc, _ = route.project(gx[j])
            off = bool(route.covers(st) and abs(hc) > 1.0)
        out[r["moment_id"]] = (fire, onset, off)
    return out


def main():
    src, dst = sys.argv[1], sys.argv[2]
    boost = float(sys.argv[sys.argv.index("--boost") + 1]) if "--boost" in sys.argv else 1.5
    nw = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 12
    D = pd.read_parquet(src)
    groups = [(a, g.run_dir.iloc[0], g[["moment_id", "t0_us"]].to_dict("records")) for a, g in D.groupby("asl")]
    T = {}
    with ProcessPoolExecutor(nw) as ex:
        for f in as_completed([ex.submit(tags_of, *g) for g in groups]): T.update(f.result())
    D["guard_fire_t0"] = D.moment_id.map(lambda k: T.get(k, (None,) * 3)[0])
    D["guard_onset"] = D.moment_id.map(lambda k: T.get(k, (None,) * 3)[1])
    D["route_off"] = D.moment_id.map(lambda k: T.get(k, (None,) * 3)[2])
    tot = D.weight.sum()
    up = (D.guard_fire_t0.fillna(False).astype(bool) | D.guard_onset.fillna(False).astype(bool)) & ~D.route_off.fillna(False).astype(bool)
    D["weight_before_guard"] = D.weight; D.loc[up, "weight"] *= boost
    cap = max(0.01, 2.0 / D.scene_id.nunique())
    for _ in range(5):
        sh = D.groupby("scene_id").weight.transform("sum") / D.weight.sum()
        over = sh > cap
        if not over.any(): break
        D.loc[over, "weight"] *= cap / sh[over]
    D["weight"] *= tot / D.weight.sum()
    no = D.guard_fire_t0.isna().sum()
    print(f"rows {len(D)}; guard log missing {int(no)}; fired at t0 {int(D.guard_fire_t0.fillna(False).sum())}, onset {int(D.guard_onset.fillna(False).sum())}, "
          f"route off > 1 m {int(D.route_off.fillna(False).sum())}; boosted x{boost} {int(up.sum())} ({D.weight[up].sum() / D.weight.sum():.0%} of the weight after); "
          f"top scene share {(D.groupby('scene_id').weight.sum() / D.weight.sum()).max():.1%} (cap {cap:.1%})")
    D.to_parquet(dst, index=False); print("wrote", dst)


if __name__ == "__main__":
    main()
