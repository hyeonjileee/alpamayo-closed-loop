#!/usr/bin/env python3
"""Value-function data, round 0 (D312/D313): packs of our own closed-loop drives at every decision tick, with all 6 cameras.

The raw rollout.asl stores every camera the driver was sent, rear_left/right_70fov included (checked 10-24 on w05: 200 frames per
camera). This is dagger/pack.py unchanged except for the camera list (4 VLM cameras + the 2 rear ones), so data.Inputs and the
labelers read the packs as before. States = every fresh-plan tick from the run's CoC index (dagger/coc_from_rollout.py), so each
drive's decisions are consecutive (history for the value function).
    python -I pack6.py --coc <SFT_ROOT>/dagger/coc/w05 --out <SFT_ROOT>/dagger/packs/w05_vf [--workers 12]"""
import argparse, glob, os, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "<HOME>/jm/SFT/sft/dagger"); sys.path.insert(0, "<HOME>/jm/SFT/sft")
import pack_scenes as PS
REAR = ("camera_rear_left_70fov", "camera_rear_right_70fov")
PS.CAMERAS = tuple(PS.CAMERAS) + REAR            # read at call time by pack.read_rollout_frames / pack_one
import pack as P


def one(asl, sess, t0s, out):
    PS.CAMERAS = tuple(dict.fromkeys(tuple(PS.CAMERAS) + REAR))   # worker processes re-import the modules
    return P.pack_one(asl, sess, t0s, out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--coc", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12); a = ap.parse_args()
    idx = pd.read_parquet(f"{a.coc}/index.parquet"); jobs = []
    for r in idx.itertuples():
        hits = glob.glob(f"{r.run_dir}/rollouts/*/{r.session_uuid}/rollout.asl")
        if not hits or not r.n or not os.path.exists(f"{a.coc}/{r.session_uuid}.npz"): continue   # n = 0: no fresh plan logged (infra)
        z = np.load(f"{a.coc}/{r.session_uuid}.npz"); t0s = sorted(int(t) for t in z["t0_us"])
        if t0s: jobs.append((hits[0], r.session_uuid, t0s))
    print(f"{len(jobs)} rollouts, {sum(len(j[2]) for j in jobs)} decision ticks -> {a.out}", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True); t0 = time.time(); metas, errs = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(one, asl, s, t, a.out): asl for asl, s, t in jobs}
        for i, f in enumerate(as_completed(futs)):
            try: metas.append(f.result())
            except Exception as e: errs.append({"asl": futs[f], "error": repr(e)[:300], "tb": traceback.format_exc()[-400:]})
            if (i + 1) % 50 == 0 or i + 1 == len(futs): print(f"{i + 1}/{len(futs)} packs, {time.time() - t0:.0f}s", flush=True)
    m = pd.DataFrame(metas)
    print(f"packs {len(m)} (errors {len(errs)}); frames written {int(m.frames_written.sum()) if len(m) else 0}, missing {int(m.frames_missing.sum()) if len(m) else 0}")
    if errs: pd.DataFrame(errs).to_parquet(Path(a.out) / "pack_errors.parquet")


if __name__ == "__main__":
    main()
