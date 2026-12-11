#!/usr/bin/env python3
"""DAgger label QA, check d of DAGGER.md 6.0 with the image's own action code: round trip and action size.

The trainer turns a label (64 future rig positions + rotations in the t0 frame) into the normalized action with
model.action_space.traj_to_action (runtime_io.gt_action). This checks every label against that exact code:
traj_to_action -> action_to_traj must give the label back within 0.05 m at 1.6 s and 0.15 m at 5.0 s, and the
normalized action must stay within |a| <= 7.5. The action space is built from the artifact's config.json on CPU
(no weights), inside the submission image, so the library version is the deployed one.

    # 1. outside the image (AlpaSim venv): add the ego history in the t0 frame, write a batch file
    python label_qa.py prep --labels labels.parquet --out qa_in.npz
    # 2. inside the image (CPU only)
    docker run --rm --gpus 0 --network none --user $(id -u):$(id -g) -v $PWD:/work -v QA_DIR:/qa \\
        --entrypoint python jm-a15-b858q3-sft:v2wkf /work/label_qa.py rt --inp /qa/qa_in.npz --out /qa/qa_out.npz
    # 3. outside: merge into the labels table
    python label_qa.py merge --labels labels.parquet --qa qa_out.npz --out labels_qa.parquet

Also reports the same round trip for the recorded-GT form of the label (recorded headings) on the same states,
to compare with the SFT labels (DAGGER.md 6.0 datapath: 0.043/0.123 m recorded vs 0.004/0.006 m tangent).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

N_HIST = 16
TICK_US = 100_000
ARTIFACT_CFG = "/app/alpamayo15_w8_bundle/artifacts/alpamayo15_w8_bf16_lm_head_prequantized/config.json"
LIM_16, LIM_50, LIM_ACT = 0.05, 0.15, 7.5


def _prep_rollout(asl, run_dir, recs):
    import warnings
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(Path(__file__).parent))
    import rollout_io as rio
    R = rio.load_rollout(asl, run_dir, with_map=False)
    ego, gt = R.ego_rig(), R.gt_rig()
    out = []
    for r in recs:
        t0 = int(r["t0_us"])
        pose0 = ego.interpolate_pose(t0)
        ts = (t0 + (np.arange(N_HIST) - (N_HIST - 1)) * TICK_US).astype(np.uint64)
        h = ego.interpolate(ts).transform(pose0.inverse())
        tf = (t0 + np.arange(1, 65) * TICK_US).astype(np.uint64)
        gfut = gt.interpolate(np.clip(tf, gt.time_range_us.start, gt.time_range_us.stop - 1)).transform(pose0.inverse())
        out.append((f"{asl}|{t0}|{r.get('thr', '')}", np.asarray(h.positions, np.float32), np.asarray(h.rotation_matrices(), np.float32),
                    np.asarray(r["future_xyz"], np.float32).reshape(64, 3), np.asarray(r["future_rot"], np.float32).reshape(64, 3, 3),
                    np.asarray(gfut.positions, np.float32), np.asarray(gfut.rotation_matrices(), np.float32)))
    return out


def prep(args):
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    lab = pd.read_parquet(args.labels)
    lab = lab[lab.ok.astype(bool)].reset_index(drop=True)
    cols = [c for c in ("t0_us", "thr", "future_xyz", "future_rot") if c in lab]
    jobs = [(asl, g.run_dir.iloc[0], g[cols].to_dict("records")) for asl, g in lab.groupby("asl")]
    res = []
    with ProcessPoolExecutor(args.workers) as ex:
        for part in ex.map(_prep_rollout, *zip(*jobs), chunksize=4):
            res.extend(part)
    keys, hx, hr, fx, fr, gx, gr = (list(x) for x in zip(*res))
    np.savez(args.out, hist_xyz=np.stack(hx), hist_rot=np.stack(hr), fut_xyz=np.stack(fx), fut_rot=np.stack(fr),
             gt_xyz=np.stack(gx), gt_rot=np.stack(gr), keys=np.array(keys))
    print(f"{len(keys)} labels -> {args.out}")


def rt(args):
    import torch
    from alpamayo1_5.action_space import UnicycleAccelCurvatureActionSpace
    import alpamayo1_5
    cfg = json.load(open(ARTIFACT_CFG))["action_space_cfg"]
    space = UnicycleAccelCurvatureActionSpace(**{k: v for k, v in cfg.items() if not k.startswith("_")})
    z = np.load(args.inp)
    hx, hr = torch.from_numpy(z["hist_xyz"]).float()[:, None], torch.from_numpy(z["hist_rot"]).float()[:, None]
    out = {"keys": z["keys"]}
    for name in ("fut", "gt"):
        fx, fr = torch.from_numpy(z[f"{name}_xyz"]).float()[:, None], torch.from_numpy(z[f"{name}_rot"]).float()[:, None]
        with torch.no_grad():
            act = space.traj_to_action(traj_history_xyz=hx, traj_history_rot=hr, traj_future_xyz=fx, traj_future_rot=fr)
            back_xyz, _ = space.action_to_traj(act, hx, hr)
        err = torch.linalg.norm(back_xyz[..., :2] - fx[..., :2], dim=-1)[:, 0].numpy()   # (N, 64)
        out[f"{name}_err16"] = err[:, 15]
        out[f"{name}_err50"] = err[:, 49]
        out[f"{name}_errmax"] = err.max(1)
        out[f"{name}_actmax"] = act.reshape(act.shape[0], -1).abs().max(1).values.numpy()
    out["lib"] = np.array(str(Path(alpamayo1_5.__file__).parent))
    np.savez(args.out, **out)
    for name in ("fut", "gt"):
        e16, e50, am = out[f"{name}_err16"], out[f"{name}_err50"], out[f"{name}_actmax"]
        print(f"{name}: err@1.6s p50 {np.median(e16):.4f} p95 {np.percentile(e16, 95):.4f} max {e16.max():.4f} | "
              f"err@5s p50 {np.median(e50):.4f} p95 {np.percentile(e50, 95):.4f} max {e50.max():.4f} | "
              f"|action| max p95 {np.percentile(am, 95):.2f} max {am.max():.2f}")


def merge(args):
    import pandas as pd
    lab = pd.read_parquet(args.labels)
    lab = lab[lab.t0_us.notna()].copy()                     # rows of rollouts that failed to load have no t0
    q = np.load(args.qa)
    qa = pd.DataFrame({"key": q["keys"], "rt_err16": q["fut_err16"], "rt_err50": q["fut_err50"],
                       "act_max": q["fut_actmax"], "gt_rt_err16": q["gt_err16"], "gt_rt_err50": q["gt_err50"]})
    thr = lab.thr.astype(str) if "thr" in lab else ""
    lab["key"] = lab.asl + "|" + lab.t0_us.astype(np.int64).astype(str) + "|" + thr
    lab = lab.merge(qa, on="key", how="left")
    # action size: 7.5 (curvature 0.196 1/m), or where the human path itself turns tighter, its curvature + 1.5
    # (normalised by the action space's curvature std 0.0261)
    act_lim = np.maximum(LIM_ACT, lab.get("kappa_path_max", pd.Series(0.0, index=lab.index)).fillna(0.0) / 0.026148 + 1.5)
    bad = lab.ok.astype(bool) & ((lab.rt_err16 > LIM_16) | (lab.rt_err50 > LIM_50) | (lab.act_max > act_lim))
    lab.loc[bad, "ok"] = False
    lab.loc[bad, "why"] = "check_d_image"
    lab.drop(columns="key").to_parquet(args.out)
    print(f"check d (image): {int(bad.sum())} labels dropped; kept {int(lab.ok.astype(bool).sum())}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prep"); a.add_argument("--labels", required=True); a.add_argument("--out", required=True)
    a.add_argument("--workers", type=int, default=16)
    b = sub.add_parser("rt"); b.add_argument("--inp", required=True); b.add_argument("--out", required=True)
    c = sub.add_parser("merge"); c.add_argument("--labels", required=True); c.add_argument("--qa", required=True); c.add_argument("--out", required=True)
    args = ap.parse_args()
    {"prep": prep, "rt": rt, "merge": merge}[args.cmd](args)
