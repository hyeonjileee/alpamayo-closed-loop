#!/usr/bin/env python3
"""(vm_v15 copy, 10-28: also the v1.5 x outputs `v15_*`, and --every N predicts only at every N-th driver_request, as the VG1 guard's
0.4 s cadence; the frames in between are still fed.)
Vision-module outputs at every driver decision of logged closed-loop drives, for the teammates' offline guard screening by exact replay
(D256). Replays each rollout.asl in log order: every camera JPEG is fed as the driver got it, and at
every driver_request the module predicts with the ego speed of the latest driver_ego_trajectory (its dynamic state), as a guard in the
driver would. Works for v1 and lane checkpoints (lane_lines columns only for the latter).
One row per driver_request: run, scene, session, tick (0-based driver_request index), t_now_us (driver_request.time_now_us), vis_t_us (the
newest camera frame used), ego_speed_in, then every output flattened in physical units (`F0_gap`, `F0_gap_b`, `ego_lane_offset`, ...,
`ln_left_lat`, ...); NaN rows while predict() is None (first 2.4 s).
    python -I vm_table.py --ckpt CK --asl-list LIST.txt --out OUT.parquet [--device cuda] [--repo R --weights W]"""
import argparse, math, os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vm_spec as SP
from vm_rt import VisionModule
from vm_logread import read_log


def flat(o):
    r = {}
    for s, d in o["lanes"].items():
        for k, v in d.items():
            r[f"{s}_{k}"] = v
    for k, v in o["ego"].items():
        r[f"ego_{k}"] = v
    for k, v in o["stop_line"].items():
        r[f"stop_{k}"] = v
    for k, v in o["vru"].items():
        r[f"vru_{k}"] = v
    for k, v in o.get("lane_lines", {}).items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                r[f"ln_{k}_{kk}"] = vv
        else:
            r[f"ln_{k}"] = v
    for k, v in o.get("painted_lead", {}).items():
        r[f"pl_{k}"] = v
    for k, v in o.get("v15", {}).items():
        r[f"v15_{k}"] = v
    r["missing_cams"] = ",".join(o["missing_cams"]); r["vis_t_us"] = o["t_us"]; r["ms"] = o["ms"]
    for k, v in o.get("temporal", {}).items():
        r[f"t_{k}"] = v
    return r


def speed_of(msg):
    """ego speed the driver sees: the newest dynamic state's linear velocity (m/s)"""
    if not len(msg.dynamic_states):
        return None
    v = msg.dynamic_states[-1].linear_velocity
    return float(np.hypot(v.x, v.y))


def one(vm, asl, every=1):
    parts = asl.split("/"); scene, session = parts[-3], parts[-2]; run = "/".join(parts[:-4])
    rows, spd, tick = [], None, 0
    for m in read_log(asl):
        k = m.WhichOneof("log_entry")
        if k == "driver_camera_image":
            ci = m.driver_camera_image.camera_image; vm.feed(session, ci.logical_id, int(ci.frame_end_us), bytes(ci.image_bytes))
        elif k == "driver_ego_trajectory":
            spd = speed_of(m.driver_ego_trajectory)
            for q in m.driver_ego_trajectory.trajectory.poses:          # the ego track (temporal checkpoints use it)
                w, x, y, z = q.pose.quat.w, q.pose.quat.x, q.pose.quat.y, q.pose.quat.z
                vm.feed_pose(session, q.timestamp_us, q.pose.vec.x, q.pose.vec.y, math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        elif k == "driver_request":
            if tick % every:
                tick += 1; continue
            o = vm.predict(session, spd)
            r = {"run": run, "scene": scene, "session": session, "tick": tick, "t_now_us": int(m.driver_request.time_now_us), "ego_speed_in": spd}
            if o is not None:
                r.update(flat(o))
            rows.append(r); tick += 1
    vm.drop(session)
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--asl-list", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--repo", required=True); ap.add_argument("--weights", required=True)
    ap.add_argument("--every", type=int, default=1)
    a = ap.parse_args()
    asls = [l.strip() for l in open(a.asl_list) if l.strip()]
    vm = VisionModule(a.ckpt, a.repo, a.weights, device=a.device); rows = []; t0 = time.time()
    for i, f in enumerate(asls):
        rows += one(vm, f, a.every)
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{len(asls)} rollouts, {len(rows)} rows, {(time.time() - t0) / (i + 1):.1f} s per rollout", flush=True)
    D = pd.DataFrame(rows); D.to_parquet(a.out + ".part", index=False); os.replace(a.out + ".part", a.out)
    print(f"TABLE_DONE {len(asls)} rollouts, {len(D)} rows, {D.vis_t_us.notna().mean():.1%} with outputs, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
