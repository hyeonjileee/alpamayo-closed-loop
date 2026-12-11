#!/usr/bin/env python3
"""DAgger packs: the SFT scene pack of a closed-loop rollout, keeping only the frames the chosen states need.

Same layout and scene.npz as sft/pack_scenes.py (data.Inputs reads it unchanged): frames/<camera>/<frame_end_us>.jpg
with the JPEG bytes as rendered (not re-encoded, DAGGER.md 5.0 ①), scene.npz with GT, the ego poses the driver
received (history), drive ticks, the nav replay (same route_nav code as the image), routes and actors. The only
difference: frames are written only for t0 - 0.3 .. t0 of the given states (4 cameras x 4 frames per state;
neighbouring states share frames), so a pack is ~10 MB instead of the whole run.

    python pack.py --states states.parquet --out <SFT_ROOT>/dagger/packs/r0 [--selected-only] [--workers 12]

The pack folder is named by session (rollout folder) so two runs of one scene cannot collide.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "<HOME>/jm/SFT/sft"); sys.path.insert(0, str(Path(__file__).resolve().parent))   # qsel gdagger copy: this folder first (pack_scenes with the hybrid route_nav), then sft/
import pack_scenes as PS                                             # noqa: E402

TICK_US = 100_000
VERSION = 1


async def read_rollout_frames(asl: Path, out: Path, keep: set[int]):
    """pack_scenes.read_rollout, writing only frames whose frame_end_us is in `keep`."""
    from alpasim_utils.logs import async_read_pb_log
    gt, meta = None, {}
    ego, ticks, routes, actors, frames = {}, [], [], {}, {c: [] for c in PS.CAMERAS}
    nav = PS.NavReplay()
    for c in PS.CAMERAS:
        (out / "frames" / c).mkdir(parents=True, exist_ok=True)
    written = 0
    async for m in async_read_pb_log(str(asl)):
        kind = m.WhichOneof("log_entry")
        if kind == "rollout_metadata":
            md = m.rollout_metadata
            traj = md.ego_rig_recorded_ground_truth_trajectory.poses
            gt = (np.array([p.timestamp_us for p in traj], np.int64),
                  np.array([PS._pose(p.pose)[0] for p in traj], np.float64),
                  np.array([PS._pose(p.pose)[1] for p in traj], np.float64))
            meta.update(scene_id=md.session_metadata.scene_id,
                        rig_to_aabb_x=float(md.transform_ego_coords_rig_to_aabb.vec.x),
                        force_gt_duration_us=int(md.force_gt_duration))
        elif kind == "driver_camera_image":
            ci = m.driver_camera_image.camera_image
            if ci.logical_id in frames:
                frames[ci.logical_id].append((int(ci.frame_start_us), int(ci.frame_end_us)))
                if int(ci.frame_end_us) in keep:
                    (out / "frames" / ci.logical_id / f"{int(ci.frame_end_us)}.jpg").write_bytes(ci.image_bytes)
                    written += 1
        elif kind == "driver_ego_trajectory":
            for p in m.driver_ego_trajectory.trajectory.poses:
                ego[int(p.timestamp_us)] = PS._pose(p.pose)
                nav.pose(p)
        elif kind == "route_request":
            r = m.route_request.route
            routes.append((int(r.timestamp_us), np.array([[w.x, w.y] for w in r.waypoints], np.float64).reshape(-1, 2)))
            nav.route(r)
        elif kind == "driver_request":
            t = int(m.driver_request.time_now_us)
            ticks.append(t)
            nav.snapshot(t)
        elif kind == "actor_poses":
            t = int(m.actor_poses.timestamp_us)
            for a in m.actor_poses.actor_poses:
                actors.setdefault(a.actor_id, {})[t] = PS._pose(a.actor_pose)
    return meta, gt, ego, ticks, routes, actors, frames, nav.rows, written


def pack_one(asl: str, session: str, t0s: list[int], out_root: str) -> dict:
    out = Path(out_root) / session
    done = out / "meta.json"
    if done.exists():
        m = json.loads(done.read_text())
        if set(m.get("t0s", [])) >= set(t0s):
            return m
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        os.system(f"rm -rf '{tmp}'")
    t_start = time.monotonic()
    keep = {int(t) - k * TICK_US for t in t0s for k in range(4)}
    meta, gt, ego, ticks, routes, actors, frames, nav_rows, written = asyncio.run(read_rollout_frames(Path(asl), tmp, keep))
    ego_t = np.array(sorted(ego), np.int64)
    actor_ids = sorted(a for a in actors if a != "EGO")
    actor_t = np.array(sorted({t for a in actors.values() for t in a}), np.int64)
    A, T = len(actor_ids), len(actor_t)
    axyz = np.full((T, max(A, 1), 3), np.nan, np.float32)
    aq = np.full((T, max(A, 1), 4), np.nan, np.float32)
    tidx = {t: i for i, t in enumerate(actor_t)}
    for j, a in enumerate(actor_ids):
        for t, (xyz, q) in actors[a].items():
            axyz[tidx[t], j], aq[tidx[t], j] = xyz, q
    ego_actor = actors.get("EGO", {})
    route_off = np.cumsum([0] + [len(r[1]) for r in routes]).astype(np.int64)
    np.savez_compressed(
        tmp / "scene.npz",
        gt_t=gt[0], gt_xyz=gt[1], gt_quat=gt[2],
        ego_t=ego_t, ego_xyz=np.array([ego[t][0] for t in ego_t]), ego_quat=np.array([ego[t][1] for t in ego_t]),
        ego_aabb_t=np.array(sorted(ego_actor), np.int64),
        ego_aabb_xyz=np.array([ego_actor[t][0] for t in sorted(ego_actor)]),
        tick_t=np.array(ticks, np.int64),
        nav_t=np.array([r[0] for r in nav_rows], np.int64), nav_text=np.array([r[1] for r in nav_rows]),
        nav_maneuver=np.array([r[2] for r in nav_rows]), nav_phase=np.array([r[3] for r in nav_rows]),
        nav_remaining_m=np.array([r[4] for r in nav_rows], np.float64),
        route_t=np.array([r[0] for r in routes], np.int64), route_off=route_off,
        route_xy=np.concatenate([r[1] for r in routes]) if routes else np.zeros((0, 2)),
        actor_ids=np.array(actor_ids), actor_t=actor_t, actor_xyz=axyz, actor_quat=aq,
        **{f"frames_{c}": np.array(frames[c], np.int64).reshape(-1, 2) for c in PS.CAMERAS},
    )
    missing = [t for t in t0s for c in PS.CAMERAS for k in range(4)
               if not (tmp / "frames" / c / f"{int(t) - k * TICK_US}.jpg").exists()]
    meta.update(version=VERSION, kind="dagger_frame_selective", source_asl=str(asl), session=session,
                t0s=sorted(int(t) for t in t0s), frames_written=written, frames_missing=len(missing),
                n_gt=len(gt[0]), n_ego=len(ego_t), n_ticks=len(ticks), n_actors=A,
                nav_texts=sorted(set(r[1] for r in nav_rows)), pack_s=round(time.monotonic() - t_start, 1))
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
    if out.exists():
        os.system(f"rm -rf '{out}'")
    tmp.rename(out)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--selected-only", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    st = pd.read_parquet(args.states)
    if args.selected_only:
        st = st[st.selected]
    groups = list(st.groupby(["asl", "session_uuid"]))
    t0 = time.time()
    metas, errs = [], []
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(pack_one, asl, su, sorted(g.t0_us.astype(int).unique().tolist()), args.out): asl
                for (asl, su), g in groups}
        for i, f in enumerate(as_completed(futs)):
            try:
                metas.append(f.result())
            except Exception as e:
                errs.append({"asl": futs[f], "error": repr(e)[:300], "tb": traceback.format_exc()[-400:]})
            if (i + 1) % 50 == 0 or i + 1 == len(futs):
                print(f"{i + 1}/{len(futs)} packs, {time.time() - t0:.0f}s", flush=True)
    m = pd.DataFrame(metas)
    print(f"packs {len(m)} (errors {len(errs)}); frames written {int(m.frames_written.sum()) if len(m) else 0}, "
          f"missing {int(m.frames_missing.sum()) if len(m) else 0}")
    if errs:
        pd.DataFrame(errs).to_parquet(Path(args.out) / "pack_errors.parquet")


if __name__ == "__main__":
    main()
