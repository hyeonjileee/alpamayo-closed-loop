#!/usr/bin/env python3
"""Step 4-① part 1: turn GT-follow rollouts into per-scene packs for training.

One pass over each rollout.asl writes a directory with everything a training
state needs, in a form that can be read at random during training:

  <out>/<scene_id>/
    frames/<camera>/<frame_end_us>.jpg   the 4 model cameras, JPEG as rendered
                                          (the submission driver has no
                                          rectification config, so the model sees
                                          the decoded JPEG as is)
    scene.npz                             poses, routes, nav decisions, actors
    meta.json                             provenance and counts

What goes into scene.npz:
  gt_t, gt_xyz, gt_quat     recorded GT rig trajectory (labels come from here)
  ego_t, ego_xyz, ego_quat  rig poses the driver received (submit_egomotion_observation);
                            history is built from these, as build_ego_history does
  tick_t                    drive-request times (time_now_us)
  nav_t, nav_text, nav_*    route_nav decision at every tick, reproduced by replaying
                            the same pose and route messages into a SessionNavigator
                            (same code as the image's /app/jm_b858q3/route_nav)
  route_t, route_off, route_xy   route polylines (rig frame) per tick, ragged
  actor_ids, actor_t, actor_xyz, actor_quat, actor_mask   every actor's pose per tick

Selecting states, tags and CoC generation are later passes over these packs.

    python pack_scenes.py --rollouts <SFT_ROOT>/gtfollow_off --out <SFT_ROOT>/packs/off --workers 12
    python pack_scenes.py --verify-nav <closed-loop rollout.asl> <b858-q3-audit.jsonl> <adaptive-cache.jsonl>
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

sys.path.insert(0, "<SFT_ROOT>/analysis/qsel/route_guard/deploy_guard")  # qsel 10-22 gdagger copy: HYBRID route_nav (= image hyb_lond50_gon) instead of the repo v6b

CAMERAS = ("camera_cross_left_120fov", "camera_front_wide_120fov",
           "camera_cross_right_120fov", "camera_front_tele_30fov")
VERSION = 1


def _pose(p):
    return ([p.vec.x, p.vec.y, p.vec.z], [p.quat.x, p.quat.y, p.quat.z, p.quat.w])


class NavReplay:
    """Feed pose/route messages in log order; snapshot at drive times."""

    def __init__(self):
        from route_nav.engine import SessionNavigator
        from route_nav.adapters.service import pose2d_from_proto, route_observation_from_proto
        self.nav = SessionNavigator()
        self.pose2d, self.route_obs = pose2d_from_proto, route_observation_from_proto
        self.rows = []

    def pose(self, pose_at_time):
        self.nav.submit_pose(self.pose2d(pose_at_time))

    def route(self, route):
        self.nav.submit_route(self.route_obs(route))

    def snapshot(self, t_us: int):
        d = self.nav.snapshot(int(t_us))
        self.rows.append((int(t_us), d.nav_text, d.maneuver.value if d.maneuver else "",
                          d.phase.value if d.phase else "",
                          np.nan if d.remaining_distance_m is None else float(d.remaining_distance_m)))
        return d.nav_text


async def read_rollout(asl: Path, out: Path | None):
    from alpasim_utils.logs import async_read_pb_log
    gt = None
    meta = {}
    ego, ticks, routes, actors, frames = {}, [], [], {}, {c: [] for c in CAMERAS}
    nav = NavReplay()
    if out is not None:
        for c in CAMERAS:
            (out / "frames" / c).mkdir(parents=True, exist_ok=True)
    async for m in async_read_pb_log(str(asl)):
        kind = m.WhichOneof("log_entry")
        if kind == "rollout_metadata":
            md = m.rollout_metadata
            traj = md.ego_rig_recorded_ground_truth_trajectory.poses
            gt = (np.array([p.timestamp_us for p in traj], np.int64),
                  np.array([_pose(p.pose)[0] for p in traj], np.float64),
                  np.array([_pose(p.pose)[1] for p in traj], np.float64))
            meta.update(scene_id=md.session_metadata.scene_id,
                        rig_to_aabb_x=float(md.transform_ego_coords_rig_to_aabb.vec.x),
                        force_gt_duration_us=int(md.force_gt_duration))
        elif kind == "driver_camera_image":
            ci = m.driver_camera_image.camera_image
            if ci.logical_id in frames:
                frames[ci.logical_id].append((int(ci.frame_start_us), int(ci.frame_end_us)))
                if out is not None:
                    (out / "frames" / ci.logical_id / f"{int(ci.frame_end_us)}.jpg").write_bytes(ci.image_bytes)
        elif kind == "driver_ego_trajectory":
            for p in m.driver_ego_trajectory.trajectory.poses:
                ego[int(p.timestamp_us)] = _pose(p.pose)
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
                actors.setdefault(a.actor_id, {})[t] = _pose(a.actor_pose)
    return meta, gt, ego, ticks, routes, actors, frames, nav.rows


def pack_one(asl: str, out_root: str, render: str) -> dict:
    asl = Path(asl)
    scene = asl.parent.parent.name
    out = Path(out_root) / scene
    done = out / "meta.json"
    if done.exists():
        return json.loads(done.read_text())
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        os.system(f"rm -rf '{tmp}'")
    t0 = time.monotonic()
    meta, gt, ego, ticks, routes, actors, frames, nav_rows = asyncio.run(read_rollout(asl, tmp))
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
        **{f"frames_{c}": np.array(frames[c], np.int64).reshape(-1, 2) for c in CAMERAS},
    )
    meta.update(version=VERSION, render=render, source_asl=str(asl), n_gt=len(gt[0]), n_ego=len(ego_t),
                n_ticks=len(ticks), n_actors=A, frames={c: len(frames[c]) for c in CAMERAS},
                nav_texts=sorted(set(r[1] for r in nav_rows)), pack_s=round(time.monotonic() - t0, 1))
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
    tmp.rename(out)
    return meta


def verify_nav(asl: str, audit: str, cache: str) -> int:
    """Replay a B858 closed-loop rollout and compare the reconstructed nav text with
    the one the driver actually put in its prompt at every inference."""
    _, _, _, ticks, _, _, _, rows = asyncio.run(read_rollout(Path(asl), None))
    by_t = {r[0]: r[1] for r in rows}
    session = Path(asl).parent.name  # rollout uuid == driver session uuid
    used = [r for r in map(json.loads, open(cache)) if r.get("source") == "inference"
            and r.get("session_uuid") == session]
    inf = [r for r in map(json.loads, open(audit)) if r.get("event") == "inference"
           and r.get("session_uuid") == session]
    ok = 0
    for u, a in zip(used, inf):
        mine = by_t.get(int(u["sim_time_us"]))  # route_nav snapshots at the job time = sim_time_us
        want = a["prompt"]["nav_text"]
        ok += mine == want
        if mine != want:
            print("MISMATCH", u["query_time_us"], repr(mine), repr(want))
    print(f"nav match {ok}/{min(len(used), len(inf))}; texts seen {sorted(set(by_t.values()))}")
    return 0 if ok == min(len(used), len(inf)) and ok > 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--render", default="off")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--verify-nav", nargs=3, metavar=("ASL", "AUDIT", "CACHE"))
    args = ap.parse_args()
    if args.verify_nav:
        return verify_nav(*args.verify_nav)
    asls = sorted(str(p) for root in args.rollouts for p in root.glob("c*/rollouts/*/*/rollout.asl"))
    seen, uniq = set(), []
    for a in asls:  # one rollout per scene
        s = Path(a).parent.parent.name
        if s not in seen:
            seen.add(s)
            uniq.append(a)
    if args.limit:
        uniq = uniq[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / "pack.log").open("a")
    t0, n, bad = time.monotonic(), 0, 0
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(pack_one, a, str(args.out), args.render): a for a in uniq}
        for f in as_completed(futs):
            n += 1
            try:
                m = f.result()
                print(json.dumps({"scene": m["scene_id"], "s": m.get("pack_s"), "frames": m["frames"],
                                  "nav": m["nav_texts"]}), file=log, flush=True)
            except Exception:
                bad += 1
                print(json.dumps({"asl": futs[f], "error": traceback.format_exc()[-800:]}), file=log, flush=True)
            if n % 50 == 0:
                print(f"{n}/{len(uniq)} packed, {bad} errors, {time.monotonic() - t0:.0f}s", flush=True)
    print(f"done {n}/{len(uniq)}, {bad} errors, {time.monotonic() - t0:.0f}s")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
