#!/usr/bin/env python3
"""Frame dataset for the time-aware rear / front heads.
For every decision tick of a rows file (training scenes), from the raw rollout.asl: the rear_left / rear_right / front_wide frames ending at
t0 - k x 0.4 s (k = 0..6, so 2.4 s of history), each decoded at 1/2 scale (PIL draft) and stored as a 512 x 288 JPEG (q 88), one folder per
drive (b1 on: 0.2 s x 13); and the truth of every stored frame time from the logged tracks (slim), in the ego frame at that time:
  rear   nearest actor behind in the lane band: gap (m, 99 if none), closing speed (its speed - ours along our heading, m/s)
  front  nearest actor ahead in the lane band: gap, closing speed (ours - its), its speed (m/s)
  ego speed (m/s)
Writes <out>/frames/<session>/<cam>_<t>.jpg, <out>/frames.parquet (session, scene, cam, t, file), <out>/truth.parquet (session, t, ...),
<out>/decisions.parquet (key, session, scene, t0).
    PYTHONPATH=<alpasim src/grpc>:<src/utils> python -I frames_dataset.py --rows R --roots ROOT [...] --out DIR [--workers 8]"""
import argparse, asyncio, glob, io, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
sys.path.insert(0, V)
import hazard_data as HD  # noqa: E402
CAMS = ("camera_rear_left_70fov", "camera_rear_right_70fov", "camera_front_wide_120fov")
CAMS5 = CAMS + ("camera_cross_left_120fov", "camera_cross_right_120fov")      # --cams 5: plus the side cameras (side heads, 22:5x)
SIDE_W = 3.7     # the adjacent lane: LANE <= |dy| < LANE + SIDE_W, nearest |dx| within 15 m
STEP = 200_000; K = 13; W, H = 512, 288    # 23:1x: 0.2 s apart over 2.4 s from b1 on (gcol was made with 0.4 s x 7)
CAMS_USED = [CAMS]


async def read(asl, need):
    from alpasim_utils.logs import async_read_pb_log
    got = {}
    async for m in async_read_pb_log(str(asl)):
        if m.WhichOneof("log_entry") == "driver_camera_image":
            ci = m.driver_camera_image.camera_image; k = (ci.logical_id, int(ci.frame_end_us))
            if k in need: got[k] = bytes(ci.image_bytes)
    return got


def truth(z, t):
    et = z["ego_t"].astype(np.int64); ex = z["ego_xyz"][:, :2].astype(float); yaw = np.unwrap(HD.yaw_of(z["ego_quat"].astype(float)))
    i = int(np.clip(np.searchsorted(et, t), 2, len(et) - 3)); h = np.array([np.cos(yaw[i]), np.sin(yaw[i])]); n = np.array([-h[1], h[0]])
    off = z["rig_to_aabb"][:2].astype(float) if len(z["rig_to_aabb"]) else np.zeros(2)
    c = ex[i] + np.array([[h[0], -h[1]], [h[1], h[0]]]) @ off; vel = (ex[i + 2] - ex[i - 2]) / max((et[i + 2] - et[i - 2]) / 1e6, 1e-3)
    hl = z["ego_aabb"][0] / 2; rear = [99.0, 0.0]; front = [99.0, 0.0, 0.0]; side = {1: [99.0, 9.0, 0.0], -1: [99.0, 9.0, 0.0]}   # left / right: dx, |dy|, rel speed
    for j in range(len(z["act_ids"])):
        k = z["act_idx"] == j; at = z["act_t"][k].astype(np.int64)
        if len(at) < 2 or t < at.min() or t > at.max(): continue
        o = np.argsort(at); at = at[o]; ax = z["act_xyz"][k][o][:, :2].astype(float)
        q = np.array([np.interp(t, at, ax[:, 0]), np.interp(t, at, ax[:, 1])]); d = q - c; dx, dy = d @ h, d @ n
        j0 = max(np.searchsorted(at, t) - 1, 0); j1 = min(j0 + 1, len(at) - 1)
        va = (ax[j1] - ax[j0]) / max((at[j1] - at[j0]) / 1e6, 1e-3) if j1 > j0 else np.zeros(2)
        if HD.LANE <= abs(dy) < HD.LANE + SIDE_W and abs(dx) < 15.0:
            sd = 1 if dy > 0 else -1
            if abs(dx) < abs(side[sd][0]): side[sd] = [float(dx), float(abs(dy)), float((va - vel) @ h)]
        if abs(dy) >= HD.LANE: continue
        gap = abs(dx) - hl - z["act_dims"][j][0] / 2
        if dx < 0 and gap < rear[0]: rear = [gap, float((va - vel) @ h)]
        if dx > 0 and gap < front[0]: front = [gap, float((vel - va) @ h), float(np.hypot(*va))]
    return rear + front + [float(np.hypot(*vel))] + side[1] + side[-1]


def drive(args):
    sess, rows, asl, slim, out = args
    try:
        from PIL import Image
        t0s = [int(t) for t in rows.t0_us]; times = sorted({t - k * STEP for t in t0s for k in range(K)})
        got = asyncio.run(read(asl, {(c, t) for c in CAMS_USED[0] for t in times}))
        d = Path(out) / "frames" / sess; d.mkdir(parents=True, exist_ok=True); fr = []
        for (cam, t), b in got.items():
            im = Image.open(io.BytesIO(b)); im.draft("RGB", (im.size[0] // 2, im.size[1] // 2)); im = im.convert("RGB").resize((W, H), Image.BILINEAR)
            f = d / f"{cam}_{t}.jpg"; im.save(f, quality=88); fr.append((sess, rows.scene_id.iloc[0], cam, t, str(f.relative_to(out))))
        z = np.load(slim); tr = [(sess, t, *truth(z, t)) for t in times]
        return fr, tr
    except Exception as e:
        print(f"skip {sess}: {type(e).__name__}: {str(e)[:160]}", flush=True); return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rows", required=True); ap.add_argument("--roots", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--limit", type=int, default=None); ap.add_argument("--cams", type=int, default=3); a = ap.parse_args()
    CAMS_USED[0] = CAMS5 if a.cams == 5 else CAMS
    R = pd.read_parquet(a.rows); rd = {}
    for r in a.roots:
        for p in glob.glob(f"{r}/c*/rollouts/*/*/rollout.asl"):
            s = os.path.dirname(p)
            if os.path.exists(f"{s}/rollout_slim.npz"): rd[os.path.basename(s)] = (p, f"{s}/rollout_slim.npz")
    jobs = [(s, R.iloc[idx].sort_values("t0_us"), *rd[s], a.out) for s, idx in R.groupby("session_uuid").indices.items() if s in rd]
    if a.limit: jobs = jobs[:a.limit]
    print(f"{len(jobs)} drives, {sum(len(j[1]) for j in jobs)} decisions", flush=True); FR, TR = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, o in enumerate(ex.map(drive, jobs, chunksize=1)):
            if o: FR += o[0]; TR += o[1]
            if (i + 1) % 50 == 0: print(f"{i + 1}/{len(jobs)} drives", flush=True)
    pd.DataFrame(FR, columns=["session", "scene", "cam", "t", "file"]).to_parquet(f"{a.out}/frames.parquet", index=False)
    pd.DataFrame(TR, columns=["session", "t", "rear_gap", "rear_close", "front_gap", "front_close", "front_speed", "ego_speed",
                              "left_dx", "left_dy", "left_rel", "right_dx", "right_dy", "right_rel"]).to_parquet(f"{a.out}/truth.parquet", index=False)
    D = R[R.session_uuid.isin([j[0] for j in jobs])][["key", "session_uuid", "scene_id", "t0_us"]].rename(columns={"session_uuid": "session", "scene_id": "scene", "t0_us": "t0"})
    D.to_parquet(f"{a.out}/decisions.parquet", index=False)
    print(f"wrote {a.out}: {len(FR)} frames, {len(TR)} frame times, {len(D)} decisions", flush=True)


if __name__ == "__main__":
    main()
