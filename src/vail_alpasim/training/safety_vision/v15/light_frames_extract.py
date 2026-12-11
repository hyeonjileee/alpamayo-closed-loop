#!/usr/bin/env python3
"""Front tele 30fov + front wide 120fov frames for the light-rule screens (LIGHT_CROP_RULES.md), from rollout.asl: at every 4th
driver_request (the 0.4 s vision cadence, tick 0, 4, 8, ... as the module tables) the latest image of each camera with frame_end <= the
request time, resized to 512x288 (PIL bilinear) and saved as JPEG q88 - exactly as dg6_extract.py made the training frames.
Runs locally or on the remote (needs PIL + alpasim_grpc only). Input: a text file of rollout.asl paths. Output: OUT/<session>/<cam>_<t>.jpg
and OUT/index.parquet|csv (scene, session, tick, t_now_us, tele, wide).
    python light_frames_extract.py ASL_LIST OUT_DIR [--workers 6]"""
import argparse, csv, io, mmap, os, struct, sys
from concurrent.futures import ProcessPoolExecutor
from PIL import Image

CAMS = ("camera_front_tele_30fov", "camera_front_wide_120fov")


def read_log(path):
    from alpasim_grpc.v0.logging_pb2 import LogEntry
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        i, n = 0, len(mm)
        while i + 4 <= n:
            (size,) = struct.unpack(">L", mm[i:i + 4]); i += 4
            if i + size > n: break
            yield LogEntry.FromString(mm[i:i + size]); i += size


def job(args):
    asl, out = args
    parts = asl.split("/"); sess = parts[-2]; scene = parts[-3]
    od = os.path.join(out, sess); os.makedirs(od, exist_ok=True)
    latest = {}; tick = -1; rows = []
    try:
        for m in read_log(asl):
            k = m.WhichOneof("log_entry")
            if k == "driver_camera_image":
                ci = m.driver_camera_image.camera_image
                if ci.logical_id in CAMS: latest[ci.logical_id] = (int(ci.frame_end_us), bytes(ci.image_bytes))
            elif k == "driver_request":
                tick += 1
                if tick % 4: continue
                t = int(m.driver_request.time_now_us)
                if not all(c in latest for c in CAMS): continue
                paths = []
                for c in CAMS:
                    p = os.path.join(od, f"{c}_{t}.jpg")
                    if not os.path.exists(p):
                        im = Image.open(io.BytesIO(latest[c][1])).convert("RGB").resize((512, 288), Image.BILINEAR); im.save(p, format="JPEG", quality=88)
                    paths.append(p)
                rows.append((scene, sess, tick, t, paths[0], paths[1]))
    except Exception as e:
        print("failed", asl, e, flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("lst"); ap.add_argument("out"); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    asls = [l.split()[0] for l in open(a.lst) if l.strip()]
    os.makedirs(a.out, exist_ok=True); allr = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(job, [(x, a.out) for x in asls])):
            allr += r; print(f"{i + 1}/{len(asls)} {len(r)} ticks", flush=True)
    with open(os.path.join(a.out, "index.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["scene", "session", "tick", "t_now_us", "tele", "wide"]); w.writerows(allr)
    print("DONE", len(allr))


if __name__ == "__main__":
    sys.exit(main())
