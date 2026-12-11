#!/usr/bin/env python3
"""Rear camera features at spaced frames.
For every decision tick of a rows file, straight from the raw rollout.asl (no JPEG files written): the ResNet18 layer4 2 x 3 grid (the
deployed RearEncoder trunk) of the rear_left / rear_right frames ending at t0 - k x 0.1 s, k in OFFS (0 4 8 12 16 24: both a 0.4 s and a
0.8 s spacing of 4 frames), the image made two ways:
  A  full JPEG decode + antialias resize to 224 x 384 (the deployed path, ~25 ms per image on the CPU)
  B  JPEG decoded at 1/4 scale (PIL draft = libjpeg DCT scaling, 480 x 270) + antialias resize to 224 x 384 (the fast path to test)
plus the front_wide_120fov frame at t0 (A, for a front head) and its 2 x 3 grid.
    PYTHONPATH=<alpasim src/grpc>:<src/utils> python -I rear_spaced.py --rows R --roots ROOT [...] --out OUT.npz [--workers 8]"""
import argparse, asyncio, glob, io, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
REAR = ("camera_rear_left_70fov", "camera_rear_right_70fov"); FRONT = "camera_front_wide_120fov"
OFFS = (0, 4, 8, 12, 16, 24); TICK = 100_000; H, W = 224, 384
_NET = [None]


def net():
    if _NET[0] is None:
        import torch, torchvision
        torch.set_num_threads(2)
        m = torchvision.models.resnet18(); m.load_state_dict(torch.load(V + "ctx/resnet18-f37072fd.pth", map_location="cpu"))
        _NET[0] = torch.nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4).eval()
    return _NET[0]


def images(b):
    import torch
    from PIL import Image
    from torchvision.io import decode_jpeg
    xa = decode_jpeg(torch.frombuffer(bytearray(b), dtype=torch.uint8))
    ia = torch.nn.functional.interpolate(xa[None].float() / 255.0, size=(H, W), mode="bilinear", antialias=True, align_corners=False)[0]
    im = Image.open(io.BytesIO(b)); im.draft("RGB", (im.size[0] // 4, im.size[1] // 4)); im = im.convert("RGB")
    xb = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)
    ib = torch.nn.functional.interpolate(xb[None].float() / 255.0, size=(H, W), mode="bilinear", antialias=True, align_corners=False)[0]
    return ia, ib


def feats(batch):
    import torch
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    with torch.inference_mode():
        f = torch.nn.functional.adaptive_avg_pool2d(net()((torch.stack(batch) - mean) / std), (2, 3)).flatten(1)
    return f.numpy().astype(np.float16)


async def read(asl, need):
    from alpasim_utils.logs import async_read_pb_log
    got = {}
    async for m in async_read_pb_log(str(asl)):
        if m.WhichOneof("log_entry") == "driver_camera_image":
            ci = m.driver_camera_image.camera_image; k = (ci.logical_id, int(ci.frame_end_us))
            if k in need: got[k] = bytes(ci.image_bytes)
    return got


def drive(args):
    sess, rows, asl = args
    try:
        t0s = [int(t) for t in rows.t0_us]
        need = {(c, t - o * TICK) for t in t0s for c in REAR for o in OFFS} | {(FRONT, t) for t in t0s}
        got = asyncio.run(read(asl, need)); keys = sorted(got)
        FA, FB = {}, {}
        for i in range(0, len(keys), 8):
            ks = keys[i:i + 8]; ims = [images(got[k]) for k in ks]
            fa = feats([a for a, _ in ims]); fb = feats([b for _, b in ims])
            for j, k in enumerate(ks): FA[k], FB[k] = fa[j], fb[j]
        n = len(t0s); ga = np.zeros((n, 2, len(OFFS), 3072), np.float16); gb = np.zeros_like(ga); ok = np.zeros((n, 2, len(OFFS)), bool)
        fr = np.zeros((n, 3072), np.float16); fok = np.zeros(n, bool)
        for i, t in enumerate(t0s):
            for c, cam in enumerate(REAR):
                for o, off in enumerate(OFFS):
                    k = (cam, t - off * TICK)
                    if k in FA: ga[i, c, o], gb[i, c, o], ok[i, c, o] = FA[k], FB[k], True
            if (FRONT, t) in FA: fr[i], fok[i] = FA[(FRONT, t)], True
        return list(rows.key), ga, gb, ok, fr, fok
    except Exception as e:
        print(f"skip {sess}: {type(e).__name__}: {str(e)[:160]}", flush=True); return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rows", required=True); ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    R = pd.read_parquet(a.rows); rd = {}
    for r in a.roots:
        for d in glob.glob(f"{r}/c*/rollouts/*/*/rollout.asl"): rd[os.path.basename(os.path.dirname(d))] = d
    jobs = [(s, R.iloc[idx].sort_values("t0_us"), rd[s]) for s, idx in R.groupby("session_uuid").indices.items() if s in rd]
    if a.limit: jobs = jobs[:a.limit]
    print(f"{len(jobs)} drives, {sum(len(j[1]) for j in jobs)} decisions", flush=True)
    out = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, o in enumerate(ex.map(drive, jobs, chunksize=1)):
            if o is not None: out.append(o)
            if (i + 1) % 20 == 0: print(f"{i + 1}/{len(jobs)} drives", flush=True)
    cat = lambda j: np.concatenate([o[j] for o in out])
    np.savez(a.out, key=np.array(sum([o[0] for o in out], [])), gridA=cat(1), gridB=cat(2), ok=cat(3), front=cat(4), front_ok=cat(5), offs=np.array(OFFS), cams=np.array(REAR))
    print(f"wrote {a.out}: {len(cat(1))} decisions; rear frames present {cat(3).mean():.1%}, front {cat(5).mean():.1%}", flush=True)


if __name__ == "__main__":
    main()
