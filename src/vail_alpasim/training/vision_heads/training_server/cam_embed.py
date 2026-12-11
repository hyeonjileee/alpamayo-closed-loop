#!/usr/bin/env python3
"""Rear-camera (or, with --front, front / side camera) vectors for the value function (D312/D313). For every decision tick of a rows file (build_rows.py), the 2 rear cameras (rear_left/right_70fov) x the last 4 frames
(t0 - 0.3 .. t0, as the VLM's context) from the 6-camera packs, encoded the way the driver will do it at the decision tick (D313:
JPEG decode at full resolution -> bilinear resize with antialias to 224 x 384 -> ImageNet normalisation -> ResNet18 trunk, ImageNet
weights, frozen). Kept per frame: the global average of layer4 (512) and a 2 x 3 grid average of layer4 (6 x 512, where in the
image the car is). CPU only.
    python -I rear_embed.py --rows vf/rows_w05.parquet --out vf/rear_w05.npz [--threads 16]"""
import argparse, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch, torchvision
from torchvision.io import decode_jpeg, read_file
CAMS = ("camera_rear_left_70fov", "camera_rear_right_70fov"); NF = 4; TICK = 100_000; H, W = 224, 384
FRONT = ("camera_front_wide_120fov", "camera_front_tele_30fov", "camera_cross_left_120fov", "camera_cross_right_120fov")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def trunk():
    m = torchvision.models.resnet18(weights="IMAGENET1K_V1").eval()
    return torch.nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4)


def load(path):
    x = decode_jpeg(read_file(path))                                          # uint8 3 x 1080 x 1920
    return torch.nn.functional.interpolate(x[None].float() / 255.0, size=(H, W), mode="bilinear", antialias=True, align_corners=False)[0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rows", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=16); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--front", action="store_true", help="the 4 front / side cameras, latest frame only (D324 test: CNN scene features instead of the VLM hidden)")
    a = ap.parse_args()
    global CAMS, NF
    if a.front: CAMS, NF = FRONT, 1
    torch.set_num_threads(a.threads); R = pd.read_parquet(a.rows); net = trunk(); t_start = time.time()
    g = np.zeros((len(R), len(CAMS), NF, 512), np.float16); grid = np.zeros((len(R), len(CAMS), NF, 6 * 512), np.float16)
    ok = np.zeros(len(R), bool)
    paths = [[[f"{r.pack}/frames/{c}/{int(r.t0_us) - k * TICK}.jpg" for k in range(NF)] for c in CAMS] for r in R.itertuples()]
    with ThreadPoolExecutor(8) as ex:
        for s in range(0, len(R), a.batch):
            idx = list(range(s, min(s + a.batch, len(R)))); flat = [p for i in idx for cam in paths[i] for p in cam]
            try:
                imgs = list(ex.map(load, flat))
            except Exception as e:
                print("skip batch", s, repr(e)[:120], flush=True); continue
            x = (torch.stack(imgs) - MEAN) / STD
            with torch.inference_mode():
                f = net(x)                                                    # n x 512 x 7 x 12
            gg = f.mean((2, 3)); gr = torch.nn.functional.adaptive_avg_pool2d(f, (2, 3)).flatten(1)
            gg = gg.view(len(idx), len(CAMS), NF, -1).numpy(); gr = gr.view(len(idx), len(CAMS), NF, -1).numpy()
            g[idx], grid[idx], ok[idx] = gg, gr, True
            if (s // a.batch) % 25 == 0:
                print(f"{s + len(idx)}/{len(R)} decisions, {(time.time() - t_start) / (s + len(idx)):.3f} s/decision", flush=True)
    np.savez_compressed(a.out, key=R.key.to_numpy(), ok=ok, glob=g, grid=grid, cams=np.array(CAMS))
    print(f"wrote {a.out}: {ok.sum()} of {len(R)} decisions, {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
