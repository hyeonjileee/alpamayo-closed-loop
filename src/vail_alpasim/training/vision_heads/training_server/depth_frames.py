#!/usr/bin/env python3
"""Metric depth of every frame of a frames_dataset.py folder: Depth Anything V2 Metric Outdoor Small (24.8 M, metres) on the 512 x 288 JPEG resized to 448 x 252, the depth map
kept at 1/4 size (63 x 112, fp16) for the time-aware heads. CPU workers (2 threads each).
    python -I depth_frames.py <frames dir> <out.npz> [--workers 16]"""
import argparse, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
RID = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"; H, W = 252, 448
_M = [None]


def work(args):
    data, files = args
    import torch
    from PIL import Image
    from transformers import AutoModelForDepthEstimation
    torch.set_num_threads(2)
    if _M[0] is None: _M[0] = AutoModelForDepthEstimation.from_pretrained(RID).eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    out = np.zeros((len(files), 63, 112), np.float16)
    for b in range(0, len(files), 8):
        x = torch.stack([torch.from_numpy(np.asarray(Image.open(os.path.join(data, f)).convert("RGB").resize((W, H), Image.BILINEAR)).copy()).permute(2, 0, 1) for f in files[b:b + 8]]).float() / 255.0
        with torch.inference_mode():
            d = _M[0](pixel_values=(x - mean) / std).predicted_depth[:, None]
            out[b:b + 8] = torch.nn.functional.adaptive_avg_pool2d(d, (63, 112))[:, 0].numpy()
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("out"); ap.add_argument("--workers", type=int, default=16); a = ap.parse_args()
    FR = pd.read_parquet(f"{a.data}/frames.parquet"); files = list(FR.file); parts = np.array_split(np.arange(len(files)), a.workers * 8)
    res = [None] * len(parts)
    with ProcessPoolExecutor(a.workers) as ex:
        for i, o in enumerate(ex.map(work, [(a.data, [files[j] for j in p]) for p in parts])):
            res[i] = o
            if (i + 1) % 16 == 0: print(f"{i + 1}/{len(parts)} parts", flush=True)
    D = np.concatenate(res); np.savez(a.out, depth=D, session=FR.session.to_numpy(), cam=FR.cam.to_numpy(), t=FR.t.to_numpy())
    print(f"wrote {a.out}: {D.shape}, median depth {float(np.median(D)):.1f} m", flush=True)


if __name__ == "__main__":
    main()
