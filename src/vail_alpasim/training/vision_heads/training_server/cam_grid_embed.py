#!/usr/bin/env python3
"""Front / side camera grids for the value function: rear_embed.py's encoding (full-resolution JPEG -> bilinear antialias resize 224 x 384 -> ImageNet normalisation ->
frozen ResNet18 layer4 -> 2 x 3 grid average, 6 x 512) for camera_front_wide_120fov, camera_cross_left_120fov, camera_cross_right_120fov,
latest frame only (the value function uses the latest grid, as vf_features.rear_raw). CPU only.
    python -I cam_grid_embed.py --rows vf/rows_gcol.parquet --out vf/fsgrid_gcol.npz [--threads 8]"""
import argparse, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rear_embed as RE  # noqa: E402
CAMS = ("camera_front_wide_120fov", "camera_cross_left_120fov", "camera_cross_right_120fov")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rows", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8); ap.add_argument("--batch", type=int, default=16); a = ap.parse_args()
    torch.set_num_threads(a.threads); R = pd.read_parquet(a.rows); net = RE.trunk(); t_start = time.time()
    grid = np.zeros((len(R), len(CAMS), 6 * 512), np.float16); ok = np.zeros(len(R), bool)
    paths = [[f"{r.pack}/frames/{c}/{int(r.t0_us)}.jpg" for c in CAMS] for r in R.itertuples()]
    with ThreadPoolExecutor(a.threads) as ex:
        for s in range(0, len(R), a.batch):
            idx = list(range(s, min(s + a.batch, len(R)))); flat = [p for i in idx for p in paths[i]]
            try:
                imgs = list(ex.map(RE.load, flat))
            except Exception as e:
                print("skip batch", s, repr(e)[:120], flush=True); continue
            x = (torch.stack(imgs) - RE.MEAN) / RE.STD
            with torch.inference_mode():
                f = net(x)
            gr = torch.nn.functional.adaptive_avg_pool2d(f, (2, 3)).flatten(1).view(len(idx), len(CAMS), -1).numpy()
            grid[idx], ok[idx] = gr, True
            if (s // a.batch) % 50 == 0:
                print(f"{s + len(idx)}/{len(R)} decisions, {(time.time() - t_start) / (s + len(idx)):.3f} s/decision", flush=True)
    np.savez_compressed(a.out, key=R.key.to_numpy(), ok=ok, grid=grid, cams=np.array(CAMS))
    print(f"wrote {a.out}: {ok.sum()} of {len(R)} decisions, {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
