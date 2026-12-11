#!/usr/bin/env python3
"""DINOv2-small instead of ResNet18 for the camera vectors? (D325 test). Same frames and preprocessing idea as rear_embed.py (full JPEG decode -> bilinear resize with antialias, here to
224 x 392 = 16 x 28 patches of 14 px -> ImageNet normalisation), frozen facebook/dinov2-small (22 M parameters, transformers 4.57 as in
the driver image); kept per image: the CLS token (384) and the patch tokens averaged on a 2 x 3 grid (6 x 384).
    python -I dino_embed.py --rows vf/rows_w05.parquet --out vf/rear_dino_w05.npz [--front] [--threads 8]"""
import argparse, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch
from torchvision.io import decode_jpeg, read_file
REAR = ("camera_rear_left_70fov", "camera_rear_right_70fov")
FRONT = ("camera_front_wide_120fov", "camera_front_tele_30fov", "camera_cross_left_120fov", "camera_cross_right_120fov")
H, W = 224, 392
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load(path):
    x = decode_jpeg(read_file(path))
    return torch.nn.functional.interpolate(x[None].float() / 255.0, size=(H, W), mode="bilinear", antialias=True, align_corners=False)[0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rows", required=True); ap.add_argument("--out", required=True); ap.add_argument("--front", action="store_true")
    ap.add_argument("--threads", type=int, default=8); ap.add_argument("--batch", type=int, default=8); a = ap.parse_args()
    from transformers import AutoModel
    torch.set_num_threads(a.threads); net = AutoModel.from_pretrained("facebook/dinov2-small").eval()
    cams = FRONT if a.front else REAR; R = pd.read_parquet(a.rows); t_start = time.time()
    cls = np.zeros((len(R), len(cams), 384), np.float16); grid = np.zeros((len(R), len(cams), 1, 6 * 384), np.float16); ok = np.zeros(len(R), bool)
    paths = [[f"{r.pack}/frames/{c}/{int(r.t0_us)}.jpg" for c in cams] for r in R.itertuples()]
    with ThreadPoolExecutor(8) as ex:
        for s in range(0, len(R), a.batch):
            idx = list(range(s, min(s + a.batch, len(R)))); flat = [p for i in idx for p in paths[i]]
            try:
                imgs = list(ex.map(load, flat))
            except Exception as e:
                print("skip batch", s, repr(e)[:120], flush=True); continue
            x = (torch.stack(imgs) - MEAN) / STD
            with torch.inference_mode():
                h = net(pixel_values=x).last_hidden_state                       # n x (1 + 16 x 28) x 384
            c = h[:, 0]; p = h[:, 1:].reshape(len(flat), H // 14, W // 14, -1).permute(0, 3, 1, 2)
            g = torch.nn.functional.adaptive_avg_pool2d(p, (2, 3)).flatten(1)
            cls[idx] = c.view(len(idx), len(cams), -1).numpy(); grid[idx] = g.view(len(idx), len(cams), 1, -1).numpy(); ok[idx] = True
            if (s // a.batch) % 50 == 0:
                print(f"{s + len(idx)}/{len(R)} decisions, {(time.time() - t_start) / (s + len(idx)):.3f} s/decision", flush=True)
    np.savez_compressed(a.out, key=R.key.to_numpy(), ok=ok, cls=cls, grid=grid, cams=np.array(cams))
    print(f"wrote {a.out}: {ok.sum()} of {len(R)} decisions, {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
