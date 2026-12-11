#!/usr/bin/env python3
"""Driver-like cost of the light_crop.py classifier (LIGHT_CROP_RULES.md): raw 1920x1080 tele / wide JPEGs from a rollout.asl -> decode +
PIL bilinear resize to 512x288 + top-60 % crop (CPU), then one forward on the GPU (bf16 autocast, batch 1). Reports the whole-process
GPU memory over a bare CUDA context (nvidia-smi), the model's parameter memory, the GPU forward time and the CPU preprocessing time
(median / p90 of 60 calls after 10 warm-up). Driver limits: 16,384 MiB (v6 + step 1 max 16,186 MiB), inference time +<= 2 % of ~3.07 s.
    CUDA_VISIBLE_DEVICES=g python light_crop_bench.py --ckpt DIR/best.pt --asl rollout.asl"""
import argparse, io, os, subprocess, sys, time
import numpy as np, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import light_crop as LC  # noqa: E402
from light_frames_extract import read_log  # noqa: E402


def smi():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return sum(int(l.split(",")[1]) for l in out.strip().splitlines() if l and int(l.split(",")[0]) == os.getpid())


def prep(b):
    im = Image.open(io.BytesIO(b)).convert("RGB").resize((512, 288), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(im, dtype=np.uint8)[:LC.H_CROP].copy()).permute(2, 0, 1).float() / 255.0
    return (x - LC.MEAN) / LC.STD


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--asl", required=True); a = ap.parse_args()
    imgs = {}; n = 0
    for m in read_log(a.asl):
        if m.WhichOneof("log_entry") == "driver_camera_image":
            ci = m.driver_camera_image.camera_image
            if ci.logical_id in ("camera_front_tele_30fov", "camera_front_wide_120fov"):
                imgs.setdefault(ci.logical_id, []).append(bytes(ci.image_bytes)); n += 1
        if n > 200: break
    torch.zeros(1, device="cuda"); torch.cuda.synchronize(); m0 = smi()
    model, cams = LC.load_model(a.ckpt); torch.cuda.synchronize(); m1 = smi()
    pmib = sum(p.numel() * p.element_size() for p in model.parameters()) / 2**20
    tt, tc = [], []; T = imgs["camera_front_tele_30fov"]; W = imgs["camera_front_wide_120fov"]
    with torch.no_grad():
        for i in range(70):
            c0 = time.perf_counter(); xs = [prep(T[i % len(T)])] + ([prep(W[i % len(W)])] if "w" in cams else []); x = torch.stack(xs)[None]
            c1 = time.perf_counter(); torch.cuda.synchronize(); g0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = torch.softmax(model(x.cuda()).float(), -1)
            torch.cuda.synchronize(); g1 = time.perf_counter()
            if i >= 10: tc.append((c1 - c0) * 1e3); tt.append((g1 - g0) * 1e3)
    m2 = smi(); peak = torch.cuda.max_memory_allocated() / 2**20
    print(f"ckpt {a.ckpt} cams {cams}: params {pmib:.1f} MiB; whole process over bare context: after load +{m1 - m0} MiB, after 60 calls +{m2 - m0} MiB; "
          f"peak allocated {peak:.0f} MiB; GPU forward median {np.median(tt):.2f} ms p90 {np.percentile(tt, 90):.2f}; CPU decode+resize+crop median "
          f"{np.median(tc):.1f} ms p90 {np.percentile(tc, 90):.1f}")


if __name__ == "__main__":
    main()
