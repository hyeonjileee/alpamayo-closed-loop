#!/usr/bin/env python3
"""Vision module (D380): inference cost of a checkpoint on one GPU, driver-like (driver limit 16,384 MiB, the submitted image peaked at 15,968 MiB in its smoke, D374). Raw camera JPEGs from a rollout.asl are fed as in the
driver; 20 predict() calls 1.6 s apart after a warm-up. Reports what nvidia-smi would see grow (the caching allocator's reserved memory and the
whole process), the peak allocated, and the time split.
    python vm_bench.py --ckpt CKPT --asl rollout.asl [--chunk 5] [--repo DINOV3_REPO --weights DINOV3_WEIGHTS]"""
import argparse, os, subprocess, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vm_spec as SP
from vm_rt import VisionModule
from vm_logread import read_log


def smi_mib():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return sum(int(l.split(",")[1]) for l in out.strip().splitlines() if l and int(l.split(",")[0]) == os.getpid())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--asl", required=True); ap.add_argument("--chunk", type=int, default=5)
    ap.add_argument("--repo", required=True); ap.add_argument("--weights", required=True); a = ap.parse_args()
    fr = {}
    for m in read_log(a.asl):
        if m.WhichOneof("log_entry") == "driver_camera_image":
            ci = m.driver_camera_image.camera_image
            if ci.logical_id in SP.CAMS:
                fr.setdefault(int(ci.frame_end_us), []).append((ci.logical_id, bytes(ci.image_bytes)))
    ts = sorted(fr)
    torch.zeros(1, device="cuda"); torch.cuda.synchronize(); smi0 = smi_mib(); r0 = torch.cuda.memory_reserved()
    vm = VisionModule(a.ckpt, a.repo, a.weights, chunk=a.chunk); torch.cuda.synchronize()
    w_alloc = torch.cuda.memory_allocated(); smi_w = smi_mib()
    times, det, peaks = [], [], []; next_t = ts[0] + 2_500_000; n = 0
    for t in ts:
        for c, b in fr[t]:
            vm.feed("b", c, t, b)
        if t >= next_t:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); m0 = torch.cuda.memory_allocated()
            t0 = time.perf_counter(); o = vm.predict("b", 8.0); torch.cuda.synchronize(); dt = time.perf_counter() - t0
            if o is not None:
                times.append(dt); det.append(o["ms_detail"]); peaks.append(torch.cuda.max_memory_allocated() - m0); n += 1
            next_t = t + 1_600_000
    smi1 = smi_mib(); r1 = torch.cuda.memory_reserved()
    ck = torch.load(a.ckpt, map_location="cpu")["args"]
    print(f"ckpt {a.ckpt} (hires {bool(ck.get('hires'))}, ft_blocks {ck.get('ft_blocks')}, chunk {a.chunk}); {n} predicts")
    print(f"  GPU memory: weights {w_alloc / 2**20:.0f} MiB allocated; predict peak +{max(peaks) / 2**20:.0f} MiB allocated; "
          f"allocator reserved {(r1 - r0) / 2**20:.0f} MiB; whole process (nvidia-smi) {smi0} -> {smi1} MiB (+{smi1 - smi0} MiB over a bare CUDA context)")
    k = list(det[0]); med = {x: float(np.median([d[x] for d in det[1:]])) for x in k}
    print(f"  time per predict: median {np.median(times[1:]) * 1000:.0f} ms, p90 {np.quantile(times[1:], 0.9) * 1000:.0f} ms; split (median) {med}")


if __name__ == "__main__":
    main()
