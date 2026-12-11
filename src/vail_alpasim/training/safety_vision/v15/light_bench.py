#!/usr/bin/env python3
"""Inference cost of the traffic-light head (light_train.py) on top of vision v1.4, driver-like as vm_bench.py: raw camera JPEGs of a
rollout.asl fed to vm_rt.VisionModule(v1.4), 20 predict() calls 1.6 s apart after a warm-up, in one process alternately WITHOUT and WITH
the light head (the v1.4 decoder's decode() wrapped so the head also runs on the same camera memory inside predict). Reports per arm the
median / p90 time per predict, the peak allocated during predict, the allocator's reserved memory and the whole process (nvidia-smi), and
the head's parameter memory. Driver limits: 16,384 MiB (driver max 16,186 MiB in v6 + step 1), inference time +<= 2 %.
    CUDA_VISIBLE_DEVICES=g python light_bench.py --ckpt vm_v1.4.pt --head RUN/best.pt --asl rollout.asl --repo R --weights W"""
import argparse, os, subprocess, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vm_spec as SP  # noqa: E402
from vm_rt import VisionModule  # noqa: E402
from vm_logread import read_log  # noqa: E402
from light_train import LightHead  # noqa: E402


def smi_mib():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return sum(int(l.split(",")[1]) for l in out.strip().splitlines() if l and int(l.split(",")[0]) == os.getpid())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--head", required=True); ap.add_argument("--asl", required=True)
    ap.add_argument("--repo", required=True); ap.add_argument("--weights", required=True); ap.add_argument("--rounds", type=int, default=2); a = ap.parse_args()
    fr = {}
    for m in read_log(a.asl):
        if m.WhichOneof("log_entry") == "driver_camera_image":
            ci = m.driver_camera_image.camera_image
            if ci.logical_id in SP.CAMS:
                fr.setdefault(int(ci.frame_end_us), []).append((ci.logical_id, bytes(ci.image_bytes)))
    ts = sorted(fr)
    torch.zeros(1, device="cuda"); torch.cuda.synchronize(); smi0 = smi_mib()
    vm = VisionModule(a.ckpt, a.repo, a.weights, chunk=5); torch.cuda.synchronize(); smi_v14 = smi_mib(); alloc_v14 = torch.cuda.memory_allocated()
    head = LightHead(vm.dec).to(vm.dev).eval(); head.load_state_dict(torch.load(a.head, map_location="cpu")["head"])
    for p in head.parameters():
        p.requires_grad = False
    head_mib = sum(p.numel() * p.element_size() for p in head.parameters()) / 2**20; torch.cuda.synchronize(); smi_head = smi_mib()
    orig = vm.dec.decode; state = {"on": False, "n": 0}

    def decode(mem, pad, ev, ek, prev):
        o = orig(mem, pad, ev, ek, prev)
        if state["on"]:
            e = vm.dec.ego_in(torch.stack([ev / 10.0 * ek, ek], -1).to(mem.dtype)); o["light"] = head(mem, pad, e); state["n"] += 1
        return o
    vm.dec.decode = decode
    res = {False: [], True: []}; peaks = {False: [], True: []}
    for rnd in range(a.rounds * 2):
        state["on"] = bool(rnd % 2); vm.caches.clear() if hasattr(vm, "caches") else None; next_t = ts[0] + 2_500_000; k = 0
        for t in ts:
            for c, b in fr[t]:
                vm.feed(f"b{rnd}", c, t, b)
            if t >= next_t:
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); m0 = torch.cuda.memory_allocated()
                t0 = time.perf_counter(); o = vm.predict(f"b{rnd}", 8.0); torch.cuda.synchronize(); dt = time.perf_counter() - t0
                if o is not None:
                    if k:                                           # first predict of a pass decodes every frame: skip as warm-up
                        res[state["on"]].append(dt); peaks[state["on"]].append(torch.cuda.max_memory_allocated() - m0)
                    k += 1
                next_t = t + 1_600_000
    smi1 = smi_mib()
    print(f"v1.4 {a.ckpt} + light head {a.head}; predicts per arm {len(res[False])} / {len(res[True])} (head ran {state['n']} times)")
    print(f"  head parameters {sum(p.numel() for p in head.parameters()) / 1e6:.2f} M = {head_mib:.1f} MiB; nvidia-smi whole process: bare {smi0}, v1.4 loaded {smi_v14}, "
          f"+ head {smi_head}, after all predicts {smi1} MiB")
    for on in (False, True):
        x = np.array(res[on]) * 1000
        print(f"  {'with' if on else 'without'} light head: time per predict median {np.median(x):.1f} ms, p90 {np.quantile(x, 0.9):.1f} ms; "
              f"predict peak +{max(peaks[on]) / 2**20:.0f} MiB allocated")
    d = np.median(np.array(res[True]) * 1000) - np.median(np.array(res[False]) * 1000)
    print(f"  added: {d:+.1f} ms per predict ({d / np.median(np.array(res[False]) * 1000):+.1%}); peak +{(max(peaks[True]) - max(peaks[False])) / 2**20:+.1f} MiB; "
          f"process {smi_head - smi_v14:+d} MiB for the head weights")


if __name__ == "__main__":
    main()
