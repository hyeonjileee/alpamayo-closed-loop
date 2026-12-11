#!/usr/bin/env python3
"""Vision module v1 runtime check (D380): (1) parity — feed one H3 drive's RAW camera JPEGs (from its rollout.asl, as the driver gets
them) into vm_rt.VisionModule and compare predict() with the training pipeline's prediction for the same end times (dg6 frames);
(2) cost — peak GPU memory and wall time per predict() (6 cameras x 5 frames, decode on CPU threads).
    python vm_rt_test.py --ckpt RUN/best.pt [--n 8]"""
import argparse, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, "<SFT_ROOT>/analysis/perc")
from dg6_extract import read_log
import vm_spec as SP
from vm_rt import VisionModule, decode
from vm_model import Encoder, Decoder, normalize, flat_outputs
from PIL import Image

V = "<SFT_ROOT>/analysis/qsel/gate/vf/ctx_fv2b"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--n", type=int, default=8); a = ap.parse_args()
    E = pd.read_parquet("<SFT_ROOT>/vf_frames/vm/ends.parquet"); D = pd.read_parquet("<SFT_ROOT>/vf_frames/dg6/drives.parquet")
    D = D[D.asl.str.contains("/lond_") & D.session.isin(E[(E.split == "h3") & (E.set == "dg6")].session)]
    sess = D.sort_values("session").session.iloc[0]; asl = D.set_index("session").asl[sess]
    ends = E[(E.session == sess)].sort_values("t").iloc[:: max(1, len(E[E.session == sess]) // a.n)].head(a.n)
    print("drive", sess, "ends", len(ends), flush=True)
    raw = {}
    for m in read_log(asl, only={11}):
        ci = m.driver_camera_image.camera_image; raw.setdefault(int(ci.frame_end_us), []).append((ci.logical_id, bytes(ci.image_bytes)))
    torch.cuda.reset_peak_memory_stats(); base_mem = torch.cuda.memory_allocated()
    vm = VisionModule(a.ckpt, f"{V}/dinov3_repo", f"{V}/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth")
    load_mem = torch.cuda.memory_allocated() - base_mem
    # reference: the training pipeline on dg6 frames
    ck = torch.load(a.ckpt, map_location="cpu"); ar = ck["args"]; dev = torch.device("cuda")
    errs, times, peaks, details = [], [], [], []
    for r in ends.itertuples():
        for t in sorted(raw):
            if t <= r.t:
                for cam, b in raw[t]:
                    vm.feed(sess, cam, t, b)
        # drop frames newer than r.t so 'now' is r.t
        with vm.lock:
            for c in vm.bufs[sess]:
                for t in [t for t in vm.bufs[sess][c] if t > r.t]:
                    del vm.bufs[sess][c][t]
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); m0 = torch.cuda.memory_allocated()
        t0 = time.perf_counter(); o = vm.predict(sess, r.ego_v); torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
        peaks.append(torch.cuda.max_memory_allocated() - m0); details.append(o["ms_detail"])
        by_cam = {}
        for c in SP.CAMS:
            h, w = SP.cam_hw(c, vm.hires)
            by_cam[c] = np.stack([np.asarray((lambda im: im if im.size == (w, h) else im.resize((w, h), Image.BILINEAR))(
                Image.open(f"<SFT_ROOT>/vf_frames/dg6/frames/{sess}/{c}_{r.t - int(round(ag * 1e6))}.jpg").convert("RGB"))) for ag in SP.AGES])
        with torch.no_grad():
            P, _ = vm._run(by_cam, r.ego_v, [True] * len(SP.CAMS))
        ref = decode(P)
        d = max(abs(o["lanes"][s]["gap"] - ref["lanes"][s]["gap"]) for s in SP.SLOTS)
        errs.append((d, abs(o["ego"]["lane_offset"] - ref["ego"]["lane_offset"]), abs(o["lanes"]["F0"]["present"] - ref["lanes"]["F0"]["present"])))
        print(f"t {r.t}: runtime vs pipeline max |gap diff| {d:.4f} m, lane offset diff {errs[-1][1]:.4f} m, F0 present diff {errs[-1][2]:.4f}; "
              f"predict {times[-1] * 1000:.0f} ms (module says {o['ms']} ms); missing {o['missing_cams']}; F0 {o['lanes']['F0']['present']:.2f} gap {o['lanes']['F0']['gap']:.1f}", flush=True)
    print(f"weights on GPU {load_mem / 2**20:.0f} MiB; predict() extra peak allocated {max(peaks) / 2**20:.0f} MiB; reserved now {torch.cuda.memory_reserved() / 2**20:.0f} MiB")
    print("time split (ms, median of calls 2..):", {k: float(np.median([d[k] for d in details[1:]])) for k in details[0]})
    print(f"predict median {np.median(times[1:]) * 1000:.0f} ms (first {times[0] * 1000:.0f} ms); max gap diff {max(e[0] for e in errs):.4f} m")


if __name__ == "__main__":
    main()
