#!/usr/bin/env python3
"""Vision module v1 (D380): predictions of a checkpoint on a split, every end time once (clips with stride W per drive).
Also the deployed heads (ctx_fv2b/heads: front, rear, front_depart = what fv2c's speed layer uses) on the same end times with --baseline.
    python vm_eval.py --ckpt RUN/best.pt --split h3 --out PRED.npz [--drop-cam camera_front_tele_30fov] [--baseline]
-> npz: rows (vm/ends.parquet row ids), P (n, n_targets, 2) [mean-or-logit, log_b] in vm_spec.TARGETS order (normalised units), has_state
   (T2 checkpoints: the end had the previous end's state; each eval clip's oldest end has none);
   with --baseline also B_front / B_rear (n, 7) and B_dep (n, 3) raw outputs of the deployed heads."""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch
from PIL import Image
import vm_spec as SP
from vm_model import Encoder, Decoder, make_decoder, normalize, flat_outputs
from vm_train import Clips, OFFS, SLOT_IDX, features, _encode, SeqDec

BASE_HEADS = "<SFT_ROOT>/analysis/qsel/gate/vf/ctx_fv2b"


def eval_clips(C):
    out = []
    for s, g in C.groupby("session"):
        g = g.sort_values("t0", ascending=False); taken = set()
        for r in g.itertuples():
            ends = {r.t0 - k * 400_000 for k in range(SP.W)}
            if ends & taken:
                continue
            taken |= ends; out.append(r.Index)
    return C.loc[out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--split", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--frames", default="<SFT_ROOT>/vf_frames"); ap.add_argument("--index", default="<SFT_ROOT>/vf_frames/vm")
    ap.add_argument("--repo", default=f"{BASE_HEADS}/dinov3_repo"); ap.add_argument("--weights", default=f"{BASE_HEADS}/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth")
    ap.add_argument("--drop-cam", default=""); ap.add_argument("--baseline", action="store_true"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bs", type=int, default=8); ap.add_argument("--workers", type=int, default=10); ap.add_argument("--no-ego-v", action="store_true")
    ap.add_argument("--base-heads", default=BASE_HEADS)
    a = ap.parse_args(); dev = torch.device("cuda")
    ck = torch.load(a.ckpt, map_location="cpu"); ar = ck["args"]
    enc = Encoder(a.repo, a.weights, ar.get("ft_blocks", 0)).to(dev).eval()
    if ck.get("enc_ft"):
        enc.load_state_dict(ck["enc_ft"])
    dec = make_decoder(ar).to(dev).eval(); dec.load_state_dict(ck["decoder"]); hires = bool(ar.get("hires"))
    EM = torch.from_numpy(np.load(f"{a.index}/egomo.npy")).to(dev) if (ar.get("t1") or ar.get("state")) else None
    seq = SeqDec(dec).eval() if ar.get("state") else None          # T2: each clip's ends oldest -> newest, the newest three with a state
    if seq is not None and a.baseline:
        print("state checkpoint: no deployed-heads baseline (row order differs)", flush=True); a.baseline = False
    if hires and a.baseline:
        print("hires checkpoint: no deployed-heads baseline (they need 392x224 front frames)", flush=True); a.baseline = False
    C = pd.read_parquet(f"{a.index}/clips.parquet"); C = eval_clips(C[C.split == a.split])
    if a.limit:
        C = C.sample(min(a.limit, len(C)), random_state=0)
    E = pd.read_parquet(f"{a.index}/ends.parquet").sort_values("row"); EV = torch.tensor(E.ego_v.to_numpy(), dtype=torch.float32, device=dev)
    base = None; enc0 = enc
    if a.baseline and ar.get("ft_blocks", 0):          # the deployed heads read the ORIGINAL frozen DINOv3 features (19:0x fix)
        enc0 = Encoder(a.repo, a.weights, 0).to(dev).eval()
    if a.baseline:
        sys.path.insert(0, a.base_heads); import heads_rt as HR
        base = {}
        for g in ("front", "rear", "front_depart"):
            c = torch.load(f"{a.base_heads}/heads/{g}.pt", map_location="cpu")
            m = HR._sthead(torch, len(c["cams"]), c["nout"], ncell=c["ncell"], nch=c["nch"]); m.load_state_dict(c["state"]); base[g] = (m.eval().to(dev), c["cams"], [float(x) for x in c["ages"]])
    drop = [SP.CAMS.index(c) for c in a.drop_cam.split(",") if c]
    dl = torch.utils.data.DataLoader(Clips(a.frames, C, 0, 0, train=False, hires=hires), batch_size=a.bs, num_workers=a.workers)
    rows, Ps, Bf, Br, Bd, Hs = [], [], [], [], [], []; t0 = time.time()
    with torch.no_grad():
        for i, (*imgs, rr) in enumerate(dl):
            imgs = [x_.to(dev) for x_ in imgs]; b = imgs[0].shape[0]
            if hires:
                fs = features(enc, imgs)
            else:
                x = imgs[0].reshape(-1, SP.H, SP.WD, 3)
                f = _encode(enc, imgs[0], False, None, 120)
                fs = torch.stack([f[:, idx] for idx in SLOT_IDX], 1).reshape(b * SP.W, len(SP.AGES), len(SP.CAMS), -1, 384)
            r = rr.reshape(-1).to(dev); ev = torch.nan_to_num(EV[r]); known = torch.zeros_like(ev) if a.no_ego_v else torch.ones_like(ev)
            cam_ok = None
            if drop:
                cam_ok = torch.ones(len(r), len(SP.CAMS), dtype=torch.bool, device=dev); cam_ok[:, drop] = False
            em = None if EM is None else EM[r]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if seq is None:
                    o = dec(fs, ev, known, cam_ok, egomo=em)
                    Ps.append(flat_outputs({k: v.float() for k, v in o.items()}).half().cpu()); rows.append(r.cpu()); Hs.append(torch.zeros(len(r), dtype=torch.bool))
                else:
                    pat = [3, 2, 1, 0]; outs = seq(fs, ev, known, cam_ok, em, pat, torch.ones(b, len(pat), dtype=torch.bool, device=dev))
                    Ps.append(torch.cat([flat_outputs({k: v.float() for k, v in o.items()}) for o in outs]).half().cpu())
                    rows.append(torch.cat([r.view(b, SP.W)[:, w] for w in pat]).cpu()); Hs.append(torch.cat([torch.full((b,), i > 0) for i in range(len(pat))]))
            if base is not None:              # deployed heads: 7 frames 0.4 s apart (0..2.4 s); our clip has offsets 0..3.6 s every 0.4 s
                if enc0 is not enc:
                    f0 = []
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        for j in range(0, x.shape[0], 120):
                            f0.append(enc0(normalize(x[j:j + 120])))
                    f16 = torch.cat(f0).reshape(b, len(OFFS), len(SP.CAMS), -1, 384).half()
                else:
                    f16 = f.half()
                for name, store in (("front", Bf), ("rear", Br), ("front_depart", Bd)):
                    m, cams, ages = base[name]; ci = [SP.CAMS.index(c) for c in cams]
                    outs = []
                    for j in range(SP.W):
                        ti = [j + int(round(x / 0.4)) for x in ages]
                        ff = f16[:, ti][:, :, ci].permute(0, 2, 1, 3, 4)          # (b, C, T, N, ch)
                        with torch.autocast("cuda", enabled=False):
                            outs.append(m(ff, torch.tensor(ages, device=dev)).float())
                    store.append(torch.stack(outs, 1).reshape(b * SP.W, -1).cpu())
            if i % 100 == 0:
                print(f"{i}/{-(-len(C) // a.bs)} batches, {(time.time() - t0) / 60:.1f} min", flush=True)
    d = {"rows": torch.cat(rows).numpy(), "P": torch.cat(Ps).numpy(), "has_state": torch.cat(Hs).numpy()}
    if base is not None:
        d.update(B_front=torch.cat(Bf).numpy(), B_rear=torch.cat(Br).numpy(), B_dep=torch.cat(Bd).numpy())
    np.savez_compressed(a.out, **d); print("wrote", a.out, len(d["rows"]), "ends", flush=True)


if __name__ == "__main__":
    main()
