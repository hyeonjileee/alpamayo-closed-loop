#!/usr/bin/env python3
"""Final DINOv3 heads (rear / front / side_left / side_right, temporal_heads3 finals trained on gcol + b1) applied to the b2 holdout
frames, for the value function's holdout test (D366, 10-25 11:4x). Per decision (decisions.parquet t0), each group's cameras at the
head's ages before t0, encoded exactly as temporal_heads3.encode (PIL RGB, bilinear resize, ImageNet mean / std, DINOv3 fp32 under
bf16 autocast, fp16 cell features), one drive at a time (all of b2 at once would not fit on a GPU). Missing frames -> NaN row.
    python apply_heads_b2.py --data /data/b2_holdout --weights /data/weights --heads rear=PT front=PT side_left=PT side_right=PT --out DIR"""
import argparse, os, sys
import numpy as np, pandas as pd, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import temporal_heads3 as TH  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--weights", required=True)
    ap.add_argument("--heads", nargs="+", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    fr = pd.read_parquet(f"{a.data}/frames.parquet"); de = pd.read_parquet(f"{a.data}/decisions.parquet")
    fpath = {(s, c, int(t)): os.path.join(a.data, f) for s, c, t, f in zip(fr.session, fr.cam, fr.t, fr.file)}
    heads = {}
    for spec in a.heads:
        g, pt = spec.split("="); ck = torch.load(pt, map_location="cpu", weights_only=False)
        m = TH.STHead(len(ck["cams"]), ck["nout"], ncell=ck["ncell"], nch=ck["nch"]).to(TH.DEV); m.load_state_dict(ck["state"]); m.eval()
        heads[g] = (m, list(ck["cams"]), [int(round(x * 10)) for x in ck["ages"]], ck["ages"], ck.get("enc", "resnet18"), ck["layer"])
    encs = {(h[4], h[5]) for h in heads.values()}; assert len(encs) == 1, encs; enc, layer = encs.pop()
    net = TH.trunk(a.weights, layer, enc).to(TH.DEV); dino = enc.startswith("dinov3")
    if TH.DEV == "cuda" and not dino: net = net.half()
    out = {g: np.full((len(de), TH.NOUT if hasattr(TH, "NOUT") else 7), np.nan, np.float32) for g in heads}
    for sess, idx in de.groupby("session").indices.items():
        need = {}
        for g, (m, cams, ages, _, _, _) in heads.items():
            for i in idx:
                t0 = int(de.t0.iloc[i]); keys = [(sess, c, t0 - k * 100_000) for c in cams for k in ages]
                if all(k in fpath for k in keys): need[(g, i)] = keys
        uniq = sorted({k for ks in need.values() for k in ks})
        if not uniq: continue
        pos = {k: j for j, k in enumerate(uniq)}; feats = []
        for b in range(0, len(uniq), 64):
            x = torch.from_numpy(np.stack([np.asarray(Image.open(fpath[k]).convert("RGB").resize((TH.W, TH.H), Image.BILINEAR)).transpose(2, 0, 1) for k in uniq[b:b + 64]])).to(TH.DEV).float() / 255.0
            x = (x - TH.MEAN.to(TH.DEV)) / TH.STD.to(TH.DEV)
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=TH.DEV == "cuda" and dino):
                f = net(x.half() if TH.DEV == "cuda" and not dino else x)
            feats.append(f.flatten(2).transpose(1, 2).half())
        F = torch.cat(feats)
        for (g, i), ks in need.items():
            m, cams, ages, ages_s, _, _ = heads[g]
            f = F[torch.tensor([pos[k] for k in ks], device=TH.DEV)].reshape(1, len(cams), len(ages), F.shape[1], F.shape[2])
            with torch.inference_mode():
                out[g][i] = m(f, torch.tensor(ages_s, device=TH.DEV))[0].float().cpu().numpy()[0, :out[g].shape[1]]
    os.makedirs(a.out, exist_ok=True)
    for g in heads:
        np.savez(f"{a.out}/h_b2_{g}_hold.npz", session=de.session.to_numpy(), t=de.t0.to_numpy(np.int64), P7=out[g])
        print(g, "decisions with outputs", int(np.isfinite(out[g][:, 0]).sum()), "of", len(de), flush=True)
    print("APPLY_DONE", flush=True)


if __name__ == "__main__":
    main()
