#!/usr/bin/env python3
"""Rear-camera encoder comparison for the rear head: on the rear frames (both cameras) ending t0 - k x 0.1 s, k in OFFS (as rear_spaced.py), of each decision, straight from rollout.asl, the head MLP of rear_head_test.py (5 scene folds, 3 seeds) on
  ResNet18 2 x 3 grid (deployed; from rear_spaced.py's gridA, offset 0)
  ConvNeXt-Tiny (torchvision ImageNet-1k, 28.6 M) features 768 x 7 x 12 -> 2 x 3 grid
  Depth Anything V2 Small (24.8 M, DINOv2-S + depth head, 224 x 392): last-layer patch tokens -> 2 x 3 grid; the predicted relative depth
    map -> 4 x 6 grid mean and max (the nearest thing per cell); each on the latest frame, 4 frames 0.4 s apart and 4 frames 0.8 s apart (2 seeds, 30 epochs)
Targets as rear_head_test.py (follower < 15 m, closing follower, gap, closing speed), rear truth from the slim tracks.
    PYTHONPATH=<alpasim src/grpc>:<src/utils> python -I enc_compare.py --rows R --roots ... --spaced S.npz --name N [--workers 8]"""
import argparse, asyncio, glob, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
sys.path.insert(0, V)
REAR = ("camera_rear_left_70fov", "camera_rear_right_70fov")
OFFS = (0, 4, 8, 12, 16, 24); TICK = 100_000
_M = {}


def models():
    if not _M:
        import torch, torchvision
        from transformers import AutoModelForDepthEstimation
        torch.set_num_threads(2)
        _M["conv"] = torchvision.models.convnext_tiny(weights=torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1).features.eval()
        _M["da"] = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").eval()
    return _M


async def read(asl, need):
    from alpasim_utils.logs import async_read_pb_log
    got = {}
    async for m in async_read_pb_log(str(asl)):
        if m.WhichOneof("log_entry") == "driver_camera_image":
            ci = m.driver_camera_image.camera_image; k = (ci.logical_id, int(ci.frame_end_us))
            if k in need: got[k] = bytes(ci.image_bytes)
    return got


def drive(args):
    sess, rows, asl = args
    try:
        import torch
        from torchvision.io import decode_jpeg
        M = models(); t0s = [int(t) for t in rows.t0_us]
        got = asyncio.run(read(asl, {(c, t - o * TICK) for t in t0s for c in REAR for o in OFFS}))
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        n = len(t0s); L = len(OFFS); conv = np.zeros((n, 2, L, 768 * 6), np.float16); tok = np.zeros((n, 2, L, 384 * 6), np.float16); dep = np.zeros((n, 2, L, 48), np.float16); ok = np.zeros((n, 2, L), bool)
        FE = {}
        keys = sorted(got)
        for i0 in range(0, len(keys), 4):
            ks = keys[i0:i0 + 4]
            X = torch.cat([decode_jpeg(torch.frombuffer(bytearray(got[k]), dtype=torch.uint8))[None].float() / 255.0 for k in ks]); cs = ks
            with torch.inference_mode():
                a = torch.nn.functional.interpolate(X, size=(224, 384), mode="bilinear", antialias=True, align_corners=False)
                f = torch.nn.functional.adaptive_avg_pool2d(M["conv"]((a - mean) / std), (2, 3)).flatten(1)
                b = torch.nn.functional.interpolate(X, size=(224, 392), mode="bilinear", antialias=True, align_corners=False)
                o = M["da"](pixel_values=(b - mean) / std, output_hidden_states=True)
                h = o.hidden_states[-1][:, 1:].reshape(len(cs), 16, 28, 384).permute(0, 3, 1, 2)
                g = torch.nn.functional.adaptive_avg_pool2d(h, (2, 3)).flatten(1)
                d = o.predicted_depth[:, None]
                dd = torch.cat([torch.nn.functional.adaptive_avg_pool2d(d, (4, 6)).flatten(1), torch.nn.functional.adaptive_max_pool2d(d, (4, 6)).flatten(1)], 1)
            for j, k in enumerate(ks):
                FE[k] = (f[j].numpy(), g[j].numpy(), dd[j].numpy())
        for i, t in enumerate(t0s):
            for c, cam in enumerate(REAR):
                for o, off in enumerate(OFFS):
                    k = (cam, t - off * TICK)
                    if k in FE: conv[i, c, o], tok[i, c, o], dep[i, c, o], ok[i, c, o] = FE[k][0], FE[k][1], FE[k][2], True
        return list(rows.key), conv, tok, dep, ok
    except Exception as e:
        print(f"skip {sess}: {type(e).__name__}: {str(e)[:160]}", flush=True); return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rows", required=True); ap.add_argument("--roots", nargs="+", required=True); ap.add_argument("--spaced", required=True)
    ap.add_argument("--name", required=True); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    import torch
    import rear_head_test as RH, rear_probe as RP
    R = pd.read_parquet(a.rows); rd = {}
    for r in a.roots:
        for d in glob.glob(f"{r}/c*/rollouts/*/*/rollout.asl"): rd[os.path.basename(os.path.dirname(d))] = d
    jobs = [(s, R.iloc[idx].sort_values("t0_us"), rd[s]) for s, idx in R.groupby("session_uuid").indices.items() if s in rd]
    if a.limit: jobs = jobs[:a.limit]
    out = []
    with ProcessPoolExecutor(a.workers) as ex:
        for o in ex.map(drive, jobs, chunksize=1):
            if o is not None: out.append(o)
    keys = sum([o[0] for o in out], []); cat = lambda j: np.concatenate([o[j] for o in out])
    conv, tok, dep, ok = cat(1), cat(2), cat(3), cat(4)
    np.savez(V + f"enc_{a.name}.npz", key=np.array(keys), conv=conv, tok=tok, dep=dep, ok=ok)
    S = np.load(a.spaced); spos = {k: i for i, k in enumerate(S["key"])}; Rk = R.set_index("key")
    rdir = {os.path.basename(os.path.dirname(d)): os.path.dirname(d) for r in a.roots for d in glob.glob(f"{r}/c*/rollouts/*/*/rollout_slim.npz")}
    use = [i for i, k in enumerate(keys) if k in spos and ok[i].all() and S["ok"][spos[k]].all() and Rk.loc[k, "session_uuid"] in rdir]
    cache, ys = {}, []
    for i in use:
        s = Rk.loc[keys[i], "session_uuid"]; cache.setdefault(s, np.load(f"{rdir[s]}/rollout_slim.npz")); ys.append(RP.rear_truth(cache[s], int(Rk.loc[keys[i], "t0_us"])))
    gap = np.array([y[0] for y in ys]); close = np.array([y[1] for y in ys]); n = len(use)
    near = (gap < 15).astype(float); closing = ((gap < 99) & (close > 0.1) & (gap / np.maximum(close, 0.1) < 6)).astype(float)
    yg = np.clip(gap, 0, 40); yc = np.where(gap < 40, np.clip(close, -10, 10), 0.0); fm = gap < 40
    scene = np.array([Rk.loc[keys[i], "scene_id"] for i in use]); u = np.unique(scene); np.random.default_rng(0).shuffle(u); folds = np.array_split(u, 5)
    r18 = S["gridA"][[spos[keys[i]] for i in use]]; offs = list(OFFS)
    win = {"latest": [0], "4 frames 0.4 s apart": [offs.index(o) for o in (0, 4, 8, 12)], "4 frames 0.8 s apart": [offs.index(o) for o in (0, 8, 16, 24)]}
    enc = {"ResNet18 (deployed)": r18, "ConvNeXt-Tiny": conv[use], "Depth Anything V2-S tokens": tok[use], "Depth Anything V2-S depth map": dep[use]}
    feats = {f"{e} | {w}": A[:, :, idx].reshape(n, -1).astype(np.float32) for w, idx in win.items() for e, A in enc.items()}
    lines = [f"# Rear encoders for the rear head ({a.name}: {n} decisions, latest frame of both rear cameras; follower < 15 m {near.mean():.1%}, closing {closing.mean():.1%})",
             "| encoder | frames | AUC follower < 15 m | AUC closing follower | R^2 gap | R^2 closing speed (< 40 m) | inputs |", "|---|---|---|---|---|---|---|"]
    torch.set_num_threads(6)
    for name, X in feats.items():
        P = np.zeros((n, 4))
        for part in folds:
            te = np.isin(scene, part); trm = ~te; Ytr = np.c_[near[trm], closing[trm], yg[trm], yc[trm]]; outs = []
            for sd in range(2):
                net, mu, sdv = RH.head_fit(X[trm], Ytr, sd, epochs=30)
                with torch.no_grad(): outs.append(net(torch.tensor((X[te] - mu) / sdv, dtype=torch.float32)).numpy())
            o = np.mean(outs, 0); P[te] = np.c_[o[:, 0], o[:, 1], o[:, 2] * 10.0, o[:, 3] * 3.0]
        r2 = lambda p, y, m: 1 - ((p - y) ** 2)[m].sum() / ((y[m] - y[m].mean()) ** 2).sum()
        lines.append(f"| {name} | {RP.auc(near, P[:, 0]):.3f} | {RP.auc(closing, P[:, 1]):.3f} | {r2(P[:, 2], yg, np.ones(n, bool)):.3f} | {r2(P[:, 3], yc, fm):.3f} | {X.shape[1]} |")
        print(lines[-1], flush=True); open(V + f"RESULT_enc_{a.name}.md", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
