#!/usr/bin/env python3
"""Time-aware rear / front / side heads, v2 (D345, D349). What v1 (temporal_heads.py) got wrong and v2 changes:
  - v1 averaged each image into 6 cells; here the ResNet18 layer4 map is kept at 7 x 13 cells (224 x 392 input), so where a car is and
    how it grows stays visible
  - v1's transformer saw one pooled vector per frame; here each cell has its own sequence over the frames (temporal attention with the
    frame's age in seconds), then the cells attend to each other (spatial attention, a CLS token) -> heads
  - per-frame auxiliary loss: every frame's tokens also predict that frame's gap (so the model has to find the car in every frame)
  - sequences end at every frame time with full history (not only at decisions); frames at ages 0, 0.4, ..., 2.4 s (7) for all data sets
  - the same model with the latest frame only (T = 1) is trained beside it: the gain of the time axis is the difference
Groups (cameras -> truth at the sequence end): rear (rear_left + rear_right -> follower), front (front_wide -> lead), side_left /
side_right (cross_left / cross_right -> nearest car in that adjacent lane within 15 m; data sets with side truth only).
Metrics (3 scene folds), also on the subsets where the vehicle exists: presence AUC, closing AUC, fast vs slow AUC (closing > 2 vs
0-1 m/s within 30 m), gap R^2, closing-speed R^2, lead moving AUC; side: occupied within 10 m AUC, beside now (|dx| < 5 m) AUC, dx R^2.
    python temporal_heads2.py --data DIR [DIR ...] --weights DIR --out RESULT.md [--groups rear front side_left side_right] [--epochs 15]"""
import argparse, math, os, time
import numpy as np, pandas as pd, torch
from PIL import Image

H, W = 224, 392; AGES = (0, 4, 8, 12, 16, 20, 24)      # x 0.1 s
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CAMS = {"rear": ("camera_rear_left_70fov", "camera_rear_right_70fov"), "front": ("camera_front_wide_120fov",),
        "side_left": ("camera_cross_left_120fov",), "side_right": ("camera_cross_right_120fov",)}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
OUT = []


def say(path, s=""):
    print(s, flush=True); OUT.append(s); open(path, "w").write("\n".join(OUT) + "\n")


def auc(y, p):
    y = np.asarray(y, bool); p = np.asarray(p, float); o = np.argsort(p); r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)) if n1 and n0 else float("nan")


def r2(p, y):
    return float(1 - ((p - y) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-9)) if len(y) > 2 else float("nan")


def encode(files, data_dirs, wdir):
    """ResNet18 layer4 maps (n, 91, 512) fp16 of every frame (frozen, fp16 on the GPU)"""
    import torchvision
    from concurrent.futures import ThreadPoolExecutor
    m = torchvision.models.resnet18(); m.load_state_dict(torch.load(f"{wdir}/resnet18-f37072fd.pth", map_location="cpu"))
    net = torch.nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4).eval().to(DEV)
    if DEV == "cuda": net = net.half()
    out = np.zeros((len(files), 7 * 13, 512), np.float16)
    def load(i):
        return np.asarray(Image.open(files[i]).convert("RGB").resize((W, H), Image.BILINEAR)).transpose(2, 0, 1)
    with ThreadPoolExecutor(16) as ex:
        for b in range(0, len(files), 256):
            x = torch.from_numpy(np.stack(list(ex.map(load, range(b, min(b + 256, len(files))))))).to(DEV).float() / 255.0
            x = (x - MEAN.to(DEV)) / STD.to(DEV)
            with torch.inference_mode():
                f = net(x.half() if DEV == "cuda" else x)            # (n, 512, 7, 13)
            out[b:b + len(f)] = f.flatten(2).transpose(1, 2).float().cpu().numpy().astype(np.float16)
    return out


def age_enc(a, d=16):
    f = torch.exp(torch.arange(0, d, 2, device=a.device).float() * (-math.log(50.0) / d)); x = a[..., None] * f
    return torch.cat([torch.sin(x), torch.cos(x)], -1)


class STHead(torch.nn.Module):
    """per cell temporal attention (frame ages), then spatial attention over cells x cameras with a CLS token"""
    def __init__(self, ncam, nout, d=64):
        super().__init__()
        self.proj = torch.nn.Linear(512, d); self.age = torch.nn.Linear(16, d); self.cell = torch.nn.Parameter(torch.zeros(1, ncam * 91, d)); torch.nn.init.normal_(self.cell, std=0.02)
        self.tt = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(d, 4, 2 * d, 0.1, batch_first=True), 1)
        self.st = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(d, 4, 2 * d, 0.1, batch_first=True), 2)
        self.cls = torch.nn.Parameter(torch.zeros(1, 1, d)); self.out = torch.nn.Linear(d, nout); self.frame_gap = torch.nn.Linear(d, 1)

    def forward(self, f, ages):          # f (b, C, T, 91, 512), ages (T,) seconds
        b, C, T, N, _ = f.shape
        z = self.proj(f.float()) + self.age(age_enc(ages))[None, None, :, None, :]           # (b, C, T, N, d)
        z = z.permute(0, 1, 3, 2, 4).reshape(b * C * N, T, -1)                                # per cell sequence over frames
        z = self.tt(z)                                                                         # temporal attention
        fg = self.frame_gap(z.reshape(b, C * N, T, -1).mean(1))[..., 0]                         # per-frame gap (b, T) from that frame's tokens
        zc = z[:, 0].reshape(b, C * N, -1) + self.cell                                          # the newest frame's token per cell (ages[0] = 0)
        zc = self.st(torch.cat([self.cls.expand(b, 1, -1), zc], 1))
        return self.out(zc[:, 0]), fg


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", nargs="+", required=True); ap.add_argument("--weights", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--groups", nargs="+", default=["rear", "front", "side_left", "side_right"]); ap.add_argument("--epochs", type=int, default=15); a = ap.parse_args()
    FR, TR = [], []
    for d in a.data:
        f = pd.read_parquet(f"{d}/frames.parquet"); f["path"] = [os.path.join(d, x) for x in f.file]; FR.append(f)
        t = pd.read_parquet(f"{d}/truth.parquet").drop_duplicates(["session", "t"]); t["dset"] = os.path.basename(d.rstrip("/")); TR.append(t)
    FR = pd.concat(FR, ignore_index=True); TR = pd.concat(TR, ignore_index=True)
    fpos = {(s, c, int(t)): i for i, (s, c, t) in enumerate(zip(FR.session, FR.cam, FR.t))}; tpos = TR.set_index(["session", "t"])
    scene = dict(zip(FR.session, FR.scene))
    say(a.out, f"# Time-aware heads v2 ({', '.join(a.data)}; {len(FR)} frames, {TR.session.nunique()} drives; frame ages {[x / 10 for x in AGES]} s; {a.epochs} epochs; {DEV})")
    t0 = time.time(); F = encode(list(FR.path), a.data, a.weights); say(a.out, f"encoded {len(F)} frames (ResNet18 layer4 7 x 13 x 512, fp16) in {time.time() - t0:.0f} s, {F.nbytes / 2 ** 30:.1f} GiB")
    ages_t = torch.tensor([x / 10 for x in AGES], device=DEV)
    for g in a.groups:
        cams = CAMS[g]; seq, keys = [], []
        for (s, t), row in tpos.iterrows():
            ids = [[fpos.get((s, c, int(t) - k * 100_000)) for k in AGES] for c in cams]
            if any(x is None for r in ids for x in r): continue
            seq.append(ids); keys.append((s, int(t)))
        if not seq: say(a.out, f"\n## {g}: no sequences (no {cams} frames / truth)"); continue
        seq = np.array(seq); tz = tpos.loc[keys]; n = len(seq); sc = np.array([scene[s] for s, _ in keys])
        if g in ("rear", "front"):
            gap = tz[f"{g}_gap"].to_numpy(float); close = tz[f"{g}_close"].to_numpy(float); near_m, ttc_m, gclip = (15, 6, 40) if g == "rear" else (20, 4, 60)
            mv = (tz.front_speed.to_numpy(float) > 1.0) if g == "front" else np.zeros(n, bool)
            in30 = gap < 30; fast = in30 & (close > 2); slow = in30 & (close > 0) & (close < 1)
            Y = np.c_[gap < near_m, (gap < 99) & (close > 0.1) & (gap / np.maximum(close, 0.1) < ttc_m), fast, mv, np.clip(gap, 0, gclip) / 10, np.where(gap < gclip, np.clip(close, -10, 10), 0) / 3].astype(np.float32)
            Mk = np.c_[np.ones(n), np.ones(n), fast | slow, in30 if g == "front" else np.zeros(n), np.ones(n), gap < gclip].astype(np.float32); nb = 4
            fgap = np.stack([np.clip(tpos[f"{g}_gap"].reindex([(s, t - k * 100_000) for k in AGES]).to_numpy(float), 0, gclip) / 10 for s, t in keys])
        else:
            side = "left" if g == "side_left" else "right"; dx = tz[f"{side}_dx"].to_numpy(float); rel = tz[f"{side}_rel"].to_numpy(float); pres = np.abs(dx) < 10
            Y = np.c_[pres, np.abs(dx) < 5, np.zeros(n), np.zeros(n), np.clip(dx, -15, 15) / 5, np.clip(rel, -10, 10) / 3].astype(np.float32)
            Mk = np.c_[np.ones(n), np.ones(n), np.zeros(n), np.zeros(n), pres, pres].astype(np.float32); nb = 4
            fgap = np.zeros((n, len(AGES)), np.float32)
        u = np.unique(sc); np.random.default_rng(0).shuffle(u); folds = np.array_split(u, 3)
        res = {}
        for T in (1, len(AGES)):
            P = np.zeros((n, 6))
            for part in folds:
                te = np.isin(sc, part); tr = np.where(~te)[0]; tei = np.where(te)[0]
                torch.manual_seed(0); model = STHead(len(cams), 6).to(DEV); opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
                pw = torch.tensor([min((1 - Y[:, i].mean()) / max(Y[:, i].mean(), 1e-3), 20) for i in range(nb)], device=DEV)
                for ep in range(a.epochs):
                    model.train(); perm = np.random.default_rng(ep).permutation(tr)
                    for b in range(0, len(perm), 32):
                        ib = perm[b:b + 32]; f = torch.from_numpy(F[seq[ib][:, :, :T].reshape(-1)]).to(DEV).reshape(len(ib), len(cams), T, 91, 512)
                        o, fg = model(f, ages_t[:T]); y = torch.from_numpy(Y[ib]).to(DEV); m = torch.from_numpy(Mk[ib]).to(DEV)
                        lb = (torch.nn.functional.binary_cross_entropy_with_logits(o[:, :nb], y[:, :nb], pos_weight=pw, reduction="none") * m[:, :nb]).sum() / m[:, :nb].sum().clamp(min=1)
                        lr_ = (torch.nn.functional.huber_loss(o[:, nb:], y[:, nb:], reduction="none", delta=0.25) * m[:, nb:]).sum() / m[:, nb:].sum().clamp(min=1)
                        la = torch.nn.functional.huber_loss(fg, torch.from_numpy(fgap[ib][:, :T]).to(DEV).float(), delta=0.25) if g in ("rear", "front") else 0.0
                        loss = lb + lr_ + 0.3 * la; opt.zero_grad(); loss.backward(); opt.step()
                model.eval()
                with torch.no_grad():
                    for b in range(0, len(tei), 64):
                        ib = tei[b:b + 64]; f = torch.from_numpy(F[seq[ib][:, :, :T].reshape(-1)]).to(DEV).reshape(len(ib), len(cams), T, 91, 512)
                        P[ib] = model(f, ages_t[:T])[0].cpu().numpy()
            res[T] = P
        np.savez(a.out.replace('.md', f'_{g}_oof.npz'), session=np.array([k[0] for k in keys]), t=np.array([k[1] for k in keys]),
                 **{f'P{T}': P for T, P in res.items()})      # out-of-fold head outputs (3 scene folds) for the value-function test
        say(a.out, f"\n## {g} ({', '.join(cams)}): {n} sequences, {len(u)} scenes")
        if g in ("rear", "front"):
            say(a.out, f"vehicle within 30 m in {in30.mean():.1%} ({in30.sum()}), fast {fast.sum()}, slow {slow.sum()}" + (f", lead moving {mv[in30].sum()} of {in30.sum()}" if g == "front" else ""))
            say(a.out, "| frames | AUC near | AUC closing | AUC fast vs slow (within 30 m) | R^2 gap (all) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |"); say(a.out, "|---|---|---|---|---|---|---|---|")
            for T, P in res.items():
                fs = fast | slow; yg = np.clip(gap, 0, gclip); yc = np.clip(close, -10, 10)
                say(a.out, f"| {'latest only' if T == 1 else f'{T} frames over 2.4 s (time-aware)'} | {auc(Y[:, 0], P[:, 0]):.3f} | {auc(Y[:, 1], P[:, 1]):.3f} | {auc(fast[fs], P[fs, 2]):.3f} | "
                    f"{r2(P[:, 4] * 10, yg):.3f} | {r2(P[in30, 4] * 10, yg[in30]):.3f} | {r2(P[in30, 5] * 3, yc[in30]):.3f} | {auc(mv[in30], P[in30, 3]) if g == 'front' else float('nan'):.3f} |")
        else:
            say(a.out, f"car within 10 m in this adjacent lane in {pres.mean():.1%}, beside (|dx| < 5 m) {(np.abs(dx) < 5).mean():.1%}")
            say(a.out, "| frames | AUC occupied (10 m) | AUC beside (5 m) | R^2 dx (occupied) | R^2 rel speed (occupied) |"); say(a.out, "|---|---|---|---|---|")
            for T, P in res.items():
                say(a.out, f"| {'latest only' if T == 1 else f'{T} frames (time-aware)'} | {auc(pres, P[:, 0]):.3f} | {auc(np.abs(dx) < 5, P[:, 1]):.3f} | {r2(P[pres, 4] * 5, np.clip(dx, -15, 15)[pres]):.3f} | {r2(P[pres, 5] * 3, np.clip(rel, -10, 10)[pres]):.3f} |")


if __name__ == "__main__":
    main()
