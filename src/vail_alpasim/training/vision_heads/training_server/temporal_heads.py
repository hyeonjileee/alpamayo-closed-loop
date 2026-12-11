#!/usr/bin/env python3
"""Time-aware rear / front heads, encoder comparison.
Data (frames_dataset.py, training scenes): per decision the rear_left / rear_right / front_wide frames at t0 - k x 0.4 s (k = 0..6) and the
logged-track truth at every frame time. Per encoder (frozen, fp16 on the GPU; VRAM peak and time per image measured on a 2-image batch):
per-frame features (2 x 3 grid of the last feature map / patch tokens, plus the depth map for Depth Anything), then per camera group
(rear = 2 cameras, front = 1) four heads, 5 scene folds:
  M0 latest frame only (MLP)                       M1 the 7 frames concatenated (MLP; frame times not given)
  M2 per-frame gap model (MLP on single frames, trained on every frame time), the closing speed = - slope of the predicted gaps over the
     frame times (least squares on the known times), presence / closing from the predicted gap and TTC
  M3 small transformer over the frame tokens with the frame's age (seconds, sinusoidal) and camera added; per-token gap as an extra loss
Targets at t0 - rear: follower < 15 m (AUC), closing follower TTC < 6 s (AUC), gap (R^2, clip 40 m), closing speed (R^2, followers < 40 m);
front: lead < 20 m, closing lead TTC < 4 s, gap (clip 60 m), closing speed (leads < 60 m), lead moving > 1 m/s (AUC, leads < 30 m).
    python temporal_heads.py --data DIR --weights DIR --out RESULT.md [--encoders ...]"""
import argparse, json, math, os, sys, time
import numpy as np, pandas as pd, torch
from PIL import Image

H, W = 224, 392          # all encoders get this (16 x 28 patches of 14; CNNs see it as is)
K = 7; STEP = 400_000
REAR = ("camera_rear_left_70fov", "camera_rear_right_70fov"); FRONT = ("camera_front_wide_120fov",)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_images(data, files, workers=16):
    from concurrent.futures import ThreadPoolExecutor
    out = np.zeros((len(files), 3, H, W), np.uint8)
    def one(i):
        im = Image.open(os.path.join(data, files[i])).convert("RGB").resize((W, H), Image.BILINEAR); out[i] = np.asarray(im).transpose(2, 0, 1)
    with ThreadPoolExecutor(workers) as ex: list(ex.map(one, range(len(files))))
    return out


class Enc:
    """frozen encoder -> per-image feature vector"""
    def __init__(self, name, wdir):
        import torchvision
        self.name = name; self.kind = "cnn"; self.mean, self.std = MEAN, STD
        if name == "resnet18":
            m = torchvision.models.resnet18(); m.load_state_dict(torch.load(f"{wdir}/resnet18-f37072fd.pth", map_location="cpu"))
            self.m = torch.nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4)
        elif name == "convnext_tiny":
            m = torchvision.models.convnext_tiny(); m.load_state_dict(torch.load(f"{wdir}/convnext_tiny-983f1562.pth", map_location="cpu")); self.m = m.features
        else:
            from transformers import AutoModel, AutoModelForDepthEstimation
            self.kind = "vit"; rid = {"dinov2_small": "facebook/dinov2-small", "dinov2_reg_small": "facebook/dinov2-with-registers-small",
                                      "depth_anything_v2_small": "depth-anything/Depth-Anything-V2-Small-hf", "siglip2_base": "google/siglip2-base-patch16-224"}[name]
            if name.startswith("depth"):
                self.kind = "da"; self.m = AutoModelForDepthEstimation.from_pretrained(rid)
            elif name.startswith("siglip"):
                from transformers import AutoModel
                self.kind = "siglip"; self.m = AutoModel.from_pretrained(rid).vision_model
                self.mean = torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1); self.std = torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1)
            else:
                self.m = AutoModel.from_pretrained(rid)
        self.dt = torch.float16 if DEV == "cuda" else torch.float32; self.m = self.m.eval().to(self.dt).to(DEV)
        self.nparam = sum(p.numel() for p in self.m.parameters())

    @torch.inference_mode()
    def __call__(self, x):         # x uint8 (n, 3, H, W) on the GPU
        x = ((x.float() / 255.0 - self.mean.to(x.device)) / self.std.to(x.device)).to(self.dt)
        if self.kind == "cnn":
            f = self.m(x); return torch.nn.functional.adaptive_avg_pool2d(f.float(), (2, 3)).flatten(1)
        if self.kind == "siglip":
            o = self.m(pixel_values=x, interpolate_pos_encoding=True); hs = o.last_hidden_state.float(); n = hs.shape[1]; gh, gw = H // 16, W // 16
            g = hs[:, -gh * gw:].reshape(len(x), gh, gw, -1).permute(0, 3, 1, 2)
            return torch.nn.functional.adaptive_avg_pool2d(g, (2, 3)).flatten(1)
        if self.kind == "da":
            o = self.m(pixel_values=x, output_hidden_states=True); hs = o.hidden_states[-1].float()
            g = hs[:, 1:].reshape(len(x), H // 14, W // 14, -1).permute(0, 3, 1, 2)
            d = o.predicted_depth.float()[:, None]
            return torch.cat([torch.nn.functional.adaptive_avg_pool2d(g, (2, 3)).flatten(1), torch.nn.functional.adaptive_avg_pool2d(d, (4, 6)).flatten(1),
                              torch.nn.functional.adaptive_max_pool2d(d, (4, 6)).flatten(1)], 1)
        o = self.m(pixel_values=x); hs = o.last_hidden_state.float(); reg = hs.shape[1] - 1 - (H // 14) * (W // 14)
        g = hs[:, 1 + reg:].reshape(len(x), H // 14, W // 14, -1).permute(0, 3, 1, 2)
        return torch.cat([torch.nn.functional.adaptive_avg_pool2d(g, (2, 3)).flatten(1), hs[:, 0]], 1)


def measure(enc, imgs):
    if DEV != "cuda": return float("nan"), float("nan")
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    x = torch.from_numpy(imgs[:2]).to(DEV); enc(x); torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20): enc(x)
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated()) / 2 ** 20, (time.perf_counter() - t) / 20 * 1000


def auc(y, p):
    y = np.asarray(y, bool); p = np.asarray(p, float); o = np.argsort(p); r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)) if n1 and n0 else float("nan")


def r2(p, y, m):
    return float(1 - ((p - y)[m] ** 2).sum() / max(((y[m] - y[m].mean()) ** 2).sum(), 1e-9)) if m.sum() > 2 else float("nan")


def tsin(age, d=32):
    f = torch.exp(torch.arange(0, d, 2, device=age.device).float() * (-math.log(100.0) / d)); a = age[..., None] * f
    return torch.cat([torch.sin(a), torch.cos(a)], -1)


class Temporal(torch.nn.Module):
    def __init__(self, din, ncam, d=128):
        super().__init__(); self.inp = torch.nn.Sequential(torch.nn.LayerNorm(din), torch.nn.Linear(din, d)); self.age = torch.nn.Linear(32, d); self.cam = torch.nn.Embedding(ncam, d)
        self.cls = torch.nn.Parameter(torch.zeros(1, 1, d)); self.tr = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(d, 4, 4 * d, 0.1, batch_first=True), 2)
        self.out = torch.nn.Linear(d, 4); self.tok = torch.nn.Linear(d, 1)

    def forward(self, f, age, cam):      # f (b, T, din), age (b, T) seconds, cam (b, T)
        z = self.inp(f) + self.age(tsin(age)) + self.cam(cam); z = torch.cat([self.cls.expand(len(z), 1, -1), z], 1); z = self.tr(z)
        return self.out(z[:, 0]), self.tok(z[:, 1:])[..., 0]


def mlp(din, dout):
    return torch.nn.Sequential(torch.nn.LayerNorm(din), torch.nn.Dropout(0.2), torch.nn.Linear(din, 256), torch.nn.GELU(), torch.nn.Dropout(0.2), torch.nn.Linear(256, 64), torch.nn.GELU(), torch.nn.Linear(64, dout))


def train(model, batches, epochs, lossf, lr=1e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    for ep in range(epochs):
        model.train()
        for b in batches():
            loss = lossf(model, b); opt.zero_grad(); loss.backward(); opt.step()
    model.eval(); return model


def run_group(F, idx, ages, Y, Yf, scene, ncam, gclip, sclip, near_m, seeds=2):
    """F (nframes, din) features; idx (n, T) frame rows (cam-major); ages (T,) seconds; Y (n, 4) targets [near, closing, gap, speed];
    Yf (n, T) per-frame gap truth; -> dict model -> (n, 4) predictions [logit near, logit closing, gap, speed]"""
    n, T = idx.shape; din = F.shape[1]; Ft = torch.tensor(F, device=DEV); cams = torch.tensor(np.repeat(np.arange(ncam), T // ncam), device=DEV)
    age_t = torch.tensor(ages, device=DEV).float(); u = np.unique(scene); np.random.default_rng(0).shuffle(u); folds = np.array_split(u, 5)
    P = {m: np.zeros((n, 4)) for m in ("M0 latest", "M1 concat (no times)", "M2 per-frame gap + slope", "M3 time-aware transformer")}
    yt = torch.tensor(np.c_[Y[:, 0], Y[:, 1], Y[:, 2] / gclip, Y[:, 3] / sclip], device=DEV).float(); yft = torch.tensor(Yf / gclip, device=DEV).float()
    pw = torch.tensor([(1 - Y[:, 0].mean()) / max(Y[:, 0].mean(), 1e-3), (1 - Y[:, 1].mean()) / max(Y[:, 1].mean(), 1e-3)], device=DEV).clamp(max=20)
    sm = torch.tensor(Y[:, 2] < gclip, device=DEV)       # speed only where something is in range
    def head_loss(o, y, m):
        return (torch.nn.functional.binary_cross_entropy_with_logits(o[:, :2], y[:, :2], pos_weight=pw) + torch.nn.functional.huber_loss(o[:, 2], y[:, 2], delta=0.25)
                + (torch.nn.functional.huber_loss(o[:, 3][m], y[:, 3][m], delta=0.25) if m.any() else 0.0))
    latest = [c * (T // ncam) for c in range(ncam)]      # frame 0 (age 0) of each camera
    for part in folds:
        te = np.isin(scene, part); tr = np.where(~te)[0]; tei = np.where(te)[0]; idt = torch.tensor(idx, device=DEV)
        def batches(rows=tr, bs=128):
            perm = np.random.permutation(rows)
            for b in range(0, len(perm), bs): yield torch.tensor(perm[b:b + bs], device=DEV)
        for sd in range(seeds):
            torch.manual_seed(sd); np.random.seed(sd)
            m0 = train(mlp(din * ncam, 4).to(DEV), batches, 40, lambda m, b: head_loss(m(Ft[idt[b][:, latest]].flatten(1)), yt[b], sm[b]))
            m1 = train(mlp(din * T, 4).to(DEV), batches, 40, lambda m, b: head_loss(m(Ft[idt[b]].flatten(1)), yt[b], sm[b]))
            # M2: single-frame gap model on every (decision, frame) of the training rows, with presence logit
            m2 = train(mlp(din, 2).to(DEV), batches, 40, lambda m, b: (torch.nn.functional.huber_loss(m(Ft[idt[b]].reshape(-1, din))[:, 0], yft[b].reshape(-1), delta=0.25)
                                                                     + torch.nn.functional.binary_cross_entropy_with_logits(m(Ft[idt[b]].reshape(-1, din))[:, 1], (yft[b].reshape(-1) < near_m / gclip).float())))
            m3 = Temporal(din, ncam).to(DEV)
            m3 = train(m3, batches, 40, lambda m, b: (lambda o: head_loss(o[0], yt[b], sm[b]) + 0.5 * torch.nn.functional.huber_loss(o[1], yft[b], delta=0.25))(m(Ft[idt[b]], age_t.expand(len(b), T), cams.expand(len(b), T))))
            with torch.no_grad():
                b = torch.tensor(tei, device=DEV)
                P["M0 latest"][tei] += m0(Ft[idt[b][:, latest]].flatten(1)).cpu().numpy() / seeds
                P["M1 concat (no times)"][tei] += m1(Ft[idt[b]].flatten(1)).cpu().numpy() / seeds
                g = m2(Ft[idt[b]].reshape(-1, din)).reshape(len(b), T, 2); gap = g[..., 0].cpu().numpy() * gclip; pres = g[..., 1].cpu().numpy()
                # per camera group the frames' gaps over their ages: slope by least squares (gap rises with age if closing: speed = d gap / d age)
                a = ages[: T // ncam]; A = np.c_[a, np.ones_like(a)]; gm = np.stack([gap[:, c * (T // ncam):(c + 1) * (T // ncam)] for c in range(ncam)], 1).min(1)
                coef = np.linalg.lstsq(A, gm.T, rcond=None)[0]; speed = coef[0]; g0 = gm[:, 0]; ttc = np.where(speed > 0.1, g0 / np.maximum(speed, 0.1), 99.0)
                P["M2 per-frame gap + slope"][tei] += np.c_[pres[:, latest].max(1), -ttc, g0, speed] / seeds
                o = m3(Ft[idt[b]], age_t.expand(len(b), T), cams.expand(len(b), T))[0].cpu().numpy(); P["M3 time-aware transformer"][tei] += o / seeds
    for m in ("M0 latest", "M1 concat (no times)", "M3 time-aware transformer"):
        P[m][:, 2] *= gclip; P[m][:, 3] *= sclip
    return P


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--weights", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--encoders", nargs="+", default=["resnet18", "convnext_tiny", "dinov2_small", "dinov2_reg_small", "depth_anything_v2_small", "siglip2_base"])
    ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    FR = pd.read_parquet(f"{a.data}/frames.parquet"); TR = pd.read_parquet(f"{a.data}/truth.parquet").drop_duplicates(["session", "t"]); D = pd.read_parquet(f"{a.data}/decisions.parquet")
    if a.limit: D = D[D.session.isin(D.session.unique()[: a.limit])]
    fpos = {(s, c, int(t)): i for i, (s, c, t) in enumerate(zip(FR.session, FR.cam, FR.t))}; tpos = {(s, int(t)): i for i, (s, t) in enumerate(zip(TR.session, TR.t))}
    out = []; say = lambda s="": (print(s, flush=True), out.append(s), open(a.out, "w").write("\n".join(out) + "\n"))
    groups = {}
    for gname, cams in (("rear", REAR), ("front", FRONT)):
        idx, keep, Yf = [], [], []
        for i, r in enumerate(D.itertuples()):
            fr = [fpos.get((r.session, c, int(r.t0) - k * STEP)) for c in cams for k in range(K)]; tt = [tpos.get((r.session, int(r.t0) - k * STEP)) for k in range(K)]
            if any(x is None for x in fr) or any(x is None for x in tt): continue
            idx.append(fr); keep.append(i); Yf.append([TR.iloc[x][f"{gname}_gap"] for x in tt] * len(cams))
        groups[gname] = (np.array(idx), np.array(keep), np.array(Yf, float))
    say(f"# Time-aware rear / front heads ({a.data}; {len(D)} decisions; rear sequences {len(groups['rear'][1])}, front {len(groups['front'][1])}; frames 0.4 s apart, 2.4 s)")
    used = sorted({x for g in groups.values() for x in g[0].ravel()}); remap = {x: j for j, x in enumerate(used)}
    imgs = load_images(a.data, list(FR.file.iloc[used])); say(f"{len(used)} frames loaded ({imgs.nbytes / 2 ** 30:.1f} GiB as uint8 {H} x {W})")
    ages = np.tile(np.arange(K) * 0.4, 1)
    for ename in a.encoders:
        try:
            enc = Enc(ename, a.weights)
        except Exception as e:
            say(f"\n## {ename}: could not load ({type(e).__name__}: {str(e)[:120]})"); continue
        try:
            vram, ms = measure(enc, imgs)
            feats = []
            for b in range(0, len(imgs), 256):
                feats.append(enc(torch.from_numpy(imgs[b:b + 256]).to(DEV)).cpu().numpy().astype(np.float32))
            Fall = np.concatenate(feats); nparam = enc.nparam; del enc
            if DEV == "cuda": torch.cuda.empty_cache()
            say(f"\n## {ename}: {nparam / 1e6:.1f} M parameters, feature {Fall.shape[1]} per image; fp16 2-image batch: VRAM peak {vram:.0f} MiB, {ms:.1f} ms")
            say("| group | head | AUC near | AUC closing | R^2 gap | R^2 closing speed | AUC lead moving |"); say("|---|---|---|---|---|---|---|")
            for gname, cams in (("rear", REAR), ("front", FRONT)):
                idx, keep, Yf = groups[gname]; rows = D.iloc[keep]; ncam = len(cams)
                tt = [tpos[(s, int(t))] for s, t in zip(rows.session, rows.t0)]; Tz = TR.iloc[tt]
                gap = Tz[f"{gname}_gap"].to_numpy(float); close = Tz[f"{gname}_close"].to_numpy(float)
                if gname == "rear":
                    near = gap < 15; closing = (gap < 99) & (close > 0.1) & (gap / np.maximum(close, 0.1) < 6); gclip, sclip = 40.0, 10.0; moving = None
                else:
                    near = gap < 20; closing = (gap < 99) & (close > 0.1) & (gap / np.maximum(close, 0.1) < 4); gclip, sclip = 60.0, 15.0
                    moving = Tz.front_speed.to_numpy(float) > 1.0
                Y = np.c_[near, closing, np.clip(gap, 0, gclip), np.where(gap < gclip, np.clip(close, -sclip, sclip), 0.0)].astype(float)
                Yfc = np.clip(Yf, 0, gclip)
                F = Fall[[remap[x] for x in sorted(set(idx.ravel()))]]; lpos = {x: j for j, x in enumerate(sorted(set(idx.ravel())))}
                li = np.vectorize(lpos.get)(idx); ag = np.tile(ages, ncam)
                P = run_group(F, li, ag, Y, Yfc, rows.scene.to_numpy(), ncam, gclip, sclip, 15.0 if gname == 'rear' else 20.0)
                fm = gap < gclip
                for mname, p in P.items():
                    mv = auc(moving[gap < 30], (Tz.ego_speed.to_numpy(float) - p[:, 3])[gap < 30]) if moving is not None else float("nan")   # lead speed = ego speed - closing speed
                    say(f"| {gname} | {mname} | {auc(near, p[:, 0]):.3f} | {auc(closing, p[:, 1]):.3f} | {r2(p[:, 2], Y[:, 2], np.ones(len(Y), bool)):.3f} | {r2(p[:, 3], Y[:, 3], fm):.3f} | {mv:.3f} |")

        except Exception as e:
            import traceback
            say(f"\n## {ename}: FAILED ({type(e).__name__}: {str(e)[:160]})"); print(traceback.format_exc()[-600:], flush=True)
            if DEV == "cuda": torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
