#!/usr/bin/env python3
"""Time-aware rear / front / side heads, v3 = v2 (temporal_heads2.py) + the frame-interval choice + side heads done properly (D349). Changes:
  - several frame-age sets trained on the SAME sequences (default: latest only | 0.4 s x 7 | 0.2 s x 13, all over 2.4 s; the frame sets
    from b1 on have 0.2 s frames, gcol only 0.4 s -> on gcol pass --configs without the 0.2 s set)
  - per group only the frames that group's sequences use are encoded, and the features stay on the GPU (fp16): RAM and speed for 5
    cameras x 0.2 s
  - side: targets occupied (|dx| < 10 m), beside (|dx| < 5 m), closing from behind (-15 < dx < 0 m, faster than us by > 1 m/s), dx and
    relative speed (occupied); the per-frame auxiliary target is that frame's |dx| (rear / front: that frame's gap, as v2)
  - approaching vs receding as its own target for every group: rear / front
    within 30 m closing > 0.5 vs < -0.5 m/s; side within 15 m getting closer vs farther (> 0.5 m/s)
  - metrics also on the decision-time sequences (what the value function sees), and every row twice: out of fold and in-fold (train,
    3,000 training sequences per fold) - the gap shows overfitting
  - --layer 3: ResNet18 layer3 maps (14 x 25 cells x 256) instead of layer4 (7 x 13 x 512): a car's growth between frames spans more cells
  - --final: after the folds, one model per config on all sequences, saved as <out>_<group>_<config>_final.pt for the driver
  - early stopping (10-25 00:4x: the first gcol runs had in-fold AUC 0.99 vs out of fold 0.55-0.75): 15 % of each training fold's scenes
    are held out; after every epoch the masked loss there decides, the best epoch's weights are kept (patience 3, --epochs is the cap);
    --dropout / --wd set the head's dropout and weight decay
Outputs (7): near / occupied, closing (TTC) / beside, fast vs slow / closing from behind, lead moving (front), approaching vs receding,
gap / dx, closing speed / relative speed. Same model as v2 (ResNet18 layer4 7 x 13 cells, per-cell temporal attention with frame ages in seconds, spatial attention, 3 scene folds).
OOF per group: <out>_<group>_oof.npz with P_<config> (P_T1, P_0.4x7, P_0.2x13), plus P1 / P7 / P13 aliases for the value-function test.
    python temporal_heads3.py --data DIR [DIR ...] --weights DIR --out RESULT.md [--groups rear front side_left side_right]
                              [--configs 0 0,4,8,12,16,20,24 0,2,4,6,8,10,12,14,16,18,20,22,24] [--epochs 12] [--layer 4] [--final]
                              (ages in 0.1 s)"""
import argparse, math, os, time
import numpy as np, pandas as pd, torch
from PIL import Image

H, W = 224, 392
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CAMS = {"rear": ("camera_rear_left_70fov", "camera_rear_right_70fov"), "front": ("camera_front_wide_120fov",),
        "side_left": ("camera_cross_left_120fov", "camera_rear_left_70fov"), "side_right": ("camera_cross_right_120fov", "camera_rear_right_70fov")}
# side groups also see the same-side rear camera (10-25 00:5x review: the cross cameras look at about 7-127 deg, so a car behind in the
# adjacent lane - the 'closing from behind' target - is only in the rear camera)
CONFIGS = ["0", "0,4,8,12,16,20,24", "0,2,4,6,8,10,12,14,16,18,20,22,24"]
CELLS = {("resnet18", 4): (7 * 13, 512), ("resnet18", 3): (14 * 25, 256), ("convnext_t", 3): (14 * 24, 384), ("convnext_t", 4): (7 * 12, 768),
         ("dinov3_cnx_t", 3): (14 * 24, 384), ("dinov3_vits16p", 3): (14 * 24, 384)}; NOUT = 7; NB = 5
# DINOv3 (licence granted, "ViT-S+/16"; the DINOv3 License applies if it goes into the submission image):
# dinov3_cnx_t = DINOv3 ConvNeXt-Tiny stage3, dinov3_vits16p = ViT-S+/16 patch tokens (x_norm_patchtokens, 14 x 24 at 224 x 384: the input
# is cropped to a multiple of 16), both web-trained LVD-1689M weights, ImageNet mean / std; code from DINOV3_REPO (/dinov3_repo)
# --enc convnext_t (D355): torchvision ConvNeXt-Tiny (ImageNet-1k), stage3 = /16 like
# ResNet18 layer3 (384 channels, 14 x 24 cells at 224 x 392), stage4 for --layer 4
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
OUT = []


def say(path, s=""):
    print(s, flush=True); OUT.append(s); open(path, "w").write("\n".join(OUT) + "\n")


def auc(y, p):
    y = np.asarray(y, bool); p = np.asarray(p, float); o = np.argsort(p); r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)) if n1 and n0 else float("nan")


def r2(p, y):
    return float(1 - ((p - y) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-9)) if len(y) > 2 else float("nan")


def cname(ages):
    return "T1" if len(ages) == 1 else f"{(ages[1] - ages[0]) / 10:.1f}x{len(ages)}"


class DinoCnx(torch.nn.Module):
    def __init__(self, m, upto):
        super().__init__(); self.m, self.upto = m, upto

    def forward(self, x):
        for i in range(self.upto):
            x = self.m.stages[i](self.m.downsample_layers[i](x))
        return x


class DinoVit(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x):
        x = x[..., :x.shape[-2] // 16 * 16, :x.shape[-1] // 16 * 16]; n, _, h, w = x.shape
        t = self.m.forward_features(x)["x_norm_patchtokens"]                    # (n, h/16 * w/16, C)
        return t.transpose(1, 2).reshape(n, t.shape[-1], h // 16, w // 16)


def trunk(wdir, layer=4, enc="resnet18"):
    """the frozen image trunk: ResNet18 up to layer3 / layer4, ConvNeXt-Tiny up to stage3 / stage4, or DINOv3 (ConvNeXt-T stage3, ViT-S+/16)"""
    import torchvision
    if enc.startswith("dinov3"):
        import sys as _s; _s.path.insert(0, os.environ.get("DINOV3_REPO", "/dinov3_repo"))
        from dinov3.hub.backbones import dinov3_convnext_tiny, dinov3_vits16plus
        if enc == "dinov3_cnx_t":
            return DinoCnx(dinov3_convnext_tiny(pretrained=True, weights=f"{wdir}/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth"), 3 if layer == 3 else 4).eval()
        return DinoVit(dinov3_vits16plus(pretrained=True, weights=f"{wdir}/dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth")).eval()
    if enc == "convnext_t":
        m = torchvision.models.convnext_tiny(); m.load_state_dict(torch.load(f"{wdir}/convnext_tiny-983f1562.pth", map_location="cpu"))
        return m.features[:6 if layer == 3 else 8].eval()
    m = torchvision.models.resnet18(); m.load_state_dict(torch.load(f"{wdir}/resnet18-f37072fd.pth", map_location="cpu"))
    return torch.nn.Sequential(*[m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4][:8 if layer == 4 else 7]).eval()


def encode(files, wdir, layer=4, enc="resnet18"):
    """trunk feature maps (n, cells, channels), fp16, kept on DEV"""
    from concurrent.futures import ThreadPoolExecutor
    net = trunk(wdir, layer, enc).to(DEV)
    if DEV == "cuda" and not enc.startswith("dinov3"): net = net.half()        # DINOv3: fp32 weights under bf16 autocast
    out = torch.zeros((len(files), *CELLS[(enc, layer)]), dtype=torch.float16, device=DEV)
    def load(i):
        return np.asarray(Image.open(files[i]).convert("RGB").resize((W, H), Image.BILINEAR)).transpose(2, 0, 1)
    with ThreadPoolExecutor(16) as ex:
        for b in range(0, len(files), 256):
            x = torch.from_numpy(np.stack(list(ex.map(load, range(b, min(b + 256, len(files))))))).to(DEV).float() / 255.0
            x = (x - MEAN.to(DEV)) / STD.to(DEV)
            dino = enc.startswith("dinov3")
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=DEV == "cuda" and dino):
                f = net(x.half() if DEV == "cuda" and not dino else x)            # (n, channels, h, w)
            out[b:b + len(f)] = f.flatten(2).transpose(1, 2).half()          # (n, cells, channels)
    return out


def age_enc(a, d=16):
    f = torch.exp(torch.arange(0, d, 2, device=a.device).float() * (-math.log(50.0) / d)); x = a[..., None] * f
    return torch.cat([torch.sin(x), torch.cos(x)], -1)


class STHead(torch.nn.Module):
    """per cell temporal attention (frame ages), then spatial attention over cells x cameras with a CLS token (as v2)"""
    def __init__(self, ncam, nout, d=64, ncell=91, nch=512, drop=0.1):
        super().__init__()
        self.proj = torch.nn.Linear(nch, d); self.age = torch.nn.Linear(16, d); self.cell = torch.nn.Parameter(torch.zeros(1, ncam * ncell, d)); torch.nn.init.normal_(self.cell, std=0.02)
        self.tt = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(d, 4, 2 * d, drop, batch_first=True), 1)
        self.st = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(d, 4, 2 * d, drop, batch_first=True), 2)
        self.cls = torch.nn.Parameter(torch.zeros(1, 1, d)); self.out = torch.nn.Linear(d, nout); self.frame_gap = torch.nn.Linear(d, 1)

    def forward(self, f, ages):          # f (b, C, T, cells, channels), ages (T,) seconds, ages[0] = 0
        b, C, T, N, _ = f.shape
        z = self.proj(f.float()) + self.age(age_enc(ages))[None, None, :, None, :]
        z = z.permute(0, 1, 3, 2, 4).reshape(b * C * N, T, -1)
        z = self.tt(z)
        fg = self.frame_gap(z.reshape(b, C * N, T, -1).mean(1))[..., 0]
        zc = z[:, 0].reshape(b, C * N, -1) + self.cell
        zc = self.st(torch.cat([self.cls.expand(b, 1, -1), zc], 1))
        return self.out(zc[:, 0]), fg


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", nargs="+", required=True); ap.add_argument("--weights", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--groups", nargs="+", default=["rear", "front", "side_left", "side_right"]); ap.add_argument("--configs", nargs="+", default=CONFIGS)
    ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--limit", type=int, default=None); ap.add_argument("--layer", type=int, default=4, choices=(3, 4))
    ap.add_argument("--final", action="store_true"); ap.add_argument("--dropout", type=float, default=0.1); ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--patience", type=int, default=3); ap.add_argument("--no-es", action="store_true", help="no early stopping (all --epochs)")
    ap.add_argument("--pw", choices=("all", "masked"), default="all", help="pos_weight from all training rows (the 00:33 runs, best gcol AUC) or the masked ones")
    ap.add_argument("--enc", choices=("resnet18", "convnext_t", "dinov3_cnx_t", "dinov3_vits16p"), default="resnet18")
    a = ap.parse_args(); NC, CH = CELLS[(a.enc, a.layer)]
    cfgs = [[int(x) for x in c.split(",")] for c in a.configs]; allages = sorted({x for c in cfgs for x in c})
    FR, TR, DE = [], [], []
    for d in a.data:
        f = pd.read_parquet(f"{d}/frames.parquet"); f["path"] = [os.path.join(d, x) for x in f.file]; FR.append(f)
        TR.append(pd.read_parquet(f"{d}/truth.parquet").drop_duplicates(["session", "t"])); DE.append(pd.read_parquet(f"{d}/decisions.parquet"))
    FR = pd.concat(FR, ignore_index=True); TR = pd.concat(TR, ignore_index=True).drop_duplicates(["session", "t"]); DE = pd.concat(DE, ignore_index=True)
    if a.limit:
        keep = FR.session.drop_duplicates().iloc[:a.limit]; FR = FR[FR.session.isin(keep)]; TR = TR[TR.session.isin(keep)]
    tpos = TR.set_index(["session", "t"]); tkeys = [(s, int(t)) for s, t in zip(TR.session, TR.t)]
    scene = dict(zip(FR.session, FR.scene)); dec = set(zip(DE.session, DE.t0.astype(np.int64)))
    say(a.out, f"# Time-aware heads v3 ({', '.join(a.data)}; {len(FR)} frames, {TR.session.nunique()} drives; configs "
               f"{', '.join(cname(c) for c in cfgs)} (ages in s: {[[x / 10 for x in c] for c in cfgs]}); {a.enc} {'layer' if a.enc == 'resnet18' else 'stage'}{a.layer} {NC} cells x {CH}; "
               f"{'all ' + str(a.epochs) + ' epochs' if a.no_es else f'early stopping on 15 % held-out training scenes (cap {a.epochs} epochs, patience {a.patience})'}; dropout {a.dropout}, weight decay {a.wd}; {DEV})")
    for g in a.groups:
        cams = CAMS[g]; sub = FR[FR.cam.isin(cams)].reset_index(drop=True)
        fpos = {(s, c, int(t)): i for i, (s, c, t) in enumerate(zip(sub.session, sub.cam, sub.t))}
        seq, keys = [], []
        for s, t in tkeys:
            ids = [[fpos.get((s, c, t - k * 100_000)) for k in allages] for c in cams]
            if any(x is None for r in ids for x in r): continue
            seq.append(ids); keys.append((s, t))
        if not seq: say(a.out, f"\n## {g}: no sequences (no {cams} frames at ages {allages} x 0.1 s)"); continue
        seq = np.array(seq); used, inv = np.unique(seq, return_inverse=True); seq = inv.reshape(seq.shape)
        t0 = time.time(); F = encode(list(sub.path.iloc[used]), a.weights, a.layer, a.enc)
        tz = tpos.loc[keys]; n = len(seq); sc = np.array([scene[s] for s, _ in keys]); isdec = np.array([k in dec for k in keys])
        if g in ("rear", "front"):
            gap = tz[f"{g}_gap"].to_numpy(float); close = tz[f"{g}_close"].to_numpy(float); near_m, ttc_m, gclip = (15, 6, 40) if g == "rear" else (20, 4, 60)
            mv = (tz.front_speed.to_numpy(float) > 1.0) if g == "front" else np.zeros(n, bool)
            in30 = gap < 30; fast = in30 & (close > 2); slow = in30 & (close > 0) & (close < 1); appr = in30 & (close > 0.5); rece = in30 & (close < -0.5)
            Y = np.c_[gap < near_m, (gap < 99) & (close > 0.1) & (gap / np.maximum(close, 0.1) < ttc_m), fast, mv, appr, np.clip(gap, 0, gclip) / 10, np.where(gap < gclip, np.clip(close, -10, 10), 0) / 3].astype(np.float32)
            Mk = np.c_[np.ones(n), np.ones(n), fast | slow, in30 if g == "front" else np.zeros(n), appr | rece, np.ones(n), gap < gclip].astype(np.float32)
            fa = np.stack([tpos[f"{g}_gap"].reindex([(s, t - k * 100_000) for k in allages]).to_numpy(float) for s, t in keys]); fa = np.clip(fa, 0, gclip) / 10
        else:
            side = "left" if g == "side_left" else "right"; dx = tz[f"{side}_dx"].to_numpy(float); rel = tz[f"{side}_rel"].to_numpy(float)
            pres = np.abs(dx) < 10; beside = np.abs(dx) < 5; behind = (dx > -15) & (dx < 0) & (rel > 1.0); in15 = np.abs(dx) < 15
            appr = in15 & (((dx < 0) & (rel > 0.5)) | ((dx >= 0) & (rel < -0.5))); rece = in15 & (((dx < 0) & (rel < -0.5)) | ((dx >= 0) & (rel > 0.5)))
            Y = np.c_[pres, beside, behind, np.zeros(n), appr, np.clip(dx, -15, 15) / 5, np.clip(rel, -10, 10) / 3].astype(np.float32)
            Mk = np.c_[np.ones(n), np.ones(n), np.ones(n), np.zeros(n), appr | rece, pres, pres].astype(np.float32)
            fa = np.stack([tpos[f"{side}_dx"].reindex([(s, t - k * 100_000) for k in allages]).to_numpy(float) for s, t in keys]); fa = np.clip(np.abs(fa), 0, 15) / 5
        fm = np.isfinite(fa).astype(np.float32); fa = np.nan_to_num(fa).astype(np.float32); nb = NB
        say(a.out, f"\n## {g} ({', '.join(cams)}): {n} sequences ({isdec.sum()} at decisions), {len(np.unique(sc))} scenes; encoded {len(used)} frames in {time.time() - t0:.0f} s ({F.numel() * 2 / 2 ** 30:.1f} GiB on {DEV})")
        u = np.unique(sc); np.random.default_rng(0).shuffle(u); folds = np.array_split(u, 3)
        Yd, Md, FAd, FMd = (torch.from_numpy(x).to(DEV) for x in (Y, Mk, fa, fm)); res = {}; rtr = {}
        for cfg in cfgs:
            pos = [allages.index(x) for x in cfg]; T = len(cfg); ages_t = torch.tensor([x / 10 for x in cfg], device=DEV)
            S = torch.from_numpy(seq[:, :, pos].copy()).to(DEV); P = np.zeros((n, NOUT)); PT = np.full((n, NOUT), np.nan); t1 = time.time()
            eps = []
            for part in folds + ([None] if a.final else []):
                te = np.isin(sc, part) if part is not None else np.zeros(n, bool); tr = np.where(~te)[0]; tei = np.where(te)[0]
                trs = np.unique(sc[tr]); np.random.default_rng(7).shuffle(trs); hv = np.isin(sc[tr], trs[:max(1, int(0.15 * len(trs)))])
                fit_i, val_i = (tr, tr[:0]) if a.no_es else (tr[~hv], tr[hv])
                torch.manual_seed(0); model = STHead(len(cams), NOUT, ncell=NC, nch=CH, drop=a.dropout).to(DEV); opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=a.wd)
                pw = torch.tensor([min((1 - p_) / max(p_, 1e-3), 20) for p_ in ((float(Y[fit_i, i][Mk[fit_i, i] > 0].mean()) if (Mk[fit_i, i] > 0).any() else 0.5) if a.pw == "masked" else float(Y[fit_i, i].mean()) for i in range(nb))], device=DEV)

                def lossf(ib):
                    f = F[S[ib].reshape(-1)].reshape(len(ib), len(cams), T, NC, CH); o, fg = model(f, ages_t); y = Yd[ib]; m = Md[ib]
                    lb = (torch.nn.functional.binary_cross_entropy_with_logits(o[:, :nb], y[:, :nb], pos_weight=pw, reduction="none") * m[:, :nb]).sum() / m[:, :nb].sum().clamp(min=1)
                    lr_ = (torch.nn.functional.huber_loss(o[:, nb:], y[:, nb:], reduction="none", delta=0.25) * m[:, nb:]).sum() / m[:, nb:].sum().clamp(min=1)
                    fmb = FMd[ib][:, pos]; la = (torch.nn.functional.huber_loss(fg, FAd[ib][:, pos], reduction="none", delta=0.25) * fmb).sum() / fmb.sum().clamp(min=1)
                    return lb + lr_ + 0.3 * la
                best, best_state, best_ep, bad = np.inf, None, a.epochs, 0
                for ep in range(a.epochs):
                    model.train(); perm = np.random.default_rng(ep).permutation(fit_i)
                    for b in range(0, len(perm), 32):
                        loss = lossf(torch.from_numpy(perm[b:b + 32]).to(DEV)); opt.zero_grad(); loss.backward(); opt.step()
                    if len(val_i):
                        model.eval()
                        with torch.no_grad():
                            vl = float(np.mean([lossf(torch.from_numpy(val_i[b:b + 256]).to(DEV)).item() for b in range(0, len(val_i), 256)]))
                        if vl < best - 1e-4:
                            best, best_ep, bad = vl, ep + 1, 0; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                        else:
                            bad += 1
                            if bad >= a.patience: break
                if best_state is not None: model.load_state_dict(best_state)
                eps.append(best_ep); tr = fit_i
                model.eval()
                if part is None:      # --final: the model on all sequences for the driver
                    torch.save({"state": model.state_dict(), "group": g, "cams": cams, "ages": [x / 10 for x in cfg], "layer": a.layer, "enc": a.enc, "nout": NOUT,
                                "ncell": NC, "nch": CH}, a.out.replace(".md", f"_{g}_{cname(cfg)}_final.pt")); continue
                sub_tr = np.random.default_rng(1).choice(tr, min(len(tr), 3000), replace=False)      # in-fold rows: the train side of the gap
                with torch.no_grad():
                    for idx, dst in ((tei, P), (sub_tr, PT)):
                        for b in range(0, len(idx), 64):
                            ib = torch.from_numpy(idx[b:b + 64]).to(DEV); f = F[S[ib].reshape(-1)].reshape(len(ib), len(cams), T, NC, CH)
                            dst[idx[b:b + 64]] = model(f, ages_t)[0].cpu().numpy()
            res[cname(cfg)] = P; rtr[cname(cfg)] = PT; print(f"{g} {cname(cfg)} done in {time.time() - t1:.0f} s, epochs kept per fold {eps}", flush=True)
            say(a.out, f"{cname(cfg)}: epochs kept per fold (early stopping) {eps}")
        alias = {"T1": "P1", "0.4x7": "P7", "0.2x13": "P13"}
        np.savez(a.out.replace('.md', f'_{g}_oof.npz'), session=np.array([k[0] for k in keys]), t=np.array([k[1] for k in keys]),
                 **{f"P_{c}": P for c, P in res.items()}, **{alias[c]: P for c, P in res.items() if c in alias})
        for setname, sm in (("all sequence ends", np.ones(n, bool)), ("decision times", isdec)):
            if g in ("rear", "front"):
                say(a.out, f"{setname}: vehicle within 30 m {in30[sm].mean():.1%} ({in30[sm].sum()}), fast {fast[sm].sum()}, slow {slow[sm].sum()}" + (f", lead moving {mv[sm & in30].sum()} of {(sm & in30).sum()}" if g == "front" else ""))
                say(a.out, "| frames | AUC near | AUC closing | AUC fast vs slow (within 30 m) | AUC approaching vs receding (within 30 m) | R^2 gap (within 30 m) | R^2 closing speed (within 30 m) | AUC lead moving (within 30 m) |"); say(a.out, "|---|---|---|---|---|---|---|---|")
                for c in res:
                    for lab, P, ok in ((c, res[c], np.ones(n, bool)), (f"{c} train (in-fold)", rtr[c], np.isfinite(rtr[c][:, 0]))):
                        q = sm & ok; fs = (fast | slow) & q; ar = (appr | rece) & q; w = in30 & q; yg = np.clip(gap, 0, gclip); yc = np.clip(close, -10, 10)
                        say(a.out, f"| {lab} | {auc(Y[q, 0], P[q, 0]):.3f} | {auc(Y[q, 1], P[q, 1]):.3f} | {auc(fast[fs], P[fs, 2]):.3f} | {auc(appr[ar], P[ar, 4]):.3f} | {r2(P[w, 5] * 10, yg[w]):.3f} | "
                            f"{r2(P[w, 6] * 3, yc[w]):.3f} | {auc(mv[w], P[w, 3]) if g == 'front' else float('nan'):.3f} |")
            else:
                say(a.out, f"{setname}: occupied (10 m) {pres[sm].mean():.1%} ({pres[sm].sum()}), beside (5 m) {beside[sm].sum()}, closing from behind {behind[sm].sum()}, getting closer {appr[sm].sum()} / farther {rece[sm].sum()}")
                say(a.out, "| frames | AUC occupied (10 m) | AUC beside (5 m) | AUC closing from behind | AUC closer vs farther | R^2 dx (occupied) | R^2 rel speed (occupied) |"); say(a.out, "|---|---|---|---|---|---|---|")
                for c in res:
                    for lab, P, ok in ((c, res[c], np.ones(n, bool)), (f"{c} train (in-fold)", rtr[c], np.isfinite(rtr[c][:, 0]))):
                        q = sm & ok; w = pres & q; ar = (appr | rece) & q
                        say(a.out, f"| {lab} | {auc(pres[q], P[q, 0]):.3f} | {auc(beside[q], P[q, 1]):.3f} | {auc(behind[q], P[q, 2]):.3f} | {auc(appr[ar], P[ar, 4]):.3f} | {r2(P[w, 5] * 5, np.clip(dx, -15, 15)[w]):.3f} | "
                            f"{r2(P[w, 6] * 3, np.clip(rel, -10, 10)[w]):.3f} |")
        del F
        if DEV == "cuda": torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
