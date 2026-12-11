#!/usr/bin/env python3
"""Dedicated traffic-light classifier on camera crops (LIGHT_CROP_RULES.md). The light head on the frozen vision v1.4 (light_train.py, JEV_LIGHT_LABELS.md) failed (R<->G swaps 16-21 %): the
v1.4 memory carries little light colour. Here a separate small image model sees the stored 512x288 frames directly.
  classes  R / G / Y / N (N = no light controls our lane); U (unclear) is not trained on
  labels   Jev consensus (jev_light/labels.parquet: jev-1.13 and 1.14 same class, both conf >= 0.6), train split only (dg6 / dg6r train
           scenes; no val182 / 441 scene anywhere in the labels)
  input    front tele 30fov, top 60 % of the frame at full stored width (512 x 172); variant "tw" adds the front wide 120fov top 60 % through
           the same backbone (features concatenated). Train-time augmentation: +-8 px shift, brightness / contrast 0.8-1.2 (no hue or
           saturation change: they would change the light colour), horizontal flip
  model    torchvision resnet18 or mobilenet_v3_small, ImageNet weights from the local torch cache; class weights 1 / sqrt(freq)
  select   epoch with the best val_in balanced accuracy (val_in = held-out frames of training scenes); then once: h3 / b2hold (dg6 scenes never
           trained on, Jev-consensus labels) and eval_light (Claude-reviewed h3 + b2hold frames: `label` = Claude where reviewed, else
           consensus; U dropped) and eval_light_claude (only the Claude-labelled frames)
In the driver the 1920x1080 tele image is resized to 512x288 (PIL bilinear, as dg6_extract.py) before the crop, so train and drive see the
same pixels.
    python light_crop.py train --out DIR --arch resnet18 --cams t [--epochs 6]
    python light_crop.py eval --out DIR --splits h3 b2hold eval_light eval_light_claude
    python light_crop.py predict --ckpt DIR/best.pt --frames FRAMES.parquet --out PRED.parquet   (columns tele[, wide]; returns p_R..p_N)"""
import argparse, io, json, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

J = "<SFT_ROOT>/vf_frames/vm_runs/vm_v15/jev_light"
CLS = ["R", "G", "Y", "N"]
H_CROP = 172                      # top 60 % of 288
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def load_img(path, train=False, rng=None):
    im = Image.open(path).convert("RGB")
    if im.size != (512, 288):
        im = im.resize((512, 288), Image.BILINEAR)
    a = np.asarray(im, dtype=np.uint8)
    if train:
        dy = int(rng.integers(0, 9)); dx = int(rng.integers(-8, 9))
        a = a[dy:dy + H_CROP]; a = np.roll(a, dx, axis=1)
        if rng.random() < 0.5: a = a[:, ::-1]
    else:
        a = a[:H_CROP]
    x = torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float() / 255.0
    if train:
        b = float(rng.uniform(0.8, 1.2)); c = float(rng.uniform(0.8, 1.2)); m = x.mean()
        x = ((x - m) * c + m) * b; x = x.clamp(0, 1)
    return (x - MEAN) / STD


class DS(torch.utils.data.Dataset):
    def __init__(self, df, cams, train):
        self.df = df.reset_index(drop=True); self.cams = cams; self.train = train
        self.y = self.df["y"].to_numpy() if "y" in self.df else np.zeros(len(self.df), int)

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        rng = np.random.default_rng((os.getpid() * 1000003 + i * 7919 + int(time.time() * 1e3)) % 2**32) if self.train else None
        r = self.df.iloc[i]; xs = [load_img(r.tele, self.train, rng)]
        if "w" in self.cams: xs.append(load_img(r.wide, self.train, rng))
        return torch.stack(xs), int(self.y[i])


class Net(nn.Module):
    def __init__(self, arch, ncam):
        super().__init__()
        import torchvision.models as tvm
        if arch == "resnet18":
            m = tvm.resnet18(); m.load_state_dict(torch.load(os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth"), map_location="cpu"))
            m.fc = nn.Identity(); d = 512
        elif arch == "mnv3s":
            m = tvm.mobilenet_v3_small(); m.load_state_dict(torch.load(os.path.expanduser("~/.cache/torch/hub/checkpoints/mobilenet_v3_small-047dcff4.pth"), map_location="cpu"))
            m.classifier = nn.Identity(); d = 576
        else:
            raise ValueError(arch)
        self.bb = m; self.ncam = ncam; self.head = nn.Sequential(nn.Linear(d * ncam, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, len(CLS)))

    def forward(self, x):                      # x: B, ncam, 3, H, W
        B = x.shape[0]; f = self.bb(x.flatten(0, 1)).view(B, -1)
        return self.head(f)


def frames(split):
    L = pd.read_parquet(f"{J}/labels.parquet")
    if split in ("eval_light", "eval_light_claude"):
        E = pd.read_parquet(f"{J}/eval_light.parquet")
        if split == "eval_light_claude":
            E = E[E.labeller == "claude"]
        E = E[E.label.isin(CLS)].copy(); E["y"] = E.label.map({c: i for i, c in enumerate(CLS)}); return E
    L = L[(L.split == split) & L.hard.isin(CLS)].copy(); L["y"] = L.hard.map({c: i for i, c in enumerate(CLS)}); return L


def run_eval(model, df, cams, dev, bs=128, workers=8):
    dl = torch.utils.data.DataLoader(DS(df, cams, False), batch_size=bs, shuffle=False, num_workers=workers)
    P = []
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, _ in dl:
            P.append(F.softmax(model(x.to(dev, non_blocking=True)).float(), -1).cpu().numpy())
    return np.concatenate(P)


def metrics(df, P, nboot=500, seed=0):
    y = df["y"].to_numpy(); yh = P.argmax(1); sc = df["scene"].to_numpy()
    def stats(idx):
        yy, hh = y[idx], yh[idx]
        rec = [float((hh[yy == k] == k).mean()) if (yy == k).any() else np.nan for k in range(len(CLS))]
        rg = ((yy == 0) & (hh == 1)) | ((yy == 1) & (hh == 0)); nrg = ((yy == 0) | (yy == 1)).sum()
        return dict(acc=float((yy == hh).mean()), bal=float(np.nanmean(rec)), rg_swap=float(rg.sum() / max(nrg, 1)),
                    **{f"rec_{c}": r for c, r in zip(CLS, rec)},
                    **{f"prec_{c}": (float((yy[hh == k] == k).mean()) if (hh == k).any() else np.nan) for k, c in enumerate(CLS)})
    point = stats(np.arange(len(y)))
    scenes = np.unique(sc); by = {s: np.where(sc == s)[0] for s in scenes}; rng = np.random.default_rng(seed); B = []
    for _ in range(nboot):
        pick = rng.choice(scenes, len(scenes)); idx = np.concatenate([by[s] for s in pick]); B.append(stats(idx))
    ci = {k: (float(np.nanpercentile([b[k] for b in B], 5)), float(np.nanpercentile([b[k] for b in B], 95))) for k in ("acc", "bal", "rg_swap")}
    cm = pd.crosstab(pd.Series([CLS[i] for i in y], name="label"), pd.Series([CLS[i] for i in yh], name="pred"))
    return point, ci, cm


def train(a):
    os.makedirs(a.out, exist_ok=True); dev = "cuda"; torch.manual_seed(a.seed); np.random.seed(a.seed)
    tr = frames("train"); va = frames("val_in")
    cnt = tr.y.value_counts().reindex(range(len(CLS)), fill_value=1).to_numpy(); w = 1 / np.sqrt(cnt); w = w / w.mean()
    model = Net(a.arch, len(a.cams)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    # sample Y frames 4x (very rare), the rest uniform
    sw = np.where(tr.y.to_numpy() == 2, 4.0, 1.0)
    n_ep = a.clips; sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * (n_ep // a.bs) + 10, pct_start=0.1)
    log = open(f"{a.out}/train.log", "a"); best = -1
    def say(s): print(s, flush=True); log.write(time.strftime("%m-%d %H:%M:%S ") + s + "\n"); log.flush()
    say(f"ARGS {json.dumps(vars(a))}; train {len(tr)} {dict(zip(CLS, cnt.tolist()))} class w {np.round(w, 2).tolist()}; val_in {len(va)}")
    cw = torch.tensor(w, dtype=torch.float32, device=dev)
    for ep in range(a.epochs):
        model.train(); t0 = time.time()
        smp = torch.utils.data.WeightedRandomSampler(sw, n_ep, replacement=True)
        dl = torch.utils.data.DataLoader(DS(tr, a.cams, True), batch_size=a.bs, sampler=smp, num_workers=a.workers, drop_last=True, persistent_workers=False)
        tot = 0.0; n = 0
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(x).float(), y, weight=cw, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tot += float(loss); n += 1
        P = run_eval(model, va, a.cams, dev, workers=a.workers); pt, ci, cm = metrics(va, P, nboot=100)
        say(f"EPOCH {ep} loss {tot / max(n, 1):.4f} val_in acc {pt['acc']:.3f} bal {pt['bal']:.3f} rg_swap {pt['rg_swap']:.3f} ({time.time() - t0:.0f} s)")
        torch.save({"model": model.state_dict(), "arch": a.arch, "cams": a.cams, "ep": ep}, f"{a.out}/ep{ep}.pt")
        if pt["bal"] > best:
            best = pt["bal"]; torch.save({"model": model.state_dict(), "arch": a.arch, "cams": a.cams, "ep": ep}, f"{a.out}/best.pt"); say(f"best -> ep {ep}")
    say("TRAIN_DONE")


def load_model(ckpt, dev="cuda"):
    c = torch.load(ckpt, map_location="cpu"); m = Net(c["arch"], len(c["cams"])); m.load_state_dict(c["model"]); return m.to(dev).eval(), c["cams"]


def evaluate(a):
    model, cams = load_model(f"{a.out}/best.pt"); log = open(f"{a.out}/train.log", "a"); res = {}
    for sp in a.splits:
        df = frames(sp); P = run_eval(model, df, cams, "cuda", workers=a.workers); pt, ci, cm = metrics(df, P)
        np.savez(f"{a.out}/pred_{sp}.npz", P=P, y=df.y.to_numpy(), frame=df.frame_id.to_numpy() if "frame_id" in df else np.arange(len(df)))
        res[sp] = dict(n=len(df), scenes=int(df.scene.nunique()), point=pt, ci=ci, cm=cm.to_dict())
        line = f"EVAL {sp} n {len(df)} scenes {df.scene.nunique()} acc {pt['acc']:.3f} [{ci['acc'][0]:.3f}, {ci['acc'][1]:.3f}] bal {pt['bal']:.3f} [{ci['bal'][0]:.3f}, {ci['bal'][1]:.3f}] rg_swap {pt['rg_swap']:.3f} [{ci['rg_swap'][0]:.3f}, {ci['rg_swap'][1]:.3f}] " + \
               " ".join(f"rec_{c} {pt[f'rec_{c}']:.2f}" for c in CLS) + " | " + " ".join(f"prec_{c} {pt[f'prec_{c}']:.2f}" for c in CLS)
        print(line, flush=True); log.write(time.strftime("%m-%d %H:%M:%S ") + line + "\n"); print(cm.to_string(), flush=True); log.write(cm.to_string() + "\n"); log.flush()
    json.dump(res, open(f"{a.out}/eval.json", "w"), indent=1, default=str)


def predict(a):
    model, cams = load_model(a.ckpt); df = pd.read_parquet(a.frames); df["y"] = 0
    P = run_eval(model, df, cams, "cuda", workers=a.workers)
    out = df.drop(columns=["y"]).copy()
    for i, c in enumerate(CLS): out[f"p_{c}"] = P[:, i]
    out["light"] = [CLS[i] for i in P.argmax(1)]; out.to_parquet(a.out, index=False); print("wrote", a.out, len(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--out", required=True); ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--cams", default="t"); ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--clips", type=int, default=24000)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--splits", nargs="*", default=["h3", "b2hold", "eval_light", "eval_light_claude"])
    ap.add_argument("--ckpt"); ap.add_argument("--frames"); a = ap.parse_args()
    {"train": train, "eval": evaluate, "predict": predict}[a.cmd](a)
