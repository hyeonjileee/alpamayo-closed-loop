#!/usr/bin/env python3
"""Early-fusion heads: frames stacked channel-wise into a fine-tuned ResNet18 (two frames stacked into the encoder and the encoder trained; D349, D350).
temporal_heads3.py keeps the ResNet18 frozen and compares 7 x 13 feature maps over time; there a follower's growth between frames is a
sub-cell change of frozen features, and the rear 'fast vs slow' stayed near chance (D348 / D339). Here the first convolution sees the
pixels of all frames at once (conv1 inflated to 3 x K channels: the newest frame's channels start from the ImageNet weights, the older
frames' from zero, so training starts as the single-frame network and learns the motion filters), and the whole network is fine-tuned
(backbone lr 1e-4, head 1e-3, weight decay 0.05, AMP). After layer4 the same spatial head as temporal_heads3 (STHead with T = 1: cells
x cameras attention with a CLS token) gives the 7 outputs of temporal_heads3 (near / closing / fast vs slow / lead moving / approaching vs
receding / gap / closing speed; side: occupied / beside / closing from behind / - / closer vs farther / dx / relative speed).
Same sequences, targets, 3 scene folds and report as temporal_heads3 (out of fold and in-fold rows: the gap is the overfitting check);
several age sets on the same sequences (default 0+0.4 s, 0+0.8 s, 0+0.4+0.8 s). Frames are decoded once to uint8 (224 x 392) and kept on
the GPU when they fit. OOF: <out>_<group>_oof.npz with P_EF<ages>; --final: <out>_<group>_EF<ages>_final.pt (backbone + head).
Early stopping as temporal_heads3 (15 % of each training fold's scenes held out, best epoch kept, patience 2; --epochs is the cap).
    python temporal_heads4.py --data DIR [DIR ...] --weights DIR --out RESULT.md [--groups rear front side_left side_right]
                              [--ages 0,4 0,8 0,4,8] [--epochs 6] [--final]        (ages in 0.1 s)"""
import argparse, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import temporal_heads3 as TH, heads_common as HC  # noqa: E402  (STHead, CAMS, say; targets and report)

H, W = 224, 392
DEV = TH.DEV


def ename(ages):
    return "EF" + "+".join(f"{a / 10:g}" for a in ages)


class EFNet(torch.nn.Module):
    def __init__(self, ncam, K, wfile, nout=TH.NOUT):
        super().__init__()
        import torchvision
        r = torchvision.models.resnet18(); r.load_state_dict(torch.load(wfile, map_location="cpu"))
        c1 = torch.nn.Conv2d(3 * K, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            c1.weight.zero_(); c1.weight[:, :3] = r.conv1.weight          # newest frame = ImageNet weights, older frames start at 0
        self.trunk = torch.nn.Sequential(c1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
        self.head = TH.STHead(ncam, nout); self.ncam, self.K = ncam, K
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406] * K).view(1, 3 * K, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225] * K).view(1, 3 * K, 1, 1))

    def forward(self, x):            # x (b, C, K, 3, H, W) uint8, K ordered newest first
        b = x.shape[0]
        x = x.reshape(b * self.ncam, self.K * 3, H, W).float() / 255.0
        f = self.trunk((x - self.mean) / self.std)                        # (b C, 512, 7, 13)
        f = f.flatten(2).transpose(1, 2).reshape(b, self.ncam, 1, 91, 512)
        o, _ = self.head(f, torch.zeros(1, device=x.device))
        return o


def decode(files):
    def load(p):
        return np.asarray(Image.open(p).convert("RGB").resize((W, H), Image.BILINEAR)).transpose(2, 0, 1)
    with ThreadPoolExecutor(16) as ex:
        return np.stack(list(ex.map(load, files)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", nargs="+", required=True); ap.add_argument("--weights", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--groups", nargs="+", default=["rear", "front"]); ap.add_argument("--ages", nargs="+", default=["0,4", "0,8", "0,4,8"])
    ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--limit", type=int, default=None); ap.add_argument("--final", action="store_true")
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--patience", type=int, default=2); a = ap.parse_args()
    sets = [[int(x) for x in s.split(",")] for s in a.ages]; allages = sorted({x for s in sets for x in s})
    FR, TR, DE = [], [], []
    for d in a.data:
        f = pd.read_parquet(f"{d}/frames.parquet"); f["path"] = [os.path.join(d, x) for x in f.file]; FR.append(f)
        TR.append(pd.read_parquet(f"{d}/truth.parquet").drop_duplicates(["session", "t"])); DE.append(pd.read_parquet(f"{d}/decisions.parquet"))
    FR = pd.concat(FR, ignore_index=True); TR = pd.concat(TR, ignore_index=True).drop_duplicates(["session", "t"]); DE = pd.concat(DE, ignore_index=True)
    if a.limit:
        keep = FR.session.drop_duplicates().iloc[:a.limit]; FR = FR[FR.session.isin(keep)]; TR = TR[TR.session.isin(keep)]
    tpos = TR.set_index(["session", "t"]); tkeys = [(s, int(t)) for s, t in zip(TR.session, TR.t)]
    scene = dict(zip(FR.session, FR.scene)); dec = set(zip(DE.session, DE.t0.astype(np.int64)))
    TH.say(a.out, f"# Early-fusion heads ({', '.join(a.data)}; {len(FR)} frames, {TR.session.nunique()} drives; age sets {', '.join(ename(s) for s in sets)}; "
                  f"ResNet18 fine-tuned, conv1 inflated; {a.epochs} epochs; {DEV})")
    for g in a.groups:
        cams = TH.CAMS[g]; sub = FR[FR.cam.isin(cams)].reset_index(drop=True)
        fpos = {(s, c, int(t)): i for i, (s, c, t) in enumerate(zip(sub.session, sub.cam, sub.t))}
        seq, keys = [], []
        for s, t in tkeys:
            ids = [[fpos.get((s, c, t - k * 100_000)) for k in allages] for c in cams]
            if any(x is None for r in ids for x in r): continue
            seq.append(ids); keys.append((s, t))
        if not seq: TH.say(a.out, f"\n## {g}: no sequences"); continue
        seq = np.array(seq); used, inv = np.unique(seq, return_inverse=True); seq = inv.reshape(seq.shape)
        t0 = time.time(); IM = torch.from_numpy(decode(list(sub.path.iloc[used])))
        try:
            IM = IM.to(DEV)
        except RuntimeError:
            pass                                                             # stays on the CPU (pinned copies per batch)
        tz = tpos.loc[keys]; n = len(seq); sc = np.array([scene[s] for s, _ in keys]); isdec = np.array([k in dec for k in keys])
        T = HC.targets(g, tz, tpos, keys, allages)
        Y, Mk = T["Y"], T["Mk"]
        TH.say(a.out, f"\n## {g} ({', '.join(cams)}): {n} sequences ({isdec.sum()} at decisions), {len(np.unique(sc))} scenes; decoded {len(used)} frames in {time.time() - t0:.0f} s "
                      f"({IM.numel() / 2 ** 30:.1f} GiB uint8 on {IM.device})")
        u = np.unique(sc); np.random.default_rng(0).shuffle(u); folds = np.array_split(u, 3)
        Yd, Md = torch.from_numpy(Y).to(DEV), torch.from_numpy(Mk).to(DEV); res, rtr = {}, {}
        for ages in sets:
            pos = [allages.index(x) for x in ages]; K = len(ages); nm = ename(ages)
            S = torch.from_numpy(seq[:, :, pos].copy()); P = np.zeros((n, TH.NOUT)); PT = np.full((n, TH.NOUT), np.nan); t1 = time.time()
            def batch(ix):
                return IM[S[ix].reshape(-1).to(IM.device)].reshape(len(ix), len(cams), K, 3, H, W).to(DEV, non_blocking=True)
            eps = []
            for part in folds + ([None] if a.final else []):
                te = np.isin(sc, part) if part is not None else np.zeros(n, bool); tr = np.where(~te)[0]; tei = np.where(te)[0]
                trs = np.unique(sc[tr]); np.random.default_rng(7).shuffle(trs); hv = np.isin(sc[tr], trs[:max(1, int(0.15 * len(trs)))])
                val_i = tr[hv]; tr = tr[~hv]
                torch.manual_seed(0); model = EFNet(len(cams), K, f"{a.weights}/resnet18-f37072fd.pth").to(DEV)
                opt = torch.optim.AdamW([{"params": model.trunk.parameters(), "lr": 1e-4}, {"params": model.head.parameters(), "lr": 1e-3}], weight_decay=0.05)
                pw = torch.tensor([min((1 - p_) / max(p_, 1e-3), 20) for p_ in (float(Y[tr, i][Mk[tr, i] > 0].mean()) if (Mk[tr, i] > 0).any() else 0.5 for i in range(TH.NB))], device=DEV)   # masked positive rate
                scaler = torch.amp.GradScaler(enabled=DEV == "cuda"); steps = a.epochs * ((len(tr) + a.batch - 1) // a.batch)
                sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[1e-4, 1e-3], total_steps=max(steps, 1), pct_start=0.15)
                def lossf(ix):
                    x = batch(ix); y = Yd[ix.to(DEV)]; m = Md[ix.to(DEV)]
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                        o = model(x).float()
                    lb = (torch.nn.functional.binary_cross_entropy_with_logits(o[:, :TH.NB], y[:, :TH.NB], pos_weight=pw, reduction="none") * m[:, :TH.NB]).sum() / m[:, :TH.NB].sum().clamp(min=1)
                    lr_ = (torch.nn.functional.huber_loss(o[:, TH.NB:], y[:, TH.NB:], reduction="none", delta=0.25) * m[:, TH.NB:]).sum() / m[:, TH.NB:].sum().clamp(min=1)
                    return lb + lr_
                best, best_state, best_ep, bad = np.inf, None, a.epochs, 0
                for ep in range(a.epochs):
                    model.train(); perm = np.random.default_rng(ep).permutation(tr)
                    for b in range(0, len(perm), a.batch):
                        loss = lossf(torch.from_numpy(perm[b:b + a.batch])); opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
                    model.eval()
                    with torch.no_grad():
                        vl = float(np.mean([lossf(torch.from_numpy(val_i[b:b + 64])).item() for b in range(0, len(val_i), 64)])) if len(val_i) else 0.0
                    if vl < best - 1e-4:
                        best, best_ep, bad = vl, ep + 1, 0; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    else:
                        bad += 1
                        if bad >= a.patience: break
                if best_state is not None: model.load_state_dict(best_state)
                eps.append(best_ep)
                model.eval()
                if part is None:
                    torch.save({"state": model.state_dict(), "kind": "early_fusion", "group": g, "cams": cams, "ages": [x / 10 for x in ages], "nout": TH.NOUT},
                               a.out.replace(".md", f"_{g}_{nm}_final.pt")); continue
                sub_tr = np.random.default_rng(1).choice(tr, min(len(tr), 3000), replace=False)
                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                    for idx, dst in ((tei, P), (sub_tr, PT)):
                        for b in range(0, len(idx), 64):
                            ix = torch.from_numpy(idx[b:b + 64]); dst[idx[b:b + 64]] = model(batch(ix)).float().cpu().numpy()
            res[nm] = P; rtr[nm] = PT; print(f"{g} {nm} done in {time.time() - t1:.0f} s, epochs kept per fold {eps}", flush=True)
            TH.say(a.out, f"{nm}: epochs kept per fold (early stopping) {eps}")
        np.savez(a.out.replace('.md', f'_{g}_oof.npz'), session=np.array([k[0] for k in keys]), t=np.array([k[1] for k in keys]), **{f"P_{c}": P for c, P in res.items()})
        HC.report(a.out, g, T, res, rtr, isdec, n)
        del IM
        if DEV == "cuda": torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
