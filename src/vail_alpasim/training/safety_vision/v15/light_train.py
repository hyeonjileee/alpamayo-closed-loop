#!/usr/bin/env python3
"""Vision v1.5 traffic-light head (JEV_LIGHT_LABELS.md): head-only on the FROZEN vision v1.4 (vm_v1.4.pt: encoder
with its 9 fine-tuned blocks + decoder untouched, every v1.4 output unchanged). Same style as the stage-2 x query (vm_model x_sep): an own
query (initialised as v1.4's stop-line query) + a 2-layer transformer decoder (initialised as the v1 decoder's first two layers) on the same
camera memory + ego speed, out = 4 logits R / G / Y / N (the light that controls our lane: red, green, yellow, no light).
Labels: jev_light/labels.parquet (jev_light_merge.py) per vm5 end row; hard label = both Jev 1.13 and 1.14 chose the same class with
confidence >= 0.6 (U consensus and non-consensus rows are not trained on, except --soft-w > 0: the two models' mean probabilities as a soft
target with that weight). Class weights 1 / sqrt(frequency) (train split), normalised to mean 1.
Data: vm5 clips (4 end times x 10 frame times x 6 cameras, vm_train.Clips) of the train split with at least one labelled end, drawn with
replacement in proportion to clip w x (1 + --rgy-weight if an end is R / G / Y); best = lowest val_in loss (training scenes only, never
h3 / b2hold / eval_light). Single GPU.
    CUDA_VISIBLE_DEVICES=g python light_train.py --out RUN --init vm_v1.4.pt --repo R --weights W [--epochs 3 --clips 24000 --bs 5]
    CUDA_VISIBLE_DEVICES=g python light_train.py --out RUN ... --eval-only CKPT --eval-splits h3 b2hold eval_light"""
import argparse, json, math, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vm_spec as SP  # noqa: E402
from vm_model import Encoder, make_decoder  # noqa: E402
from vm_train import Clips, features  # noqa: E402

CLS = ["R", "G", "Y", "N"]
LAB = "<SFT_ROOT>/vf_frames/vm_runs/vm_v15/jev_light/labels.parquet"
EVAL = "<SFT_ROOT>/vf_frames/vm_runs/vm_v15/jev_light/eval_light.parquet"


class LightHead(nn.Module):
    def __init__(self, dec, D=192, heads=6, drop=0.1):
        super().__init__()
        ns = len(SP.SLOTS)
        self.q = nn.Parameter(dec.query[ns + 2:ns + 3].detach().clone())                    # v1.4 stop-line query
        self.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(D, heads, 4 * D, drop, batch_first=True, norm_first=True), 2)
        for i in range(2):
            self.dec.layers[i].load_state_dict(dec.dec.layers[i].state_dict())
        self.out = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, len(CLS)))

    def forward(self, mem, pad, e):
        h = self.dec(self.q[None].expand(mem.shape[0], -1, -1) + e[:, None], mem, memory_key_padding_mask=pad)
        return self.out(h[:, 0])


def frozen_v14(init, repo, weights, dev):
    ck = torch.load(init, map_location="cpu", weights_only=False); a = ck["args"]
    enc = Encoder(repo, weights, a["ft_blocks"]).to(dev).eval(); enc.load_state_dict(ck["enc_ft"]) if ck.get("enc_ft") else None
    dec = make_decoder(a).to(dev).eval(); r = dec.load_state_dict(ck["decoder"], strict=True)
    for p in list(enc.parameters()) + list(dec.parameters()):
        p.requires_grad = False
    dec.decode = lambda mem, pad, ev, ek, prev: (mem, pad)                                  # capture the memory, skip the v1.4 heads
    return enc, dec


def memory(enc, dec, imgs, rows, EV, train, gen):
    """clip images -> (mem, pad, e) for the b * W end rows, no grad (frozen v1.4)"""
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        f = features(enc, imgs, train, gen); r = rows.reshape(-1); ev = torch.nan_to_num(EV[r])
        known = (torch.rand(len(r), device=ev.device, generator=gen) > 0.15).float() if train else torch.ones(len(r), device=ev.device)
        cam_ok = (torch.rand(len(r), len(SP.CAMS), device=ev.device, generator=gen) > 0.05) if train else None
        mem, pad = dec(f, ev, known, cam_ok)
        e = dec.ego_in(torch.stack([ev / 10.0 * known, known], -1).to(mem.dtype))
    return mem, pad, e, r


def load_labels(n_ends):
    L = pd.read_parquet(LAB)
    y = np.full(n_ends, -1, np.int64); soft = np.full((n_ends, len(CLS)), np.nan, np.float32)
    h = L[L.hard.isin(CLS)]; y[h.end_row.to_numpy()] = h.hard.map({c: i for i, c in enumerate(CLS)}).to_numpy()
    s = L[~L.hard.isin(CLS)]
    pm = np.stack([(s[f"p13_{c}"].fillna(0).to_numpy() + s[f"p14_{c}"].fillna(0).to_numpy()) / 2 for c in CLS], 1)
    pm = pm / np.maximum(pm.sum(1, keepdims=True), 1e-6); soft[s.end_row.to_numpy()] = pm
    return y, soft


def cover(C, R, want):
    """clips (rows of C, R = their end rows) covering every end row in `want` (greedy: for each uncovered row, the clip holding it that
    covers the most still-uncovered wanted rows)"""
    by = {}
    for i, rr in enumerate(R.tolist()):
        for r_ in rr:
            if r_ in want:
                by.setdefault(r_, []).append(i)
    idx, done = [], set()
    for r_ in sorted(by):
        if r_ in done:
            continue
        i = max(by[r_], key=lambda j: sum(1 for x in R[j].tolist() if x in want and x not in done)); idx.append(i); done.update(R[i].tolist())
    return C.iloc[sorted(set(idx))]


def evaluate(enc, dec, head, C, Y, EV, frames, bs, workers, gen, dev, rows_keep=None):
    """-> loss, confusion (4 x 4: true x predicted) on labelled ends (or only rows_keep), per-row predictions"""
    dl = torch.utils.data.DataLoader(Clips(frames, C, 0, 0, train=False), batch_size=bs, num_workers=workers)
    conf = np.zeros((len(CLS), len(CLS)), np.int64); tot, n, preds = 0.0, 0, {}
    head.eval()
    with torch.no_grad():
        for imgs, rows in dl:
            mem, pad, e, r = memory(enc, dec, imgs.to(dev), rows.to(dev), EV, False, gen)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = head(mem, pad, e).float()
            y = Y[r]; m = (y >= 0) & torch.tensor([int(x) not in preds for x in r.tolist()], device=dev)
            if rows_keep is not None:
                m = m & torch.isin(r, rows_keep)
            if m.any():
                tot += float(nn.functional.cross_entropy(lg[m], y[m], reduction="sum")); n += int(m.sum())
                for t, p in zip(y[m].tolist(), lg[m].argmax(1).tolist()):
                    conf[t, p] += 1
            for rr, pp in zip(r.tolist(), torch.softmax(lg, 1).tolist()):
                preds.setdefault(rr, pp)
    return tot / max(n, 1), conf, preds


def prf(conf):
    out = {}
    for i, c in enumerate(CLS):
        tp = conf[i, i]; out[c] = (tp / max(conf[:, i].sum(), 1), tp / max(conf[i].sum(), 1), int(conf[i].sum()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="<SFT_ROOT>/vf_frames"); ap.add_argument("--index", default="<SFT_ROOT>/vf_frames/vm5")
    ap.add_argument("--out", required=True); ap.add_argument("--init", required=True); ap.add_argument("--repo", required=True); ap.add_argument("--weights", required=True)
    ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--clips", type=int, default=24000); ap.add_argument("--bs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--wd", type=float, default=0.05); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--val-clips", type=int, default=2500); ap.add_argument("--rgy-weight", type=float, default=2.0); ap.add_argument("--soft-w", type=float, default=0.0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--eval-only", default=""); ap.add_argument("--eval-splits", nargs="*", default=["h3", "b2hold", "eval_light", "eval_light_claude"])
    a = ap.parse_args(); dev = torch.device("cuda"); os.makedirs(a.out, exist_ok=True); log = open(f"{a.out}/train.log", "a")
    def say(s):
        line = f"{time.strftime('%m-%d %H:%M:%S')} {s}"; print(line, flush=True); log.write(line + "\n"); log.flush()
    torch.manual_seed(0); np.random.seed(0)
    C = pd.read_parquet(f"{a.index}/clips.parquet"); E = pd.read_parquet(f"{a.index}/ends.parquet").sort_values("row")
    EV = torch.tensor(E.ego_v.to_numpy(), dtype=torch.float32, device=dev)
    y_np, soft_np = load_labels(len(E)); Y = torch.from_numpy(y_np).to(dev); SOFT = torch.from_numpy(soft_np).to(dev)
    R = np.stack([C[f"r{k}"].to_numpy() for k in range(SP.W)], 1); lab_any = (y_np[R] >= 0).any(1); rgy = np.isin(y_np[R], [0, 1, 2]).any(1)
    enc, dec = frozen_v14(a.init, a.repo, a.weights, dev); head = LightHead(dec).to(dev)
    gen = torch.Generator(device=dev); gen.manual_seed(1234)
    if a.eval_only:
        head.load_state_dict(torch.load(a.eval_only, map_location="cpu")["head"]); res = {}
        for sp in a.eval_splits:
            if sp.startswith("eval_light"):      # eval_light: label = Claude's where reviewed, else the Jev consensus; eval_light_claude: reviewed only
                EL = pd.read_parquet(EVAL); col = "claude" if sp == "eval_light_claude" else "label"; EL = EL[EL[col].isin(CLS)]
                Yc = torch.full_like(Y, -1); Yc[torch.tensor(EL.end_row.to_numpy(), device=dev)] = torch.tensor(EL[col].map({c: i for i, c in enumerate(CLS)}).to_numpy(), device=dev)
                want = set(EL.end_row.tolist()); Cs = cover(C, R, want)
                l, cf, pr = evaluate(enc, dec, head, Cs, Yc, EV, a.frames, a.bs, a.workers, gen, dev, rows_keep=torch.tensor(sorted(want), device=dev))
            else:
                Cs = cover(C, R, set(np.where((y_np >= 0) & E.split.eq(sp).to_numpy())[0].tolist()))
                l, cf, pr = evaluate(enc, dec, head, Cs, Y, EV, a.frames, a.bs, a.workers, gen, dev)
            res[sp] = dict(loss=l, conf=cf.tolist(), prf={k: [float(x) for x in v] for k, v in prf(cf).items()}, n=int(cf.sum()))
            np.save(f"{a.out}/pred_{sp}.npy", np.array([[k] + v for k, v in pr.items()], np.float64))
            say(f"EVAL {sp}: n {int(cf.sum())}, loss {l:.4f}, accuracy {np.trace(cf) / max(cf.sum(), 1):.3f}, " + ", ".join(f"{c} P/R {p:.2f}/{r_:.2f} (n {k})" for c, (p, r_, k) in prf(cf).items()))
        json.dump(res, open(f"{a.out}/eval.json", "w"), indent=1); say("EVAL_DONE"); return
    freq = np.bincount(y_np[(y_np >= 0) & E.split.eq("train").to_numpy()], minlength=len(CLS)).astype(float)
    cw = 1 / np.sqrt(np.maximum(freq, 1)); cw = cw / cw.mean(); CW = torch.tensor(cw, dtype=torch.float32, device=dev)
    Ctr = C[(C.split == "train") & lab_any].copy(); Ctr["w"] = Ctr.w * np.where(rgy[Ctr.index], 1 + a.rgy_weight, 1.0)
    Cva = C[(C.split == "val_in") & lab_any].sample(min(a.val_clips, int(((C.split == "val_in") & lab_any).sum())), random_state=0).sort_values(["session", "t0"])
    say(f"labels: train ends per class {dict(zip(CLS, freq.astype(int).tolist()))}, class weights {np.round(cw, 2).tolist()}; train clips {len(Ctr)} "
        f"(scenes {Ctr.scene.nunique()}, with R/G/Y {rgy[Ctr.index].mean():.1%}), val_in clips {len(Cva)}; head params {sum(p.numel() for p in head.parameters()) / 1e6:.2f} M")
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.wd)
    steps_ep = a.clips // a.bs; total = steps_ep * a.epochs if not a.max_steps else a.max_steps; warm = max(1, min(300, total // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    json.dump(vars(a), open(f"{a.out}/args.json", "w"), indent=1); best, step = float("inf"), 0
    for ep in range(a.epochs):
        dl = torch.utils.data.DataLoader(Clips(a.frames, Ctr, steps_ep * a.bs, seed=ep * 100, train=True), batch_size=a.bs, num_workers=a.workers,
                                         pin_memory=True, prefetch_factor=4)
        head.train(); t0 = time.time(); agg, n = 0.0, 0
        for imgs, rows in dl:
            mem, pad, e, r = memory(enc, dec, imgs.to(dev, non_blocking=True), rows.to(dev), EV, True, gen)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = head(mem, pad, e).float()
            y = Y[r]; m = y >= 0; loss = torch.zeros((), device=dev)
            if m.any():
                loss = (nn.functional.cross_entropy(lg[m], y[m], reduction="none") * CW[y[m]]).mean()
            if a.soft_w:
                s = SOFT[r]; ms = torch.isfinite(s).all(1)
                if ms.any():
                    loss = loss + a.soft_w * (-(s[ms] * torch.log_softmax(lg[ms], 1)).sum(1)).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step(); sched.step(); step += 1
            agg += float(loss); n += 1
            if step % 100 == 0:
                say(f"ep {ep} step {step}/{total} loss {agg / n:.4f} | {n * a.bs / (time.time() - t0):.1f} clips/s, lr {sched.get_last_lr()[0]:.2e}")
            if a.max_steps and step >= a.max_steps:
                break
        vl, cf, _ = evaluate(enc, dec, head, Cva, Y, EV, a.frames, a.bs, a.workers, gen, dev)
        say(f"EPOCH {ep} val_in loss {vl:.4f}, accuracy {np.trace(cf) / max(cf.sum(), 1):.3f} (n {int(cf.sum())}), "
            + ", ".join(f"{c} P/R {p:.2f}/{r_:.2f}" for c, (p, r_, k) in prf(cf).items()) + f" | epoch {(time.time() - t0) / 60:.1f} min")
        ck = {"head": head.state_dict(), "args": vars(a), "epoch": ep, "val_loss": vl, "classes": CLS, "init": a.init}
        torch.save(ck, f"{a.out}/ep{ep}.pt")
        if vl < best:
            best = vl; torch.save(ck, f"{a.out}/best.pt"); say(f"best -> ep {ep}")
        if a.max_steps and step >= a.max_steps:
            break
    say("TRAIN_DONE")


if __name__ == "__main__":
    main()
