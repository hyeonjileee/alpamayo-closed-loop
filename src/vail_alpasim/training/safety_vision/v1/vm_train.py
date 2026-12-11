#!/usr/bin/env python3
"""Vision module v1 (D380) training, DDP over the GPUs of one machine (torchrun). Frozen DINOv3 encoder (or --ft-blocks k: the last k
blocks of stage 3 trained at lr x --enc-lr-mult), the query decoder of vm_model.py, Laplace / BCE losses of vm_spec.py.
Data: clips of vm_index.py (4 end times sharing 10 frame times x 6 cameras), drawn with replacement in proportion to their weight
(A3 hard cases, queues, renders). Augmentation: ego speed hidden 15 %, a camera dropped 5 % per sequence, photometric jitter.
Checkpoint each epoch; best = lowest inner-validation loss (val_in scenes, never H3 / b2hold).
    torchrun --nproc_per_node 4 vm_train.py --frames ROOT --index ROOT/vm --out RUN [--epochs 8 --clips 40000 --bs 8 --ft-blocks 0]"""
import argparse, json, math, os, random, time
import numpy as np, pandas as pd, torch, torch.distributed as dist
from PIL import Image
import vm_spec as SP
from vm_model import Encoder, Decoder, make_decoder, normalize, flat_outputs, loss_fn

OFFS = [k * 400_000 for k in range(SP.W + 6)]            # 10 frame times per clip, newest first
SLOT_IDX = [[j + int(round(a / 0.4)) for a in SP.AGES] for j in range(SP.W)]


LO_CAMS = [c for c in SP.CAMS if c not in SP.HI_CAMS]


class Clips(torch.utils.data.IterableDataset):
    def __init__(self, frames, C, n, seed, train, hires=False):
        self.frames, self.C, self.n, self.seed, self.train, self.hires = frames, C.reset_index(drop=True), n, seed, train, hires

    def _img(self, r, cam, t):
        im = Image.open(f"{self.frames}/{r.set}/frames/{r.session}/{cam}_{t}.jpg").convert("RGB")
        h, w = SP.cam_hw(cam, self.hires)
        return np.asarray(im if im.size == (w, h) else im.resize((w, h), Image.BILINEAR))

    def load(self, r):
        if not self.hires:
            im = np.zeros((len(OFFS), len(SP.CAMS), SP.H, SP.WD, 3), np.uint8)
            for i, o in enumerate(OFFS):
                for k, cam in enumerate(SP.CAMS):
                    im[i, k] = self._img(r, cam, r.t0 - o)
            return im
        lo = np.zeros((len(OFFS), len(LO_CAMS), SP.H, SP.WD, 3), np.uint8); hi = np.zeros((len(OFFS), len(SP.HI_CAMS), SP.HI_H, SP.HI_W, 3), np.uint8)
        for i, o in enumerate(OFFS):
            for k, cam in enumerate(LO_CAMS):
                lo[i, k] = self._img(r, cam, r.t0 - o)
            for k, cam in enumerate(SP.HI_CAMS):
                hi[i, k] = self._img(r, cam, r.t0 - o)
        return lo, hi

    def __iter__(self):
        wi = torch.utils.data.get_worker_info(); wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        if self.train:
            rng = np.random.default_rng(self.seed * 1000 + wid); p = self.C.w.to_numpy() / self.C.w.sum()
            idx = rng.choice(len(self.C), self.n // nw, p=p)
        else:
            idx = np.arange(len(self.C))[wid::nw]
        for i in idx:
            r = self.C.iloc[i]; rows = torch.tensor([r[f"r{k}"] for k in range(SP.W)]); im = self.load(r)
            if self.hires:
                yield torch.from_numpy(im[0]), torch.from_numpy(im[1]), rows
            else:
                yield torch.from_numpy(im), rows


def jitter(x, gen):
    """photometric jitter on (n, 3, H, W) normalised images: brightness / contrast per image"""
    n = x.shape[0]; b = (torch.rand(n, 1, 1, 1, device=x.device, generator=gen) - 0.5) * 0.4; c = 1 + (torch.rand(n, 1, 1, 1, device=x.device, generator=gen) - 0.5) * 0.4
    m = x.mean((1, 2, 3), keepdim=True); return (x - m) * c + m + b


def _encode(enc, imgs, train, gen, chunk):
    """(b, 10, K, h, w, 3) uint8 -> (b, 10, K, cells, 384)"""
    b, n10, K, h, w, _ = imgs.shape; x = imgs.reshape(b * n10 * K, h, w, 3); feats = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, x.shape[0], chunk):
            xi = normalize(x[i:i + chunk])
            if train:
                xi = jitter(xi, gen)
            feats.append(enc(xi))
    return torch.cat(feats).reshape(b, n10, K, -1, 384)


def features(enc, imgs, train=False, gen=None, chunk=120):
    """clip images -> decoder input for the W end times: v1 one tensor (b*W, T, K, N, C); hires a list of per-camera (b*W, T, N_k, C)"""
    if isinstance(imgs, (tuple, list)):
        lo, hi = (_encode(enc, x, train, gen, chunk) for x in imgs); b = lo.shape[0]
        lo = torch.stack([lo[:, idx] for idx in SLOT_IDX], 1).flatten(0, 1); hi = torch.stack([hi[:, idx] for idx in SLOT_IDX], 1).flatten(0, 1)
        return [hi[:, :, SP.HI_CAMS.index(c)] if c in SP.HI_CAMS else lo[:, :, LO_CAMS.index(c)] for c in SP.CAMS]
    f = _encode(enc, imgs, train, gen, chunk); b = f.shape[0]
    return torch.stack([f[:, idx] for idx in SLOT_IDX], 1).reshape(b * SP.W, len(SP.AGES), len(SP.CAMS), -1, 384)


def run_batch(enc, dec, imgs, rows, Y, EV, train, gen, chunk=120):
    dev = rows.device if not isinstance(imgs, (tuple, list)) else imgs[0].device
    f = features(enc, imgs, train, gen, chunk)
    r = rows.reshape(-1).to(dev); y = Y[r]; ev = EV[r]
    known = (torch.rand(len(r), device=dev, generator=gen) > 0.15).float() if train else torch.ones(len(r), device=dev)
    cam_ok = (torch.rand(len(r), len(SP.CAMS), device=dev, generator=gen) > 0.05) if train else None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        o = dec(f, torch.nan_to_num(ev), known, cam_ok)
    P = flat_outputs({k: v.float() for k, v in o.items()})
    return P, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True); ap.add_argument("--index", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--repo", required=True); ap.add_argument("--weights", required=True)
    ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--clips", type=int, default=40000); ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--wd", type=float, default=0.05); ap.add_argument("--ft-blocks", type=int, default=0)
    ap.add_argument("--enc-lr-mult", type=float, default=0.1); ap.add_argument("--D", type=int, default=192); ap.add_argument("--n-dec", type=int, default=3)
    ap.add_argument("--workers", type=int, default=10); ap.add_argument("--val-clips", type=int, default=3000); ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--l1-mean", type=float, default=0.0); ap.add_argument("--ego-weight", action="store_true"); ap.add_argument("--hires", action="store_true")
    a = ap.parse_args()
    import vm_model as VM
    VM.L1_MEAN = a.l1_mean
    if a.ego_weight:
        SP.LW.update(SP.LW_EGO)
    dist.init_process_group("nccl"); rk, ws = dist.get_rank(), dist.get_world_size(); torch.cuda.set_device(rk % torch.cuda.device_count()); dev = torch.device("cuda")
    os.makedirs(a.out, exist_ok=True); log = open(f"{a.out}/train.log", "a") if rk == 0 else None
    def say(s):
        if rk == 0:
            line = f"{time.strftime('%m-%d %H:%M:%S')} {s}"; print(line, flush=True); log.write(line + "\n"); log.flush()
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    C = pd.read_parquet(f"{a.index}/clips.parquet"); E = pd.read_parquet(f"{a.index}/ends.parquet").sort_values("row")
    Y = torch.from_numpy(np.load(f"{a.index}/targets.npy")).to(dev); EV = torch.tensor(E.ego_v.to_numpy(), dtype=torch.float32, device=dev)
    Ctr, Cva = C[C.split == "train"], C[C.split == "val_in"]
    Cva = Cva.sample(min(a.val_clips, len(Cva)), random_state=0).sort_values(["session", "t0"]); Cva = Cva.iloc[rk::ws]
    enc = Encoder(a.repo, a.weights, a.ft_blocks).to(dev).eval(); dec = make_decoder(vars(a)).to(dev)
    ddp = torch.nn.parallel.DistributedDataParallel(dec, device_ids=[dev.index])
    params = [{"params": dec.parameters(), "lr": a.lr}]
    if a.ft_blocks:
        enc_p = [p for p in enc.parameters() if p.requires_grad]; params.append({"params": enc_p, "lr": a.lr * a.enc_lr_mult})
        enc_ddp = torch.nn.parallel.DistributedDataParallel(enc, device_ids=[dev.index]); enc_fwd = enc_ddp
    else:
        enc_fwd = enc
    opt = torch.optim.AdamW(params, weight_decay=a.wd)
    steps_ep = a.clips // ws // a.bs; total = steps_ep * a.epochs if not a.max_steps else a.max_steps; warm = min(300, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    say(f"world {ws}, train clips {len(Ctr)} (scenes {Ctr.scene.nunique()}), val_in clips/rank {len(Cva)}, steps/epoch {steps_ep}, total {total}, "
        f"ft_blocks {a.ft_blocks}, D {a.D}, decoder params {sum(p.numel() for p in dec.parameters()) / 1e6:.2f} M")
    json.dump(vars(a), open(f"{a.out}/args.json", "w"), indent=1) if rk == 0 else None
    gen = torch.Generator(device=dev); gen.manual_seed(1234 + rk); best = float("inf"); step = 0
    for ep in range(a.epochs):
        dl = torch.utils.data.DataLoader(Clips(a.frames, Ctr, steps_ep * a.bs, seed=ep * 100 + rk, train=True, hires=a.hires), batch_size=a.bs,
                                         num_workers=a.workers, pin_memory=True, prefetch_factor=4, persistent_workers=False)
        ddp.train(); t0 = time.time(); agg = {}; n = 0
        for *imgs, rows in dl:
            imgs = [x.to(dev, non_blocking=True) for x in imgs]
            P, y = run_batch(enc_fwd, ddp, imgs if a.hires else imgs[0], rows.to(dev), Y, EV, True, gen)
            loss, per = loss_fn(P, y)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_([p for g in params for p in g["params"]], 1.0); opt.step(); sched.step(); step += 1
            n += 1; agg["loss"] = agg.get("loss", 0) + loss.detach()
            for k in ("F0_gap", "R0_close", "F0_pres", "ego_l"):
                agg[k] = agg.get(k, 0) + per.get(k, 0)
            if step % 50 == 0:
                g = {k: float(v) / n for k, v in agg.items()}
                say(f"ep {ep} step {step}/{total} loss {g['loss']:.4f} | F0_gap {g['F0_gap']:.3f} R0_close {g['R0_close']:.3f} "
                    f"F0_pres {g['F0_pres']:.3f} ego_l {g['ego_l']:.3f} | {n * a.bs * ws / (time.time() - t0):.1f} clips/s, lr {sched.get_last_lr()[0]:.2e}")
            if a.max_steps and step >= a.max_steps:
                break
        # inner validation
        ddp.eval(); vs = torch.zeros(8, device=dev)
        vdl = torch.utils.data.DataLoader(Clips(a.frames, Cva, 0, 0, train=False, hires=a.hires), batch_size=a.bs, num_workers=a.workers)
        with torch.no_grad():
            for *imgs, rows in vdl:
                imgs = [x.to(dev) for x in imgs]
                P, y = run_batch(enc, dec, imgs if a.hires else imgs[0], rows.to(dev), Y, EV, False, gen); loss, _ = loss_fn(P, y)
                j = SP.NAMES.index("F0_gap"); m = torch.isfinite(y[:, j]) & (y[:, j] < 40)
                jc = SP.NAMES.index("R0_close"); mc = torch.isfinite(y[:, jc]) & (y[:, SP.NAMES.index("R0_gap")] < 40)
                jl = SP.NAMES.index("ego_l"); ml = torch.isfinite(y[:, jl])
                vs += torch.stack([loss * len(y), torch.tensor(float(len(y)), device=dev),
                                   ((P[m, j, 0] * 10 - y[m, j]).abs()).sum(), m.sum().float(),
                                   ((P[mc, jc, 0] * 3 - y[mc, jc]).abs()).sum(), mc.sum().float(),
                                   ((P[ml, jl, 0] * 0.5 - y[ml, jl]).abs()).sum(), ml.sum().float()])
        dist.all_reduce(vs); v = vs.tolist(); vl = v[0] / max(v[1], 1)
        say(f"EPOCH {ep} val_in loss {vl:.4f} | F0 gap MAE (<40 m) {v[2] / max(v[3], 1):.2f} m | R0 closing MAE {v[4] / max(v[5], 1):.2f} m/s | "
            f"ego lane offset MAE {v[6] / max(v[7], 1):.3f} m | epoch {(time.time() - t0) / 60:.1f} min")
        if rk == 0:
            ck = {"decoder": dec.state_dict(), "enc_ft": {k: v for k, v in enc.state_dict().items() if a.ft_blocks} if a.ft_blocks else None,
                  "args": vars(a), "epoch": ep, "val_loss": vl, "spec": {"cams": SP.CAMS, "ages": SP.AGES, "targets": SP.TARGETS}}
            torch.save(ck, f"{a.out}/ep{ep}.pt")
            if vl < best:
                best = vl; torch.save(ck, f"{a.out}/best.pt"); say(f"best -> ep {ep}")
        if a.max_steps and step >= a.max_steps:
            break
    say("TRAIN_DONE"); dist.destroy_process_group()


if __name__ == "__main__":
    main()
