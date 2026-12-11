#!/usr/bin/env python3
"""Vision module v1 (D380) training, DDP over the GPUs of one machine (torchrun). Frozen DINOv3 encoder (or --ft-blocks k: the last k
blocks of stage 3 trained at lr x --enc-lr-mult), the query decoder of vm_model.py, Laplace / BCE losses of vm_spec.py.
Data: clips of vm_index.py (4 end times sharing 10 frame times x 6 cameras), drawn with replacement in proportion to their weight
(A3 hard cases, queues, renders). Augmentation: ego speed hidden 15 %, a camera dropped 5 % per sequence, photometric jitter.
Checkpoint each epoch; best = lowest inner-validation loss (val_in scenes, never H3 / b2hold).
    torchrun --nproc_per_node 4 vm_train.py --frames ROOT --index ROOT/vm --out RUN [--epochs 8 --clips 40000 --bs 8 --ft-blocks 0]
Lane lines (10-27): --lane adds the lane-line query (vm_spec.LANE_FIELDS; index with those targets, e.g. vm3); --init CKPT starts from a
trained checkpoint (decoder + fine-tuned encoder blocks; a v1 query table gets the lane query copied from its ego query).
Temporal arms (10-27): --t1 = neighbour / ego-motion temporal fusion (vm_model.NbrTemporal, index egomo.npy), --state = the previous
decision's query states passed on (SeqDec: clip ends decoded oldest -> newest, gaps 0.4 / 0.8 / 1.2 s)."""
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


DEC_GAP_IDX = {1: 0, 2: 1, 3: 2}            # T2: gap in end steps (0.4 s) -> SP.EGO_OFFS column (0.4 / 0.8 / 1.2 s)
PATTERNS = [([3, 2, 1, 0], 0.5), ([3, 1], 0.15), ([2, 0], 0.15), ([3, 0], 0.2)]      # T2 training: oldest -> newest end of a clip (w = 0 newest)


class SeqDec(torch.nn.Module):
    """T2: the ends of each clip decoded oldest -> newest along `pattern`, the previous decision's query states passed on with the gap
    and the ego motion since then (one module forward, so DDP sees every use of a parameter in one pass)"""
    def __init__(self, dec):
        super().__init__(); self.dec = dec

    def forward(self, f, ev, known, cam_ok, em, pattern, keep):
        b = ev.shape[0] // SP.W; sel = lambda x, w: None if x is None else x.view(b, SP.W, *x.shape[1:])[:, w]; outs, prev, h, wp = [], None, None, None
        for i, w in enumerate(pattern):
            fw = [sel(x, w) for x in f] if isinstance(f, (list, tuple)) else sel(f, w)
            if h is not None:
                g = wp - w; e = sel(em, w)[:, DEC_GAP_IDX[g]]; ok = torch.isfinite(e).all(-1) & keep[:, i]
                pf = torch.cat([torch.full_like(e[:, :1], 0.4 * g), torch.nan_to_num(e) / torch.tensor([10.0, 5.0, 0.3], device=e.device), ok[:, None].float()], 1)
                prev = (h, pf * torch.cat([torch.ones_like(pf[:, :1]), ok[:, None].float().expand(-1, 3), torch.ones_like(pf[:, :1])], 1))
            o = self.dec(fw, sel(ev, w), sel(known, w), sel(cam_ok, w), egomo=sel(em, w), prev=prev)
            h, wp = o["_h"], w; outs.append(o)
        return outs


def run_batch(enc, dec, imgs, rows, Y, EV, train, gen, chunk=120, EM=None, state=False, pattern=None):
    """dec = the decoder (or its DDP), or with state a SeqDec (or its DDP) -> P (n, targets, 2), y (n, targets); T2 returns the ends of
    `pattern` in its order (n = b * len(pattern)) and has_state (n,) bool"""
    dev = rows.device if not isinstance(imgs, (tuple, list)) else imgs[0].device
    f = features(enc, imgs, train, gen, chunk)
    r = rows.reshape(-1).to(dev); y = Y[r]; ev = EV[r]
    known = (torch.rand(len(r), device=dev, generator=gen) > 0.15).float() if train else torch.ones(len(r), device=dev)
    cam_ok = (torch.rand(len(r), len(SP.CAMS), device=dev, generator=gen) > 0.05) if train else None
    em = None
    if EM is not None:
        em = EM[r].clone()
        if train:                                  # the ego track can be missing at runtime: drop it 10 % of the time
            em[torch.rand(len(r), device=dev, generator=gen) < 0.1] = float("nan")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if not state:
            o = dec(f, torch.nan_to_num(ev), known, cam_ok, egomo=em)
            return flat_outputs({k: v.float() for k, v in o.items()}), y, torch.zeros(len(r), dtype=torch.bool, device=dev)
        b = len(r) // SP.W
        if pattern is None:
            pattern = PATTERNS[np.random.choice(len(PATTERNS), p=[p for _, p in PATTERNS])][0] if train else [3, 2, 1, 0]
        keep = (torch.rand(b, len(pattern), device=dev, generator=gen) > 0.15) if train else torch.ones(b, len(pattern), dtype=torch.bool, device=dev)
        outs = dec(f, torch.nan_to_num(ev), known, cam_ok, em, pattern, keep)
    P = torch.cat([flat_outputs({k: v.float() for k, v in o.items()}) for o in outs])
    rr = r.view(b, SP.W); ys = torch.cat([y.view(b, SP.W, -1)[:, w] for w in pattern])
    hs = torch.cat([keep[:, i] if i > 0 else torch.zeros(b, dtype=torch.bool, device=dev) for i in range(len(pattern))])
    return P, ys, hs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True); ap.add_argument("--index", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--repo", required=True); ap.add_argument("--weights", required=True)
    ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--clips", type=int, default=40000); ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--wd", type=float, default=0.05); ap.add_argument("--ft-blocks", type=int, default=0)
    ap.add_argument("--enc-lr-mult", type=float, default=0.1); ap.add_argument("--D", type=int, default=192); ap.add_argument("--n-dec", type=int, default=3)
    ap.add_argument("--workers", type=int, default=10); ap.add_argument("--val-clips", type=int, default=3000); ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--l1-mean", type=float, default=0.0); ap.add_argument("--ego-weight", action="store_true"); ap.add_argument("--hires", action="store_true")
    ap.add_argument("--lane", action="store_true"); ap.add_argument("--init", default="")
    ap.add_argument("--t1", action="store_true"); ap.add_argument("--state", action="store_true"); ap.add_argument("--nbr-lr", type=float, default=1e-2)
    ap.add_argument("--lane-sep", action="store_true", help="L0 (D386): freeze the --init model, train only its own lane query + 2-layer lane decoder")
    ap.add_argument("--pl-sep", action="store_true", help="D387: freeze the --init v1.3 model, train only a painted-lane lead query + 2-layer decoder")
    ap.add_argument("--harm-weight", type=float, default=1.0, help="L0h (D386): sampling weight x this for harmonizer-on render clips (dg6r)")
    ap.add_argument("--x-sep", action="store_true", help="v1.5 (vm_v15): freeze the --init v1.4 model, train only the x query + 2-layer decoder")
    ap.add_argument("--x-weight", type=float, default=0.0, help="v1.5: clip sampling weight x (1 + this) when an end has a crossing car, "
                    "a TTC < 2 s slot or a fixed road edge < 2 m")
    a = ap.parse_args()
    import vm_model as VM
    VM.L1_MEAN = a.l1_mean
    if a.ego_weight:
        SP.LW.update(SP.LW_EGO)
    if a.lane or a.lane_sep:
        SP.enable_lane(); SP.LW.update(SP.LW_LANE)
    if a.pl_sep:
        SP.enable_pl(); SP.LW.update({"pl_F_pres": 1.5, "pl_F0_in": 2.0})
    if a.x_sep:
        SP.enable_x(); SP.LW.update(SP.LW_X)
    dist.init_process_group("nccl"); rk, ws = dist.get_rank(), dist.get_world_size(); torch.cuda.set_device(rk % torch.cuda.device_count()); dev = torch.device("cuda")
    os.makedirs(a.out, exist_ok=True); log = open(f"{a.out}/train.log", "a") if rk == 0 else None
    def say(s):
        if rk == 0:
            line = f"{time.strftime('%m-%d %H:%M:%S')} {s}"; print(line, flush=True); log.write(line + "\n"); log.flush()
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    C = pd.read_parquet(f"{a.index}/clips.parquet"); E = pd.read_parquet(f"{a.index}/ends.parquet").sort_values("row")
    Y = torch.from_numpy(np.load(f"{a.index}/targets.npy")).to(dev); EV = torch.tensor(E.ego_v.to_numpy(), dtype=torch.float32, device=dev)
    if a.harm_weight != 1.0:                   # L0h: more harmonizer-on renders (the competition renders with the harmonizer on)
        hz = pd.read_parquet("<SFT_ROOT>/vf_frames/dg6r/samples.parquet"); hz = dict(zip(hz.sid, hz.harmonizer))
        m = C.session.map(hz).eq("on"); C.loc[m, "w"] = C.loc[m, "w"] * a.harm_weight
    if a.x_sep and a.x_weight:                 # v1.5: more clips with the x query's rare cases
        nm = {n: j for j, n in enumerate(SP.NAMES)}; Yc = Y.cpu().numpy()
        hit = (Yc[:, nm["x_cross_pres"]] == 1) | (Yc[:, nm["x_F0_ttc2"]] == 1) | (Yc[:, nm["x_R0_ttc2"]] == 1) | (Yc[:, nm["x_road_left"]] < 2) | (Yc[:, nm["x_road_right"]] < 2)
        anyhit = np.zeros(len(C), bool)
        for k in range(SP.W):
            anyhit |= hit[C[f"r{k}"].to_numpy()]
        C["w"] = C["w"] * np.where(anyhit, 1.0 + a.x_weight, 1.0); say(f"x-weight: {anyhit.mean():.1%} of clips x {1 + a.x_weight}")
    Ctr, Cva = C[C.split == "train"], C[C.split == "val_in"]
    Cva = Cva.sample(min(a.val_clips, len(Cva)), random_state=0).sort_values(["session", "t0"]); Cva = Cva.iloc[rk::ws]
    enc = Encoder(a.repo, a.weights, a.ft_blocks).to(dev).eval(); dec = make_decoder(vars(a)).to(dev)
    assert Y.shape[1] == len(SP.TARGETS), (Y.shape, len(SP.TARGETS))
    if a.init:
        ck0 = torch.load(a.init, map_location="cpu"); a0 = ck0["args"]
        assert (a0["ft_blocks"], bool(a0.get("hires")), a0["D"], a0["n_dec"]) == (a.ft_blocks, a.hires, a.D, a.n_dec), a0
        sd = dict(ck0["decoder"]); ns = len(SP.SLOTS)
        if a.lane and sd["query"].shape[0] == dec.nq - 1:
            sd["query"] = torch.cat([sd["query"], sd["query"][ns + 1:ns + 2]], 0)
        r = dec.load_state_dict(sd, strict=False)
        new_ok = ("out_lane", "temporal.nbr", "ego_mo", "state_norm", "state_in", "lane_q", "lane_dec", "pl_q", "pl_dec", "out_pl", "x_q", "x_dec", "out_x")
        assert not r.unexpected_keys and all(k.startswith(new_ok) for k in r.missing_keys), r
        if ck0.get("enc_ft"):
            enc.load_state_dict(ck0["enc_ft"])
        say(f"init from {a.init} (epoch {ck0.get('epoch')}); new: {r.missing_keys}")
        if a.lane_sep and not a.pl_sep:        # L0: lane decoder starts as the v1 decoder's first two layers, lane query as its ego query
            for i in range(2):
                dec.lane_dec.layers[i].load_state_dict(dec.dec.layers[i].state_dict())
            with torch.no_grad():
                dec.lane_q.copy_(dec.query[ns + 1:ns + 2])
            for p_ in enc.parameters():
                p_.requires_grad = False
            for n_, p_ in dec.named_parameters():
                p_.requires_grad = n_.startswith(("lane_q", "lane_dec", "out_lane"))
            say(f"L0: frozen v1 model; trainable {sum(p_.numel() for p_ in dec.parameters() if p_.requires_grad) / 1e6:.2f} M")
        if a.x_sep:                            # v1.5: the init (v1.4) stays as it is; the x decoder starts as the v1 decoder's first two layers,
            assert "pl_dec.layers.0.linear1.weight" in sd, "x-sep needs a pl-sep init (v1.4)"          # its query as the ego query
            for i in range(2):
                dec.x_dec.layers[i].load_state_dict(dec.dec.layers[i].state_dict())
            with torch.no_grad():
                dec.x_q.copy_(dec.query[ns + 1:ns + 2])
            for p_ in enc.parameters():
                p_.requires_grad = False
            for n_, p_ in dec.named_parameters():
                p_.requires_grad = n_.startswith(("x_q", "x_dec", "out_x"))
            say(f"X: frozen v1.4 model; trainable {sum(p_.numel() for p_ in dec.parameters() if p_.requires_grad) / 1e6:.2f} M")
        if a.pl_sep and not a.x_sep:           # D387: the init (v1.3) stays as it is; the painted-lane lead decoder starts as the v1 decoder's
            assert "lane_dec.layers.0.linear1.weight" in sd, "pl-sep needs a lane-sep init (v1.3)"     # first two layers, its query as F0's
            for i in range(2):
                dec.pl_dec.layers[i].load_state_dict(dec.dec.layers[i].state_dict())
            with torch.no_grad():
                dec.pl_q.copy_(dec.query[0:1])
            for p_ in enc.parameters():
                p_.requires_grad = False
            for n_, p_ in dec.named_parameters():
                p_.requires_grad = n_.startswith(("pl_q", "pl_dec", "out_pl"))
            say(f"PL: frozen v1.3 model; trainable {sum(p_.numel() for p_ in dec.parameters() if p_.requires_grad) / 1e6:.2f} M")
    EM = torch.from_numpy(np.load(f"{a.index}/egomo.npy")).to(dev) if (a.t1 or a.state) else None
    model = SeqDec(dec) if a.state else dec
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[dev.index])
    fast = [p for n_, p in dec.named_parameters() if n_.endswith("nbr_bias")]
    params = [{"params": [p for n_, p in dec.named_parameters() if not n_.endswith("nbr_bias") and p.requires_grad], "lr": a.lr}]
    if fast:                                       # T1: the neighbour gate starts at -8 and must be able to open within the run
        params.append({"params": fast, "lr": a.nbr_lr, "weight_decay": 0.0})
    if a.ft_blocks and not (a.lane_sep or a.pl_sep):
        enc_p = [p for p in enc.parameters() if p.requires_grad]; params.append({"params": enc_p, "lr": a.lr * a.enc_lr_mult})
        enc_ddp = torch.nn.parallel.DistributedDataParallel(enc, device_ids=[dev.index]); enc_fwd = enc_ddp
    else:
        enc_fwd = enc
    opt = torch.optim.AdamW(params, weight_decay=a.wd)
    steps_ep = a.clips // ws // a.bs; total = steps_ep * a.epochs if not a.max_steps else a.max_steps; warm = max(1, min(300, total // 10))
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
            P, y, _ = run_batch(enc_fwd, ddp, imgs if a.hires else imgs[0], rows.to(dev), Y, EV, True, gen, EM=EM, state=a.state)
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
        ddp.eval(); vs = torch.zeros(16, device=dev); vx = torch.zeros(17, device=dev)
        vdl = torch.utils.data.DataLoader(Clips(a.frames, Cva, 0, 0, train=False, hires=a.hires), batch_size=a.bs, num_workers=a.workers)
        with torch.no_grad():
            for *imgs, rows in vdl:
                imgs = [x.to(dev) for x in imgs]
                P, y, _ = run_batch(enc, model, imgs if a.hires else imgs[0], rows.to(dev), Y, EV, False, gen, EM=EM, state=a.state); loss, _ = loss_fn(P, y)
                j = SP.NAMES.index("F0_gap"); m = torch.isfinite(y[:, j]) & (y[:, j] < 40)
                jc = SP.NAMES.index("R0_close"); mc = torch.isfinite(y[:, jc]) & (y[:, SP.NAMES.index("R0_gap")] < 40)
                jl = SP.NAMES.index("ego_l"); ml = torch.isfinite(y[:, jl])
                if a.lane or a.lane_sep:
                    jy = [SP.NAMES.index("ln_L_y0"), SP.NAMES.index("ln_R_y0")]; my = torch.isfinite(y[:, jy]); je = SP.NAMES.index("ln_ego_l"); me = torch.isfinite(y[:, je])
                    vs[8:12] += torch.stack([((P[:, jy, 0] * 0.5 - y[:, jy]).abs() * my).nan_to_num().sum(), my.sum().float(),
                                           ((P[me, je, 0] * 0.5 - y[me, je]).abs()).sum(), me.sum().float()])
                if a.pl_sep:
                    jg, jf = SP.NAMES.index("pl_F_gap"), SP.NAMES.index("pl_F0_in"); mg = torch.isfinite(y[:, jg]); mf = torch.isfinite(y[:, jf])
                    vs[12:] += torch.stack([((P[mg, jg, 0] * 10 - y[mg, jg]).abs()).sum(), mg.sum().float(),
                                            ((P[mf, jf, 0] > 0).float() == y[mf, jf]).float().sum(), mf.sum().float()])
                if a.x_sep:
                    jx = [SP.NAMES.index(n) for n in ("x_road_left", "x_road_right", "x_F0_close", "x_R0_close")]
                    for q, (jj, scl) in enumerate(zip(jx, (3.0, 3.0, 3.0, 3.0))):
                        mm = torch.isfinite(y[:, jj]) & ((y[:, jj] < 8) if q < 2 else (y[:, jj] > 0.5))
                        vx[2 * q:2 * q + 2] += torch.stack([((P[mm, jj, 0] * scl - y[mm, jj]).abs()).sum(), mm.sum().float()])
                    for q, n in enumerate(("x_cross_pres", "x_F0_ttc2", "x_R0_ttc2")):
                        jj = SP.NAMES.index(n); mm = torch.isfinite(y[:, jj]); pr = P[mm, jj, 0] > 0; tt = y[mm, jj] > 0.5
                        vx[8 + 3 * q:11 + 3 * q] += torch.stack([(pr & tt).sum().float(), pr.sum().float(), tt.sum().float()])
                vs[:8] += torch.stack([loss * len(y), torch.tensor(float(len(y)), device=dev),
                                   ((P[m, j, 0] * 10 - y[m, j]).abs()).sum(), m.sum().float(),
                                   ((P[mc, jc, 0] * 3 - y[mc, jc]).abs()).sum(), mc.sum().float(),
                                   ((P[ml, jl, 0] * 0.5 - y[ml, jl]).abs()).sum(), ml.sum().float()])
        dist.all_reduce(vs); dist.all_reduce(vx); v = vs.tolist(); vl = v[0] / max(v[1], 1); X = vx.tolist()
        if a.x_sep:
            f1 = lambda tp, pp, tt: (2 * tp / max(pp + tt, 1), tp / max(pp, 1), tp / max(tt, 1))
            say(f"X EPOCH {ep} | road L MAE (<8 m) {X[0] / max(X[1], 1):.2f} m, R {X[2] / max(X[3], 1):.2f} m | close MAE (true > 0.5) F0 {X[4] / max(X[5], 1):.2f}, "
                f"R0 {X[6] / max(X[7], 1):.2f} m/s | cross F1/P/R {'/'.join(f'{x:.2f}' for x in f1(*X[8:11]))} | F0 ttc2 {'/'.join(f'{x:.2f}' for x in f1(*X[11:14]))} | "
                f"R0 ttc2 {'/'.join(f'{x:.2f}' for x in f1(*X[14:17]))}")
        say(f"EPOCH {ep} val_in loss {vl:.4f} | F0 gap MAE (<40 m) {v[2] / max(v[3], 1):.2f} m | R0 closing MAE {v[4] / max(v[5], 1):.2f} m/s | "
            f"ego lane offset MAE {v[6] / max(v[7], 1):.3f} m | epoch {(time.time() - t0) / 60:.1f} min"
            + (f" | LANE line y0 MAE {v[8] / max(v[9], 1):.3f} m, painted-lane offset MAE {v[10] / max(v[11], 1):.3f} m" if (a.lane or a.lane_sep) else "")
            + (f" | PL gap MAE {v[12] / max(v[13], 1):.3f} m, F0-in accuracy {v[14] / max(v[15], 1):.4f}" if a.pl_sep else ""))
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
