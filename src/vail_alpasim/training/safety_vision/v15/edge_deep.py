#!/usr/bin/env python3
"""Item 4 of EDGE_ACCURACY.md: a road-edge branch with its OWN copy of the last 2 encoder blocks.
v1.4's encoder (DINOv3 ConvNeXt-T to stage 3, all 9 stage-3 blocks fine-tuned in v1.4) runs as deployed; the edge branch takes the output
of stage-3 block 7 (shared, no grad) through trainable copies of blocks 8-9, then its own copies of v1.4's camera memory front-end (proj, age
code, temporal layer, cell / camera embeddings, memory norm, ego-speed input) and the stage-2 x query (X_v14_xsep4) -> x_road_left /
x_road_right only (Laplace mean / scale, the x query's units). Every v1.4 output and the v1.5 x outputs stay as they are; in the driver the
branch replaces only the two road-edge numbers.
Training: dg6 / dg6r train scenes, single GPU, loss = edge_train.xloss on the road fields (other x fields masked), --raw-labels / --near-w /
--over as edge_train.py; best = lowest val_in loss. Runtime: DeepVM (a vm_rt.VisionModule whose encoder also returns the branch features)
so vm_table_v15.py / vm_bench.py run unchanged through `python edge_deep.py table|bench ...`.
    CUDA_VISIBLE_DEVICES=g python edge_deep.py train --out RUN [--raw-labels] [--near-w 3] [--over 4]
    CUDA_VISIBLE_DEVICES=g python edge_deep.py eval --out RUN --split h3          -> RUN/pred_h3.npz (x_road columns only)
    CUDA_VISIBLE_DEVICES=g python edge_deep.py table|bench <vm_table_v15 / vm_bench args with --ckpt RUN/deep.pt>"""
import copy, json, math, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vm_spec as SP  # noqa: E402
from vm_model import Encoder, make_decoder, age_enc, normalize  # noqa: E402
import edge_train as ET  # noqa: E402
from vm_train import Clips, SLOT_IDX, jitter  # noqa: E402

SPLIT_AT = 7          # stage-3 blocks [0, 7) shared, [7, 9) copied into the branch


def mid(enc, x):
    """normalised frames (n, 3, h, w) -> stage-3 block-7 output (no grad, as the deployed encoder up to there)"""
    with torch.no_grad():
        for i in range(2):
            x = enc.stages[i](enc.down[i](x))
        x = enc.down[2](x)
        for b in list(enc.stages[2])[:SPLIT_AT]:
            x = b(x)
    return x


class Branch(nn.Module):
    def __init__(self, enc, dec):
        super().__init__()
        self.blocks = nn.Sequential(*[copy.deepcopy(b) for b in list(enc.stages[2])[SPLIT_AT:]])
        for n_ in ("proj", "age", "temporal", "mem_norm", "ego_in"):
            setattr(self, n_, copy.deepcopy(getattr(dec, n_)))
        self.cell = nn.Parameter(dec.cell.detach().clone()); self.cam = nn.Parameter(dec.cam.detach().clone())
        self.x_q = nn.Parameter(dec.x_q.detach().clone()); self.x_dec = copy.deepcopy(dec.x_dec); self.out_x = copy.deepcopy(dec.out_x)
        for p in self.parameters():
            p.requires_grad = True

    def feats(self, xm):
        """block-7 output (n, C, h, w) -> (n, cells, 384)"""
        return self.blocks(xm).flatten(2).transpose(1, 2)

    def forward(self, f, ev, known, cam_ok=None):
        """f (B, T, K, N, 384) branch features in SP.AGES order -> raw x outputs (B, n_out(X))"""
        B, T, K, N, _ = f.shape
        x = self.proj(f) + self.age(age_enc(torch.tensor(SP.AGES, device=f.device)))[None, :, None, None, :].to(f.dtype)
        x = x.permute(0, 2, 3, 1, 4).reshape(B * K * N, T, -1); x = self.temporal(x)[:, 0].reshape(B, K, N, -1)
        x = x + self.cell[None] + self.cam[None]; mem = self.mem_norm(x.reshape(B, K * N, -1))
        pad = None if cam_ok is None else (~cam_ok)[:, :, None].expand(B, K, N).reshape(B, K * N)
        e = self.ego_in(torch.stack([ev / 10.0 * known, known], -1).to(mem.dtype))
        h = self.x_dec(self.x_q[None].expand(B, -1, -1) + e[:, None], mem, memory_key_padding_mask=pad)
        return self.out_x(h[:, 0])


def load_frozen(dev):
    ck = torch.load(ET.V0, map_location="cpu", weights_only=False); a = ck["args"]; SP.enable_x()
    enc = Encoder(ET.REPO, ET.WTS, a["ft_blocks"]).to(dev).eval(); enc.load_state_dict(ck["enc_ft"])
    dec = make_decoder(a).to(dev).eval(); dec.load_state_dict(ck["decoder"], strict=True)
    for p in list(enc.parameters()) + list(dec.parameters()):
        p.requires_grad = False
    return enc, dec


def clip_feats(enc, br, imgs, train, gen, chunk=60):
    """(b, 10, K, h, w, 3) uint8 -> branch features for the W ends (b * W, T, K, N, 384); grad through the branch blocks only"""
    b, n10, K, h, w, _ = imgs.shape; x = imgs.reshape(b * n10 * K, h, w, 3); out = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, x.shape[0], chunk):
            xi = normalize(x[i:i + chunk]); xi = jitter(xi, gen) if train else xi
            out.append(br.feats(mid(enc, xi)))
    f = torch.cat(out).reshape(b, n10, K, -1, 384)
    return torch.stack([f[:, idx] for idx in SLOT_IDX], 1).reshape(b * SP.W, len(SP.AGES), K, -1, 384)


ROAD = [j for j, (n, _, _) in enumerate(SP.X_FIELDS) if n in ("x_road_left", "x_road_right")]


def road_only(Y):
    Z = torch.full_like(Y, float("nan")); Z[:, ROAD] = Y[:, ROAD]; return Z


def batch(enc, br, imgs, rows, EV, train, gen):
    f = clip_feats(enc, br, imgs, train, gen); r = rows.reshape(-1); ev = torch.nan_to_num(EV[r])
    known = (torch.rand(len(r), device=ev.device, generator=gen) > 0.15).float() if train else torch.ones(len(r), device=ev.device)
    cam_ok = (torch.rand(len(r), len(SP.CAMS), device=ev.device, generator=gen) > 0.05) if train else None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        raw = br(f, ev, known, cam_ok).float()
    return raw, r


def setup(a, dev):
    enc, dec = load_frozen(dev)
    C = pd.read_parquet(f"{a.index}/clips.parquet"); E = pd.read_parquet(f"{a.index}/ends.parquet").sort_values("row")
    EV = torch.tensor(E.ego_v.to_numpy(), dtype=torch.float32, device=dev)
    Yall = np.load(f"{a.index}/targets.npy", mmap_mode="r"); nm = {n: j for j, n in enumerate(SP.NAMES)}
    YX_np = np.asarray(Yall[:, [nm[n] for n, _, _ in SP.X_FIELDS]], np.float32)
    if getattr(a, "raw_labels", False):
        YX_np = ET.raw_labels(YX_np, E, ROAD[0], ROAD[1])
    return enc, dec, C, E, EV, YX_np


def train(a):
    dev = torch.device("cuda"); os.makedirs(a.out, exist_ok=True); log = open(f"{a.out}/train.log", "a")
    def say(s):
        line = f"{time.strftime('%m-%d %H:%M:%S')} {s}"; print(line, flush=True); log.write(line + "\n"); log.flush()
    torch.manual_seed(0); np.random.seed(0)
    enc, dec, C, E, EV, YX_np = setup(a, dev); YX = road_only(torch.from_numpy(YX_np).to(dev)); br = Branch(enc, dec).to(dev)
    R = np.stack([C[f"r{k}"].to_numpy() for k in range(SP.W)], 1); jl, jr = ROAD
    hit = (YX_np[:, 2] == 1) | (YX_np[:, 6] == 1) | (YX_np[:, 7] == 1) | (YX_np[:, jl] < 2) | (YX_np[:, jr] < 2)
    near1 = (YX_np[:, jl] - ET.HALF_W < 1.0) | (YX_np[:, jr] - ET.HALF_W < 1.0)
    C = C.assign(w=C.w.to_numpy() * np.where(hit[R].any(1), 3.0, 1.0) * np.where(near1[R].any(1), 1.0 + a.over, 1.0))
    Ctr = C[C.split == "train"]; Cva = C[C.split == "val_in"].sample(min(a.val_clips, int((C.split == "val_in").sum())), random_state=0).sort_values(["session", "t0"])
    pb = [p for n_, p in br.named_parameters() if n_.startswith("blocks")]; ph = [p for n_, p in br.named_parameters() if not n_.startswith("blocks")]
    opt = torch.optim.AdamW([{"params": pb, "lr": a.lr * a.enc_lr_mult}, {"params": ph, "lr": a.lr}], weight_decay=a.wd)
    steps_ep = a.clips // a.bs; total = steps_ep * a.epochs; warm = max(1, min(200, total // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    say(f"edge branch: blocks {SPLIT_AT}-8 copied ({sum(p.numel() for p in pb) / 1e6:.2f} M) + front-end + x query ({sum(p.numel() for p in ph) / 1e6:.2f} M); "
        f"raw_labels {a.raw_labels}, near_w {a.near_w}, over {a.over}; train clips {len(Ctr)}, val_in {len(Cva)}")
    json.dump(vars(a), open(f"{a.out}/args.json", "w"), indent=1); gen = torch.Generator(device=dev); gen.manual_seed(1234); best, step = float("inf"), 0
    for ep in range(-1, a.epochs):
        if ep >= 0:
            dl = torch.utils.data.DataLoader(Clips(a.frames, Ctr, steps_ep * a.bs, seed=ep * 100 + 11, train=True), batch_size=a.bs, num_workers=a.workers,
                                             pin_memory=True, prefetch_factor=4)
            br.train(); t0 = time.time(); agg, n = 0.0, 0
            for imgs, rows in dl:
                raw, r = batch(enc, br, imgs.to(dev, non_blocking=True), rows.to(dev), EV, True, gen)
                loss, _ = ET.xloss(raw, YX[r], a.near_w)
                opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(br.parameters(), 1.0); opt.step(); sched.step(); step += 1
                agg += float(loss); n += 1
                if step % 200 == 0:
                    say(f"ep {ep} step {step}/{total} loss {agg / n:.4f} | {n * a.bs / (time.time() - t0):.1f} clips/s")
        br.eval(); vl, vn, err = 0.0, 0, []
        with torch.no_grad():
            for imgs, rows in torch.utils.data.DataLoader(Clips(a.frames, Cva, 0, 0, train=False), batch_size=a.bs, num_workers=a.workers):
                raw, r = batch(enc, br, imgs.to(dev), rows.to(dev), EV, False, gen); y = YX[r]; l, _ = ET.xloss(raw, y, 0.0); vl += float(l) * len(r); vn += len(r)
                for jj, oi in ((jl, 0), (jr, 2)):
                    t = y[:, jj]; p = raw[:, oi] * 3.0; m = torch.isfinite(t) & (t - ET.HALF_W < 2.0); err += list(zip(p[m].tolist(), t[m].tolist()))
        vl /= max(vn, 1); d = np.array([x - y for x, y in err])
        say(f"EPOCH {ep} val_in road loss {vl:.4f} | margin < 2 m rows {len(d)}: median |err| {np.median(np.abs(d)):.3f} m, bias {np.median(d):+.3f} m")
        if ep >= 0 and vl < best:
            best = vl; torch.save({"branch": br.state_dict(), "args": vars(a), "epoch": ep, "val_loss": vl, "base": ET.V0CAL, "split_at": SPLIT_AT}, f"{a.out}/deep.pt"); say(f"best -> ep {ep}")
    say("TRAIN_DONE")


def evaluate(a):
    from vm_eval import eval_clips
    dev = torch.device("cuda"); enc, dec, C, E, EV, _ = setup(a, dev); br = Branch(enc, dec).to(dev).eval()
    br.load_state_dict(torch.load(f"{a.out}/deep.pt", map_location="cpu")["branch"]); gen = torch.Generator(device=dev); gen.manual_seed(0)
    Cs = eval_clips(C[C.split == a.split]); rows_all, P_all = [], []
    with torch.no_grad():
        for imgs, rows in torch.utils.data.DataLoader(Clips(a.frames, Cs, 0, 0, train=False), batch_size=a.bs, num_workers=a.workers):
            raw, r = batch(enc, br, imgs.to(dev), rows.to(dev), EV, False, gen); P = np.full((len(r), len(SP.TARGETS), 2), np.nan, np.float32)
            nm = {n: j for j, n in enumerate(SP.NAMES)}
            for name, oi in (("x_road_left", 0), ("x_road_right", 2)):
                P[:, nm[name], 0] = raw[:, oi].cpu().numpy(); P[:, nm[name], 1] = raw[:, oi + 1].cpu().numpy()
            rows_all.append(r.cpu().numpy()); P_all.append(P)
    rows = np.concatenate(rows_all); P = np.concatenate(P_all); _, u = np.unique(rows, return_index=True)
    np.savez_compressed(f"{a.out}/pred_{a.split}.npz", rows=rows[u], P=P[u], has_state=np.zeros(len(u), bool)); print("wrote", len(u), "ends", flush=True)


def install_runtime():
    """vm_rt.VisionModule -> DeepVM for a deep.pt checkpoint (vm_table_v15 / vm_bench unchanged)"""
    import vm_rt
    Base, base_run = vm_rt.VisionModule, vm_rt._run

    class BranchEnc(nn.Module):
        def __init__(self, enc, br):
            super().__init__(); self.enc, self.br, self.buf = enc, br, []

        def forward(self, x):
            xm = mid(self.enc, x)
            y = xm
            for b in list(self.enc.stages[2])[SPLIT_AT:]:
                y = b(y)
            self.buf.append(self.br.feats(xm)); return y.flatten(2).transpose(1, 2)

    class DeepVM(Base):
        def __init__(self, ckpt, dinov3_repo, dinov3_weights, device="cuda", chunk=5):
            dk = torch.load(ckpt, map_location="cpu", weights_only=False); super().__init__(dk["base"], dinov3_repo, dinov3_weights, device, chunk)
            SP.enable_x(); self.br = Branch(self.enc, self.dec).to(self.dev).eval(); self.br.load_state_dict(dk["branch"])
            for p in self.br.parameters():
                p.requires_grad = False
            self.enc = BranchEnc(self.enc, self.br).eval()

        def _run(self, by_cam, ego_speed, cam_ok, sid=None, now=None):
            self.enc.buf = []; P, t2 = base_run(self, by_cam, ego_speed, cam_ok, sid, now)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                fb = torch.cat(self.enc.buf).reshape(len(SP.CAMS), len(SP.AGES), -1, 384).permute(1, 0, 2, 3)[None]
                ev = torch.tensor([0.0 if ego_speed is None else float(ego_speed)], device=self.dev); kn = torch.tensor([0.0 if ego_speed is None else 1.0], device=self.dev)
                raw = self.br(fb, ev, kn, torch.tensor([cam_ok], device=self.dev)).float()[0].cpu().numpy()
            nm = {n: j for j, n in enumerate(SP.NAMES)}; P = P.copy()
            for name, oi in (("x_road_left", 0), ("x_road_right", 2)):
                P[nm[name], 0], P[nm[name], 1] = raw[oi], raw[oi + 1]
            return P, t2

    vm_rt.VisionModule = DeepVM


def main():
    mode = sys.argv.pop(1)
    if mode in ("table", "bench"):
        install_runtime(); import importlib
        m = importlib.import_module("vm_table_v15" if mode == "table" else "vm_bench"); return m.main()
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="<SFT_ROOT>/vf_frames"); ap.add_argument("--index", default="<SFT_ROOT>/vf_frames/vm5"); ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--clips", type=int, default=20000); ap.add_argument("--bs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1.5e-4); ap.add_argument("--enc-lr-mult", type=float, default=0.3); ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--val-clips", type=int, default=2500); ap.add_argument("--near-w", type=float, default=0.0)
    ap.add_argument("--over", type=float, default=0.0); ap.add_argument("--raw-labels", action="store_true"); ap.add_argument("--split", default="h3")
    a = ap.parse_args()
    (train if mode == "train" else evaluate)(a)


if __name__ == "__main__":
    main()
