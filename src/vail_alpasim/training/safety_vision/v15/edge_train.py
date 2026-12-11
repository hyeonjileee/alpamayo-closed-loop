#!/usr/bin/env python3
"""Road-edge accuracy variants of the v1.5 x query (OFFROAD_CATCH_V15.md, VISION_V15_STAGE2.md).
Start: the stage-2 checkpoint X_v14_xsep4/best.pt (frozen v1.4 + x query). Here the x query (x_q + 2-layer x_dec + out_x, the same shapes)
keeps training head-only on the FROZEN v1.4 camera memory (no grad, bf16, single GPU, as light_train.py), with every x field's stage-2 loss
(vm_model.loss_fn rules: Laplace NLL + L1 on the mean, closing rows weighted, LW_X weights) and these changes on x_road_left / x_road_right:
  --near-w W    rows whose true box margin (d - 1.08 m, the ego half width) is < 2 m weighted 1 + W (normalised to mean 1) - the near range
                is where the offroad guard needs the number
  --over K      clips with an end whose true margin < 1 m on either side drawn 1 + K times more (on top of stage 2's x-weight 2 for edge < 2 m,
                crossing car, TTC < 2 s)
  --raw-labels  road-edge labels WITHOUT the scene lane bias (x_labels.py adds +bias on the left / -bias on the right; undone here). The
                scorer's offroad check and the val182 / offroad-target truths use the map as it is (bias 0); V0's errors on the holdouts
                follow the bias with slope -0.35 to -0.43 (EDGE_ACCURACY.md)
Fixed selection: best epoch = lowest val_in ROAD-EDGE loss (the x_road_* Laplace loss without the near weight; training scenes only) - from
20:4x; round 1 (E0-E2) selected on the whole x loss, which the other x fields dominate. Every epoch's head is kept (epN.pt). Output RUN/best.pt (head) and RUN/best_cal.pt = the stage-2
checkpoint with the x weights replaced (vm_eval.py / vm_table_v15.py / vm_bench.py read it as any v1.5 checkpoint; every v1.4 output and
calibration unchanged).
    CUDA_VISIBLE_DEVICES=g python edge_train.py --out RUN [--near-w 3] [--over 4] [--epochs 2 --clips 20000]"""
import argparse, json, math, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vm_spec as SP  # noqa: E402
from vm_model import Encoder, make_decoder  # noqa: E402
from vm_train import Clips, features  # noqa: E402

V0 = "<SFT_ROOT>/vf_frames/vm_runs/X_v14_xsep4/best.pt"; V0CAL = "<SFT_ROOT>/vf_frames/vm_runs/X_v14_xsep4/best_cal.pt"
V = "<SFT_ROOT>/analysis/qsel/gate/vf/ctx_fv2b"; REPO, WTS = f"{V}/dinov3_repo", f"{V}/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth"
HALF_W = 2.157 / 2


class XHead(nn.Module):
    """a copy of the stage-2 x query (same parameter names as Decoder's x part)"""
    def __init__(self, dec):
        super().__init__()
        self.x_q = nn.Parameter(dec.x_q.detach().clone())
        self.x_dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(192, 6, 4 * 192, 0.1, batch_first=True, norm_first=True), 2)
        self.x_dec.load_state_dict(dec.x_dec.state_dict())
        self.out_x = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, SP.n_out(SP.X_FIELDS))); self.out_x.load_state_dict(dec.out_x.state_dict())

    def forward(self, mem, pad, e):
        h = self.x_dec(self.x_q[None].expand(mem.shape[0], -1, -1) + e[:, None], mem, memory_key_padding_mask=pad)
        return self.out_x(h[:, 0])


def frozen(dev):
    ck = torch.load(V0, map_location="cpu", weights_only=False); a = ck["args"]; SP.enable_x()
    enc = Encoder(REPO, WTS, a["ft_blocks"]).to(dev).eval(); enc.load_state_dict(ck["enc_ft"]) if ck.get("enc_ft") else None
    dec = make_decoder(a).to(dev).eval(); dec.load_state_dict(ck["decoder"], strict=True)
    for p in list(enc.parameters()) + list(dec.parameters()):
        p.requires_grad = False
    dec.decode = lambda mem, pad, ev, ek, prev: (mem, pad)
    return enc, dec


def memory(enc, dec, imgs, rows, EV, train, gen):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        f = features(enc, imgs, train, gen); r = rows.reshape(-1); ev = torch.nan_to_num(EV[r])
        known = (torch.rand(len(r), device=ev.device, generator=gen) > 0.15).float() if train else torch.ones(len(r), device=ev.device)
        cam_ok = (torch.rand(len(r), len(SP.CAMS), device=ev.device, generator=gen) > 0.05) if train else None
        mem, pad = dec(f, ev, known, cam_ok)
        e = dec.ego_in(torch.stack([ev / 10.0 * known, known], -1).to(mem.dtype))
    return mem, pad, e, r


def raw_labels(YX_np, E, jl, jr):
    """undo x_labels.py's scene lane bias on the road-edge columns (rows in E.row order)"""
    B = pd.read_parquet("<SFT_ROOT>/vf_frames/dg6/scene_lane_bias.parquet"); hb = E.scene.map(dict(zip(B.scene, B.bias_used))).fillna(0.0).to_numpy()
    Y = YX_np.copy()
    for j, sg in ((jl, 1.0), (jr, -1.0)):
        v = Y[:, j]; Y[:, j] = np.where(np.isfinite(v) & (v < 15.0), np.clip(v - sg * hb, 0.0, 15.0), v)
    return Y


def xloss(raw, Y, near_w):
    """raw (B, n_out(X)) x outputs, Y (B, len(X_FIELDS)) x targets -> total, per-field"""
    tot, per, i = 0.0, {}, 0
    for j, (name, kind, sc) in enumerate(SP.X_FIELDS):
        y = Y[:, j]; m = torch.isfinite(y)
        if kind == "bce":
            if m.any():
                l = nn.functional.binary_cross_entropy_with_logits(raw[m, i].float(), y[m].float()); tot = tot + SP.LW_X.get(name, 1.0) * l; per[name] = l.detach()
            i += 1; continue
        if m.any():
            mu = raw[m, i].float(); lb = raw[m, i + 1].float().clamp(-5, 3); z = y[m].float() / sc
            if name in ("x_F0_close", "x_R0_close"):
                rw = 1.0 + SP.X_CLOSE_W * (y[m].float() > 0.5).float()
            elif name in ("x_road_left", "x_road_right") and near_w:
                rw = 1.0 + near_w * ((y[m].float() - HALF_W) < 2.0).float()
            else:
                rw = torch.ones_like(z)
            rw = rw / rw.mean()
            l = (rw * ((z - mu).abs() / lb.exp() + lb)).mean() + 1.0 * (rw * (z - mu).abs()).mean()      # L1_MEAN 1.0 as stage 2
            tot = tot + SP.LW_X.get(name, 1.0) * l; per[name] = l.detach()
        i += 2
    return tot, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="<SFT_ROOT>/vf_frames"); ap.add_argument("--index", default="<SFT_ROOT>/vf_frames/vm5"); ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--clips", type=int, default=20000); ap.add_argument("--bs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1.5e-4); ap.add_argument("--wd", type=float, default=0.05); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--val-clips", type=int, default=2500); ap.add_argument("--near-w", type=float, default=0.0); ap.add_argument("--over", type=float, default=0.0)
    ap.add_argument("--raw-labels", action="store_true")
    a = ap.parse_args(); dev = torch.device("cuda"); os.makedirs(a.out, exist_ok=True); log = open(f"{a.out}/train.log", "a")
    def say(s):
        line = f"{time.strftime('%m-%d %H:%M:%S')} {s}"; print(line, flush=True); log.write(line + "\n"); log.flush()
    torch.manual_seed(0); np.random.seed(0)
    enc, dec = frozen(dev); head = XHead(dec).to(dev)
    C = pd.read_parquet(f"{a.index}/clips.parquet"); E = pd.read_parquet(f"{a.index}/ends.parquet").sort_values("row")
    EV = torch.tensor(E.ego_v.to_numpy(), dtype=torch.float32, device=dev)
    Yall = np.load(f"{a.index}/targets.npy", mmap_mode="r"); nm = {n: j for j, n in enumerate(SP.NAMES)}
    xi = [nm[n] for n, _, _ in SP.X_FIELDS]; YX_np = np.asarray(Yall[:, xi], np.float32); YX = torch.from_numpy(YX_np).to(dev)
    R = np.stack([C[f"r{k}"].to_numpy() for k in range(SP.W)], 1)
    jl, jr = [n for n, _, _ in SP.X_FIELDS].index("x_road_left"), [n for n, _, _ in SP.X_FIELDS].index("x_road_right")
    if a.raw_labels:
        YX_np = raw_labels(YX_np, E, jl, jr); YX = torch.from_numpy(YX_np).to(dev)
    hit = (YX_np[:, 2] == 1) | (YX_np[:, 6] == 1) | (YX_np[:, 7] == 1) | (YX_np[:, jl] < 2) | (YX_np[:, jr] < 2)
    near1 = (YX_np[:, jl] - HALF_W < 1.0) | (YX_np[:, jr] - HALF_W < 1.0)
    w = C.w.to_numpy() * np.where(hit[R].any(1), 3.0, 1.0) * np.where(near1[R].any(1), 1.0 + a.over, 1.0); C = C.assign(w=w)
    Ctr = C[C.split == "train"]; Cva = C[C.split == "val_in"].sample(min(a.val_clips, int((C.split == "val_in").sum())), random_state=0).sort_values(["session", "t0"])
    say(f"init {V0}; near_w {a.near_w}, over {a.over}; train clips {len(Ctr)} (near-1m clips {near1[R[Ctr.index]].any(1).mean():.1%}), val_in {len(Cva)}; "
        f"head params {sum(p.numel() for p in head.parameters()) / 1e6:.2f} M")
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.wd)
    steps_ep = a.clips // a.bs; total = steps_ep * a.epochs; warm = max(1, min(200, total // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    json.dump(vars(a), open(f"{a.out}/args.json", "w"), indent=1); gen = torch.Generator(device=dev); gen.manual_seed(1234); best, step = float("inf"), 0
    for ep in range(-1, a.epochs):                     # ep -1: the start (stage-2 head) on the same val_in clips, no training
        if ep >= 0:
            dl = torch.utils.data.DataLoader(Clips(a.frames, Ctr, steps_ep * a.bs, seed=ep * 100 + 7, train=True), batch_size=a.bs, num_workers=a.workers,
                                             pin_memory=True, prefetch_factor=4)
            head.train(); t0 = time.time(); agg, n = 0.0, 0
            for imgs, rows in dl:
                mem, pad, e, r = memory(enc, dec, imgs.to(dev, non_blocking=True), rows.to(dev), EV, True, gen)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    raw = head(mem, pad, e).float()
                loss, _ = xloss(raw, YX[r], a.near_w)
                opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step(); sched.step(); step += 1
                agg += float(loss); n += 1
                if step % 200 == 0:
                    say(f"ep {ep} step {step}/{total} loss {agg / n:.4f} | {n * a.bs / (time.time() - t0):.1f} clips/s, lr {sched.get_last_lr()[0]:.2e}")
        head.eval(); vl, vn, err = 0.0, 0, []
        vdl = torch.utils.data.DataLoader(Clips(a.frames, Cva, 0, 0, train=False), batch_size=a.bs, num_workers=a.workers)
        with torch.no_grad():
            for imgs, rows in vdl:
                mem, pad, e, r = memory(enc, dec, imgs.to(dev), rows.to(dev), EV, False, gen)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    raw = head(mem, pad, e).float()
                y = YX[r]; yr = torch.full_like(y, float("nan")); yr[:, [jl, jr]] = y[:, [jl, jr]]
                l, _ = xloss(raw, yr, 0.0); vl += float(l) * len(r); vn += len(r)
                for jj, oi in ((jl, 0), (jr, 2)):
                    t = y[:, jj]; p = raw[:, oi] * 3.0; m = torch.isfinite(t) & (t - HALF_W < 2.0)
                    err += [(float(a_), float(b_)) for a_, b_ in zip(p[m].tolist(), t[m].tolist())]
        vl /= max(vn, 1); E_ = np.array(err) if err else np.zeros((0, 2)); d = E_[:, 0] - E_[:, 1] if len(E_) else np.zeros(0)
        say(f"EPOCH {ep} val_in road loss {vl:.4f} | margin < 2 m rows {len(d)}: median |err| {np.median(np.abs(d)):.3f} m, bias {np.median(d):+.3f} m"
            + (f" | epoch {(time.time() - t0) / 60:.1f} min" if ep >= 0 else " (start)"))
        if ep >= 0:
            ck = {"head": head.state_dict(), "args": vars(a), "epoch": ep, "val_loss": vl}; torch.save(ck, f"{a.out}/ep{ep}.pt")
            if vl < best:
                best = vl; torch.save(ck, f"{a.out}/best.pt"); say(f"best -> ep {ep}")
    hk = torch.load(f"{a.out}/best.pt", map_location="cpu")["head"]; full = torch.load(V0CAL, map_location="cpu", weights_only=False)
    for k, v in hk.items():
        assert k in full["decoder"], k
        full["decoder"][k] = v
    full["edge_variant"] = vars(a); torch.save(full, f"{a.out}/best_cal.pt"); say("TRAIN_DONE")


if __name__ == "__main__":
    main()
