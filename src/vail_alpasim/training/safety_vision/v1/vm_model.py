"""Vision module v1 (D380): frozen DINOv3 ConvNeXt-T stage3 (the deployed heads' encoder, 14 x 24 cells x 384 per image) for 6 cameras x
5 frame ages, then (1) per-cell temporal attention over the ages (motion), (2) learned per-camera cell + camera embeddings, (3) a query
decoder: one query per output slot (10 lane slots, VRU, ego-in-lane, stop line) attends over all cameras' cells. Ego speed (m/s, from the
driver's ego state) enters every query; it may be unknown (flag 0). A camera can be missing (key padding mask)."""
import math, os, sys
import torch, torch.nn as nn
import vm_spec as SP

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
NCELL, C = 14 * 24, 384


class Encoder(nn.Module):
    """DINOv3 ConvNeXt-T up to stage 3 (fp32 weights; run under bf16 autocast as the deployed heads)"""
    def __init__(self, repo, weights, ft_blocks=0):
        super().__init__()
        sys.path.insert(0, repo)
        from dinov3.hub.backbones import dinov3_convnext_tiny
        m = dinov3_convnext_tiny(pretrained=True, weights=weights)
        self.down = nn.ModuleList(m.downsample_layers[:3]); self.stages = nn.ModuleList(m.stages[:3]); self.ft_blocks = ft_blocks
        for p in self.parameters():
            p.requires_grad = False
        if ft_blocks:
            for blk in list(self.stages[2])[-ft_blocks:]:
                for p in blk.parameters():
                    p.requires_grad = True

    def forward(self, x):                      # x (n, 3, 224, 392) normalised -> (n, 336, 384)
        for i in range(3):
            if self.ft_blocks and i == 2:
                x = self.down[i](x); blocks = list(self.stages[i]); k = len(blocks) - self.ft_blocks
                with torch.no_grad():
                    for b in blocks[:k]:
                        x = b(x)
                for b in blocks[k:]:
                    x = b(x)
            else:
                with torch.no_grad():
                    x = self.stages[i](self.down[i](x))
        return x.flatten(2).transpose(1, 2)


def age_enc(a, d=16):
    f = torch.exp(torch.arange(0, d, 2, device=a.device).float() * (-math.log(50.0) / d)); x = a[..., None] * f
    return torch.cat([torch.sin(x), torch.cos(x)], -1)


class Decoder(nn.Module):
    def __init__(self, D=192, heads=6, n_dec=3, drop=0.1):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(C), nn.Linear(C, D)); self.age = nn.Linear(16, D)
        self.temporal = nn.TransformerEncoderLayer(D, heads, 2 * D, drop, batch_first=True, norm_first=True)
        self.cam = nn.Parameter(torch.randn(len(SP.CAMS), 1, D) * 0.02); self.cell = nn.Parameter(torch.randn(len(SP.CAMS), NCELL, D) * 0.02)
        self.mem_norm = nn.LayerNorm(D)
        self.nq = len(SP.SLOTS) + 3
        self.query = nn.Parameter(torch.randn(self.nq, D) * 0.02)
        self.ego_in = nn.Sequential(nn.Linear(2, D), nn.GELU(), nn.Linear(D, D))
        self.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(D, heads, 4 * D, drop, batch_first=True, norm_first=True), n_dec)
        self.out_slot = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, SP.n_out(SP.SLOT_FIELDS)))
        self.out_vru = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, SP.n_out(SP.VRU_FIELDS)))
        self.out_ego = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, SP.n_out(SP.EGO_FIELDS)))
        self.out_stop = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, SP.n_out(SP.STOP_FIELDS)))

    def forward(self, f, ego_v, ego_known, cam_ok=None):
        """f (B, T, K, N, C) encoder cells for ages SP.AGES (newest first); ego_v (B,) m/s; ego_known (B,) 0/1; cam_ok (B, K) bool"""
        B, T, K, N, _ = f.shape
        x = self.proj(f) + self.age(age_enc(torch.tensor(SP.AGES, device=f.device)))[None, :, None, None, :].to(f.dtype)
        x = x.permute(0, 2, 3, 1, 4).reshape(B * K * N, T, -1)
        x = self.temporal(x)[:, 0].reshape(B, K, N, -1) + self.cell[None] + self.cam[None]
        mem = self.mem_norm(x.reshape(B, K * N, -1))
        pad = None if cam_ok is None else (~cam_ok)[:, :, None].expand(B, K, N).reshape(B, K * N)
        e = self.ego_in(torch.stack([ego_v / 10.0 * ego_known, ego_known], -1).to(mem.dtype))
        q = self.query[None].expand(B, -1, -1) + e[:, None]
        h = self.dec(q, mem, memory_key_padding_mask=pad)
        ns = len(SP.SLOTS)
        return {"slot": self.out_slot(h[:, :ns]), "vru": self.out_vru(h[:, ns]), "ego": self.out_ego(h[:, ns + 1]), "stop": self.out_stop(h[:, ns + 2])}


class DecoderHi(Decoder):
    """G: cameras with different cell counts (HI_CAMS at 512x288 -> 18x32 cells, the others 14x24); per-camera cell embeddings,
    forward takes a list of per-camera features (B, T, N_k, C) in SP.CAMS order"""
    def __init__(self, D=192, heads=6, n_dec=3, drop=0.1):
        super().__init__(D, heads, n_dec, drop)
        del self.cell
        self.ncell = [SP.n_cells(c, True) for c in SP.CAMS]
        self.cells = nn.ParameterList([nn.Parameter(torch.randn(n, D) * 0.02) for n in self.ncell])

    def forward(self, fs, ego_v, ego_known, cam_ok=None):
        B, T = fs[0].shape[:2]; a = self.age(age_enc(torch.tensor(SP.AGES, device=fs[0].device)))
        toks = []
        for k, f in enumerate(fs):
            x = self.proj(f) + a[None, :, None, :].to(f.dtype); N = x.shape[2]
            x = self.temporal(x.permute(0, 2, 1, 3).reshape(B * N, T, -1))[:, 0].reshape(B, N, -1)
            toks.append(x + self.cells[k][None] + self.cam[k][None])
        mem = self.mem_norm(torch.cat(toks, 1))
        pad = None if cam_ok is None else torch.cat([(~cam_ok[:, k])[:, None].expand(B, n) for k, n in enumerate(self.ncell)], 1)
        e = self.ego_in(torch.stack([ego_v / 10.0 * ego_known, ego_known], -1).to(mem.dtype))
        q = self.query[None].expand(B, -1, -1) + e[:, None]
        h = self.dec(q, mem, memory_key_padding_mask=pad)
        ns = len(SP.SLOTS)
        return {"slot": self.out_slot(h[:, :ns]), "vru": self.out_vru(h[:, ns]), "ego": self.out_ego(h[:, ns + 1]), "stop": self.out_stop(h[:, ns + 2])}


def make_decoder(args):
    """the decoder class a checkpoint was trained with (v1 = Decoder; G --hires = DecoderHi)"""
    return (DecoderHi if args.get("hires") else Decoder)(args["D"], 6, args["n_dec"])


def normalize(x_uint8):
    """(n, 224, 392, 3) uint8 -> (n, 3, 224, 392) float normalised"""
    x = x_uint8.permute(0, 3, 1, 2).float() / 255.0
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def flat_outputs(o):
    """decoder output dict -> (B, len(SP.TARGETS), 2) [mean-or-logit, log_b (nan for bce)] in SP.TARGETS order"""
    cols = []
    for gi, (g, fields) in enumerate(SP.GROUPS):
        raw = o["slot"][:, gi] if g in SP.SLOTS else o[g]
        i = 0
        for name, kind, sc in fields:
            if kind == "bce":
                cols.append(torch.stack([raw[:, i], torch.full_like(raw[:, i], float("nan"))], -1)); i += 1
            else:
                cols.append(torch.stack([raw[:, i], raw[:, i + 1]], -1)); i += 2
    return torch.stack(cols, 1)


L1_MEAN = 0.0      # 19:2x fix: + L1_MEAN * |z - mean| on every regression (B: the Laplace NLL alone let ego_l / ego_psi stall with a wide b)


def loss_fn(P, Y):
    """P (B, n_targets, 2) from flat_outputs, Y (B, n_targets) targets (NaN = no label) -> total, per-target mean losses"""
    tot, per = 0.0, {}
    for j, (name, kind, sc) in enumerate(SP.TARGETS):
        y = Y[:, j]; m = torch.isfinite(y)
        if not m.any():
            continue
        if kind == "bce":
            l = nn.functional.binary_cross_entropy_with_logits(P[m, j, 0].float(), y[m].float())
        else:
            mu = P[m, j, 0].float(); lb = P[m, j, 1].float().clamp(-5, 3); z = y[m].float() / sc
            l = ((z - mu).abs() / lb.exp() + lb).mean() + L1_MEAN * (z - mu).abs().mean()
        w = SP.LW.get(name, 1.0); tot = tot + w * l; per[name] = l.detach()
    return tot, per
