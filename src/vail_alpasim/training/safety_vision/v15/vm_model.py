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


class NbrTemporal(nn.Module):
    """T1 (10-27): temporal fusion of one camera's cells where the newest cell token attends over the 3 x 3 neighbourhood at every age
    (5 ages x 9 = 45 tokens), so a turn that shifts the image can still be followed. Parameter names match nn.TransformerEncoderLayer
    (norm_first, relu), so a v1 checkpoint's temporal layer loads into it; neighbours start nearly shut (logit bias -8, own cell 0; vm_train gives nbr_bias a high lr)."""
    def __init__(self, D, heads, ff, drop):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(D, heads, dropout=drop, batch_first=True)
        self.linear1 = nn.Linear(D, ff); self.dropout = nn.Dropout(drop); self.linear2 = nn.Linear(ff, D)
        self.norm1 = nn.LayerNorm(D); self.norm2 = nn.LayerNorm(D); self.dropout1 = nn.Dropout(drop); self.dropout2 = nn.Dropout(drop)
        self.nbr = nn.Parameter(torch.zeros(9, D)); b = torch.full((9,), -8.0); b[4] = 0.0; self.nbr_bias = nn.Parameter(b)

    def forward(self, x, h, w):
        """x (B, T, N, D), N = h * w, age 0 first -> (B, N, D) newest cell tokens"""
        B, T, N, D = x.shape
        u = nn.functional.unfold(x.permute(0, 1, 3, 2).reshape(B * T, D, h, w), 3, padding=1)            # (B*T, D*9, N)
        kv = (u.reshape(B, T, D, 9, N).permute(0, 4, 1, 3, 2) + self.nbr.to(x.dtype)).reshape(B * N, T * 9, D)
        valid = nn.functional.unfold(torch.ones(1, 1, h, w, device=x.device), 3, padding=1)[0]             # (9, N)
        kpm = (valid.T < 0.5)[:, None, :].expand(N, T, 9).reshape(1, N, T * 9).expand(B, N, T * 9).reshape(B * N, T * 9)
        bias = self.nbr_bias[None, :].expand(T, 9).reshape(1, T * 9)
        q = x[:, 0].reshape(B * N, 1, D); qn, kn = self.norm1(q), self.norm1(kv)
        mask = bias[None].expand(B * N, 1, T * 9).masked_fill(kpm[:, None, :], float("-inf"))
        mask = mask.repeat_interleave(self.self_attn.num_heads, 0).to(qn.dtype)
        y = q + self.dropout1(self.self_attn(qn, kn, kn, attn_mask=mask, need_weights=False)[0])
        y = y + self.dropout2(self.linear2(self.dropout(nn.functional.relu(self.linear1(self.norm2(y))))))
        return y.reshape(B, N, D)


EGO_AGE_IDX = [None] + [SP.EGO_OFFS.index(a) for a in SP.AGES[1:]]      # age -> column of egomo (age 0 = the pose itself)
DEC_OFFS = [0.4, 0.8, 1.2]                                              # T2: decision gaps seen in training


def egomo_feats(egomo, dtype):
    """(B, len(EGO_OFFS), 3) relative poses (NaN unknown) -> (B, T, 4) per-age features [dx/10, dy/5, dyaw/0.3, known]"""
    B = egomo.shape[0]; out = torch.zeros(B, len(SP.AGES), 4, device=egomo.device)
    out[:, 0, 3] = 1.0
    for t, j in enumerate(EGO_AGE_IDX[1:], 1):
        v = egomo[:, j]; k = torch.isfinite(v).all(-1)
        out[:, t, :3] = torch.nan_to_num(v) / torch.tensor([10.0, 5.0, 0.3], device=v.device); out[:, t, 3] = k.float()
        out[~k, t, :3] = 0.0
    return out.to(dtype)


class Decoder(nn.Module):
    def __init__(self, D=192, heads=6, n_dec=3, drop=0.1, lane=False, t1=False, state=False, lane_sep=False, pl_sep=False, x_sep=False):
        super().__init__()
        self.lane, self.t1, self.state, self.lane_sep, self.pl_sep, self.x_sep = lane and not lane_sep, t1, state, lane_sep, pl_sep, x_sep
        lane = self.lane
        self.proj = nn.Sequential(nn.LayerNorm(C), nn.Linear(C, D)); self.age = nn.Linear(16, D)
        self.temporal = NbrTemporal(D, heads, 2 * D, drop) if t1 else nn.TransformerEncoderLayer(D, heads, 2 * D, drop, batch_first=True, norm_first=True)
        if t1:                                  # ego motion of each age (relative pose), zero-initialised: starts as v1
            self.ego_mo = nn.Sequential(nn.Linear(4, D), nn.GELU(), nn.Linear(D, D)); nn.init.zeros_(self.ego_mo[2].weight); nn.init.zeros_(self.ego_mo[2].bias)
        if state:                               # T2: the previous decision's query states + gap / ego motion since then, zero-initialised
            self.state_norm = nn.LayerNorm(D); self.state_in = nn.Sequential(nn.Linear(D + 5, D), nn.GELU(), nn.Linear(D, D))
            nn.init.zeros_(self.state_in[2].weight); nn.init.zeros_(self.state_in[2].bias)
        self.cam = nn.Parameter(torch.randn(len(SP.CAMS), 1, D) * 0.02); self.cell = nn.Parameter(torch.randn(len(SP.CAMS), NCELL, D) * 0.02)
        self.mem_norm = nn.LayerNorm(D)
        self.nq = len(SP.SLOTS) + 3 + int(lane)                    # lane checkpoints: one more query (painted lane lines)
        self.query = nn.Parameter(torch.randn(self.nq, D) * 0.02)
        self.ego_in = nn.Sequential(nn.Linear(2, D), nn.GELU(), nn.Linear(D, D))
        self.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(D, heads, 4 * D, drop, batch_first=True, norm_first=True), n_dec)
        self.out_slot = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, SP.n_out(SP.SLOT_FIELDS)))
        self.out_vru = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, SP.n_out(SP.VRU_FIELDS)))
        self.out_ego = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, SP.n_out(SP.EGO_FIELDS)))
        self.out_stop = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, SP.n_out(SP.STOP_FIELDS)))
        if lane:
            self.out_lane = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, SP.n_out(SP.LANE_FIELDS)))
            qm = torch.zeros(self.nq, self.nq, dtype=torch.bool); qm[:-1, -1] = True     # v1 queries do not see the lane query: same v1 outputs
            self.register_buffer("qmask", qm, persistent=False)
        else:
            self.qmask = None
        if lane_sep:                            # L0 (D386): own lane query + 2-layer decoder on the same memory; the v1 path is untouched
            self.lane_q = nn.Parameter(torch.randn(1, D) * 0.02)
            self.lane_dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(D, heads, 4 * D, drop, batch_first=True, norm_first=True), 2)
            self.out_lane = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, SP.n_out(SP.LANE_FIELDS)))
        if pl_sep:                              # D387: painted-lane lead, own query + 2-layer decoder on the same memory; all else untouched
            self.pl_q = nn.Parameter(torch.randn(1, D) * 0.02)
            self.pl_dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(D, heads, 4 * D, drop, batch_first=True, norm_first=True), 2)
            self.out_pl = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, SP.n_out(SP.PL_FIELDS)))
        if x_sep:                               # v1.5 x query (vm_v15): own query + 2-layer decoder on the same memory; all else untouched
            self.x_q = nn.Parameter(torch.randn(1, D) * 0.02)
            self.x_dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(D, heads, 4 * D, drop, batch_first=True, norm_first=True), 2)
            self.out_x = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, SP.n_out(SP.X_FIELDS)))

    def heads(self, h):
        ns = len(SP.SLOTS)
        o = {"slot": self.out_slot(h[:, :ns]), "vru": self.out_vru(h[:, ns]), "ego": self.out_ego(h[:, ns + 1]), "stop": self.out_stop(h[:, ns + 2])}
        if self.lane:
            o["lane"] = self.out_lane(h[:, ns + 3])
        return o

    def fuse(self, x, hw, ego):
        """one camera: x (B, T, N, D) projected cells + age code -> (B, N, D)"""
        B, T, N, D = x.shape
        if self.t1:
            if ego is not None:
                x = x + self.ego_mo(ego)[:, :, None, :]
            return self.temporal(x, *hw)
        return self.temporal(x.permute(0, 2, 1, 3).reshape(B * N, T, D))[:, 0].reshape(B, N, D)

    def decode(self, mem, pad, ego_v, ego_known, prev):
        e = self.ego_in(torch.stack([ego_v / 10.0 * ego_known, ego_known], -1).to(mem.dtype))
        q = self.query[None].expand(mem.shape[0], -1, -1) + e[:, None]
        if self.state:
            if prev is None:
                hp = torch.zeros_like(q); pf = torch.zeros(q.shape[0], 5, device=q.device, dtype=q.dtype)
            else:
                hp, pf = prev; hp = hp.to(q.dtype) * pf[:, 4:5, None].to(q.dtype); pf = pf.to(q.dtype)
            q = q + self.state_in(torch.cat([self.state_norm(hp), pf[:, None, :].expand(-1, q.shape[1], -1)], -1))
        h = self.dec(q, mem, tgt_mask=self.qmask, memory_key_padding_mask=pad)
        o = self.heads(h); o["_h"] = h
        if self.lane_sep:
            hl = self.lane_dec(self.lane_q[None].expand(mem.shape[0], -1, -1) + e[:, None], mem, memory_key_padding_mask=pad)
            o["lane"] = self.out_lane(hl[:, 0])
        if self.pl_sep:
            hp = self.pl_dec(self.pl_q[None].expand(mem.shape[0], -1, -1) + e[:, None], mem, memory_key_padding_mask=pad)
            o["pl"] = self.out_pl(hp[:, 0])
        if self.x_sep:
            hx = self.x_dec(self.x_q[None].expand(mem.shape[0], -1, -1) + e[:, None], mem, memory_key_padding_mask=pad)
            o["x"] = self.out_x(hx[:, 0])
        return o

    def forward(self, f, ego_v, ego_known, cam_ok=None, egomo=None, prev=None):
        """f (B, T, K, N, C) encoder cells for ages SP.AGES (newest first); ego_v (B,) m/s; ego_known (B,) 0/1; cam_ok (B, K) bool;
        egomo (B, len(EGO_OFFS), 3) relative ego poses (T1); prev = (h (B, nq, D), feats (B, 5) [gap/1 s, dx/10, dy/5, dyaw/0.3, known]) (T2)"""
        B, T, K, N, _ = f.shape
        x = self.proj(f) + self.age(age_enc(torch.tensor(SP.AGES, device=f.device)))[None, :, None, None, :].to(f.dtype)
        if self.t1:
            ego = None if egomo is None else egomo_feats(egomo, x.dtype)
            x = torch.stack([self.fuse(x[:, :, k], (14, 24), ego) for k in range(K)], 1)
        else:
            x = x.permute(0, 2, 3, 1, 4).reshape(B * K * N, T, -1)
            x = self.temporal(x)[:, 0].reshape(B, K, N, -1)
        x = x + self.cell[None] + self.cam[None]
        mem = self.mem_norm(x.reshape(B, K * N, -1))
        pad = None if cam_ok is None else (~cam_ok)[:, :, None].expand(B, K, N).reshape(B, K * N)
        return self.decode(mem, pad, ego_v, ego_known, prev)


class DecoderHi(Decoder):
    """G: cameras with different cell counts (HI_CAMS at 512x288 -> 18x32 cells, the others 14x24); per-camera cell embeddings,
    forward takes a list of per-camera features (B, T, N_k, C) in SP.CAMS order"""
    def __init__(self, D=192, heads=6, n_dec=3, drop=0.1, lane=False, t1=False, state=False, lane_sep=False, pl_sep=False, x_sep=False):
        super().__init__(D, heads, n_dec, drop, lane, t1, state, lane_sep, pl_sep, x_sep)
        del self.cell
        self.ncell = [SP.n_cells(c, True) for c in SP.CAMS]
        self.cells = nn.ParameterList([nn.Parameter(torch.randn(n, D) * 0.02) for n in self.ncell])

    def forward(self, fs, ego_v, ego_known, cam_ok=None, egomo=None, prev=None):
        B, T = fs[0].shape[:2]; a = self.age(age_enc(torch.tensor(SP.AGES, device=fs[0].device)))
        ego = None if (egomo is None or not self.t1) else egomo_feats(egomo, fs[0].dtype)
        toks = []
        for k, f in enumerate(fs):
            x = self.proj(f) + a[None, :, None, :].to(f.dtype); h, w = SP.cam_hw(SP.CAMS[k], True)
            toks.append(self.fuse(x, (h // 16, w // 16), ego) + self.cells[k][None] + self.cam[k][None])
        mem = self.mem_norm(torch.cat(toks, 1))
        pad = None if cam_ok is None else torch.cat([(~cam_ok[:, k])[:, None].expand(B, n) for k, n in enumerate(self.ncell)], 1)
        return self.decode(mem, pad, ego_v, ego_known, prev)


def make_decoder(args):
    """the decoder class a checkpoint was trained with (v1 = Decoder; G --hires = DecoderHi; --lane adds the lane-line query;
    --t1 neighbour / ego-motion temporal fusion; --state the previous decision's state; --lane-sep the v1 decoder untouched + its own
    lane query / 2-layer lane decoder (L0, D386))"""
    lane, sep, pl, xs = bool(args.get("lane")), bool(args.get("lane_sep")), bool(args.get("pl_sep")), bool(args.get("x_sep"))
    if lane or sep:
        SP.enable_lane()
    if pl:
        SP.enable_pl()
    if xs:
        SP.enable_x()
    return (DecoderHi if args.get("hires") else Decoder)(args["D"], 6, args["n_dec"], lane=lane, t1=bool(args.get("t1")), state=bool(args.get("state")),
                                                         lane_sep=sep, pl_sep=pl, x_sep=xs)


def normalize(x_uint8):
    """(n, 224, 392, 3) uint8 -> (n, 3, 224, 392) float normalised"""
    x = x_uint8.permute(0, 3, 1, 2).float() / 255.0
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def flat_outputs(o):
    """decoder output dict -> (B, len(SP.TARGETS), 2) [mean-or-logit, log_b (nan for bce)] in SP.TARGETS order"""
    cols = []
    for gi, (g, fields) in enumerate(SP.GROUPS):
        if g not in SP.SLOTS and g not in o:                  # v1 checkpoint with the lane outputs switched on elsewhere
            continue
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
            if name in ("x_F0_close", "x_R0_close"):          # v1.5: closing rows weighted (the guard's TTC needs them)
                rw = 1.0 + SP.X_CLOSE_W * (y[m].float() > 0.5).float(); rw = rw / rw.mean()
                l = (rw * ((z - mu).abs() / lb.exp() + lb)).mean() + L1_MEAN * (rw * (z - mu).abs()).mean()
            else:
                l = ((z - mu).abs() / lb.exp() + lb).mean() + L1_MEAN * (z - mu).abs().mean()
        w = SP.LW.get(name, 1.0); tot = tot + w * l; per[name] = l.detach()
    return tot, per
