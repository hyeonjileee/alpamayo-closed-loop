"""E6 road-edge branch at run time (10-28, EDGE_ACCURACY.md; trained by <SFT_ROOT>/analysis/perc/vm_v15/edge_deep.py, checkpoint deep.pt).
The runtime parts of edge_deep.py only (mid, Branch, install_runtime -> DeepVM), without its training imports: the v1.5 module (base
checkpoint vm_v1.5.pt = frozen v1.4 + x query) runs as before; its encoder also hands the stage-3 block-7 output to the branch (own copies of
blocks 8-9, of the camera memory front-end and of the x query), whose two outputs replace x_road_left / x_road_right. Every other output is
the v1.5 module's (checked bit-identical on 414 oc9 frames, E6_deep/table_oc9.parquet vs vm_v15/oc9/table_oc.parquet).
10-28 23:4x fix (EDGE_E6_FIX.md): the driver calls predict() from a thread pool (run_in_executor), so the two sessions of a chunk run vision
at the same time. The block-7 buffer was one list on the shared encoder, so concurrent calls appended to / cleared each other's buffer
(e6n27: 12 of 1,229 calls failed with 56 / 112 / 280 / 560 / 616 / 672 tokens instead of 336 = 5..60 frames instead of 30, once an empty
list, and a call that happened to see 30 mixed frames could get road outputs from the other session's frames). The buffer is now per
thread; a buffer that is not exactly cameras x ages, or any other error inside the branch, only makes the two road outputs NaN (the edge
rules then see "no output") and logs vm_edge_error. The base v1.5 outputs, and so ESCAPE, never depend on the branch.
    vm = DeepVM("/app/jm_sft/vm/vm_e6_deep.pt", repo, weights, base="/app/jm_sft/vm/vm_v1.5.pt")"""
import copy
import json
import threading
import numpy as np
import torch
import torch.nn as nn
import vm_rt
import vm_spec as SP
from vm_model import age_enc

SPLIT_AT = 7          # stage-3 blocks [0, 7) shared, [7, 9) copied into the branch


def mid(enc, x):
    """normalised frames (n, 3, h, w) -> stage-3 block-7 output (as the deployed encoder up to there)"""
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

    def feats(self, xm):
        return self.blocks(xm).flatten(2).transpose(1, 2)

    def forward(self, f, ev, known, cam_ok=None):
        B, T, K, N, _ = f.shape
        x = self.proj(f) + self.age(age_enc(torch.tensor(SP.AGES, device=f.device)))[None, :, None, None, :].to(f.dtype)
        x = x.permute(0, 2, 3, 1, 4).reshape(B * K * N, T, -1); x = self.temporal(x)[:, 0].reshape(B, K, N, -1)
        x = x + self.cell[None] + self.cam[None]; mem = self.mem_norm(x.reshape(B, K * N, -1))
        pad = None if cam_ok is None else (~cam_ok)[:, :, None].expand(B, K, N).reshape(B, K * N)
        e = self.ego_in(torch.stack([ev / 10.0 * known, known], -1).to(mem.dtype))
        h = self.x_dec(self.x_q[None].expand(B, -1, -1) + e[:, None], mem, memory_key_padding_mask=pad)
        return self.out_x(h[:, 0])


class BranchEnc(nn.Module):
    def __init__(self, enc, br):
        super().__init__(); self.enc, self.br = enc, br; self._tl = threading.local()    # block-7 buffer per calling thread

    def forward(self, x):
        xm = mid(self.enc, x); y = xm
        for b in list(self.enc.stages[2])[SPLIT_AT:]:
            y = b(y)
        buf = getattr(self._tl, "buf", None)
        if buf is not None:
            buf.append(self.br.feats(xm))
        return y.flatten(2).transpose(1, 2)


_base_run = vm_rt._run


class DeepVM(vm_rt.VisionModule):
    def __init__(self, ckpt, dinov3_repo, dinov3_weights, device="cuda", chunk=5, base=None):
        dk = torch.load(ckpt, map_location="cpu", weights_only=False)
        super().__init__(base or dk["base"], dinov3_repo, dinov3_weights, device, chunk)
        if self.hires:
            raise SystemExit("vm_edge_rt: the E6 branch needs a non-hires base")
        SP.enable_x(); self.br = Branch(self.enc, self.dec).to(self.dev).eval(); self.br.load_state_dict(dk["branch"])
        for p in self.br.parameters():
            p.requires_grad = False
        self.enc = BranchEnc(self.enc, self.br).eval()

    def _run(self, by_cam, ego_speed, cam_ok, sid=None, now=None):
        tl = self.enc._tl; tl.buf = []
        try:
            P, t2 = _base_run(self, by_cam, ego_speed, cam_ok, sid, now); buf = tl.buf
        finally:
            tl.buf = None
        nm = {n: j for j, n in enumerate(SP.NAMES)}; P = P.copy()
        try:
            n_fr = sum(int(b.shape[0]) for b in buf)
            if n_fr != len(SP.CAMS) * len(SP.AGES):
                raise RuntimeError(f"E6 branch buffer has {n_fr} frames, expected {len(SP.CAMS) * len(SP.AGES)}")
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.dev.type == "cuda"):
                fb = torch.cat(buf).reshape(len(SP.CAMS), len(SP.AGES), -1, 384).permute(1, 0, 2, 3)[None]
                ev = torch.tensor([0.0 if ego_speed is None else float(ego_speed)], device=self.dev); kn = torch.tensor([0.0 if ego_speed is None else 1.0], device=self.dev)
                raw = self.br(fb, ev, kn, torch.tensor([cam_ok], device=self.dev)).float()[0].cpu().numpy()
            for name, oi in (("x_road_left", 0), ("x_road_right", 2)):
                P[nm[name], 0], P[nm[name], 1] = raw[oi], raw[oi + 1]
        except Exception as e:                       # the branch only ever drops its own two outputs
            for name in ("x_road_left", "x_road_right"):
                P[nm[name], :] = np.nan
            print(json.dumps({"event": "vm_edge_error", "sid": None if sid is None else str(sid), "error": repr(e)[:300]}), flush=True)
        return P, t2
