"""Time-aware rear / front / side heads inside the value-function driver (temporal_heads3.py models, D349). Camera JPEGs (rear_left / rear_right / front_wide / cross_left / cross_right) are kept as
bytes when they arrive (last 3 s per camera); at a fresh plan the frames at the heads' ages before the newest frame are decoded on CPU
threads while the VLM writes the CoC (start(), called from prepare_forced_coc), then encoded by a frozen fp16 ResNet18 on the GPU in
chunks of 16 (autocast off; fp16 as the training features, its own 22 MB copy so the fp32 rear vector stays as trained) and passed
through each group's head (outputs()). Preprocessing is the
training pipeline's, byte for byte: PIL draft decode at 1/2, resize to 512 x 288 (bilinear), JPEG q88 round trip (frames_dataset.py),
resize to 392 x 224 (bilinear, temporal_heads3.py). A group whose frames are not all there (the first 2.4 s of a drive) gives zeros and
its missing flag, as the value function saw in training. Per group: 7 outputs + the flag -> 32 inputs, appended after the others.
Early-fusion groups (temporal_heads4.py, .pt kind "early_fusion": the frames stacked channel-wise into a fine-tuned ResNet18 + the same
spatial head) take the same decoded frames, run in bf16 autocast as their out-of-fold outputs were made.
10-25 01:3x (D355): frozen-feature groups may use ConvNeXt-Tiny (checkpoint enc "convnext_t", stage3 /16 or
stage4); each (encoder, layer) trunk is built once in fp16 and shared by the groups that use it. DINOv3 ConvNeXt-T (D356 winner, 03:4x;
the DINOv3 License applies): code from JM_VF_DINOV3_REPO (/app/jm_sft/dinov3_repo), weights loaded directly (no hub cache), fp32 weights
under bf16 autocast exactly as temporal_heads3.encode made the training features."""
from __future__ import annotations
import io
import math
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

GROUPS = ("rear", "front", "side_left", "side_right"); NH = 7
CAMS = {"rear": ("camera_rear_left_70fov", "camera_rear_right_70fov"), "front": ("camera_front_wide_120fov",),
        "side_left": ("camera_cross_left_120fov",), "side_right": ("camera_cross_right_120fov",)}
ALL_CAMS = tuple(sorted({c for v in CAMS.values() for c in v}))
KEEP_US = 3_000_000
BUF: dict = {}          # session -> camera -> {frame_end_us: jpeg bytes}
LOCK = threading.Lock()


def keep(sid: str, cam: str, t_us: int, data: bytes) -> None:
    if cam not in ALL_CAMS:
        return
    with LOCK:
        b = BUF.setdefault(sid, {}).setdefault(cam, {})
        b[int(t_us)] = data
        for t in [t for t in b if t < int(t_us) - KEEP_US]:
            del b[t]


def preprocess(data: bytes) -> np.ndarray:
    """(224, 392, 3) uint8 exactly as frames_dataset.py (store) + temporal_heads3.py (load)"""
    from PIL import Image
    im = Image.open(io.BytesIO(data)); im.draft("RGB", (im.size[0] // 2, im.size[1] // 2))
    im = im.convert("RGB").resize((512, 288), Image.BILINEAR)
    f = io.BytesIO(); im.save(f, format="JPEG", quality=88); f.seek(0)
    return np.asarray(Image.open(f).convert("RGB").resize((392, 224), Image.BILINEAR))


def _age_enc(torch, a, d=16):
    f = torch.exp(torch.arange(0, d, 2, device=a.device).float() * (-math.log(50.0) / d)); x = a[..., None] * f
    return torch.cat([torch.sin(x), torch.cos(x)], -1)


def _efnet(torch, torchvision, ncam, K, nout):
    """temporal_heads4.EFNet (weights come from the checkpoint)"""
    class EFNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            r = torchvision.models.resnet18()
            self.trunk = torch.nn.Sequential(torch.nn.Conv2d(3 * K, 64, 7, 2, 3, bias=False), r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
            self.head = _sthead(torch, ncam, nout); self.ncam, self.K = ncam, K
            self.register_buffer("mean", torch.zeros(1, 3 * K, 1, 1)); self.register_buffer("std", torch.ones(1, 3 * K, 1, 1))

        def forward(self, x):            # (b, C, K, 3, H, W) uint8, newest frame first
            b = x.shape[0]
            x = x.reshape(b * self.ncam, self.K * 3, x.shape[-2], x.shape[-1]).float() / 255.0
            f = self.trunk((x - self.mean) / self.std).flatten(2).transpose(1, 2).reshape(b, self.ncam, 1, 91, 512)
            return self.head(f, torch.zeros(1, device=x.device))
    return EFNet()


def _sthead(torch, ncam, nout, d=64, ncell=91, nch=512):
    class STHead(torch.nn.Module):      # temporal_heads3.STHead
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(nch, d); self.age = torch.nn.Linear(16, d); self.cell = torch.nn.Parameter(torch.zeros(1, ncam * ncell, d))
            self.tt = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(d, 4, 2 * d, 0.1, batch_first=True), 1)
            self.st = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(d, 4, 2 * d, 0.1, batch_first=True), 2)
            self.cls = torch.nn.Parameter(torch.zeros(1, 1, d)); self.out = torch.nn.Linear(d, nout); self.frame_gap = torch.nn.Linear(d, 1)

        def forward(self, f, ages):
            b, C, T, N, _ = f.shape
            z = self.proj(f.float()) + self.age(_age_enc(torch, ages))[None, None, :, None, :]
            z = z.permute(0, 1, 3, 2, 4).reshape(b * C * N, T, -1)
            z = self.tt(z)
            zc = z[:, 0].reshape(b, C * N, -1) + self.cell
            zc = self.st(torch.cat([self.cls.expand(b, 1, -1), zc], 1))
            return self.out(zc[:, 0])
    return STHead()


class TemporalHeads:
    def __init__(self, files: dict, weights: str, device, cnx_weights: str = "/app/jm_sft/convnext_tiny-983f1562.pth",
                 dino_weights: str = "/app/jm_sft/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth"):
        """files: group -> temporal_heads3 / 4 *_final.pt; weights: resnet18-f37072fd.pth; cnx_weights: convnext_tiny-983f1562.pth"""
        import torch, torchvision
        self.torch, self.device, self.heads = torch, device, {}
        for g, f in files.items():
            ck = torch.load(f, map_location="cpu")
            if ck.get("kind") == "early_fusion":
                m = _efnet(torch, torchvision, len(ck["cams"]), len(ck["ages"]), ck["nout"]); m.load_state_dict(ck["state"]); m.eval().to(device)
                self.heads[g] = (m, tuple(ck["cams"]), [float(a) for a in ck["ages"]], "ef")
                continue
            m = _sthead(torch, len(ck["cams"]), ck["nout"], ncell=ck["ncell"], nch=ck["nch"]); m.load_state_dict(ck["state"]); m.eval().to(device)
            self.heads[g] = (m, tuple(ck["cams"]), [float(a) for a in ck["ages"]], (ck.get("enc", "resnet18"), int(ck["layer"])))
        self.info = {g: (len(v[2]), v[3]) for g, v in self.heads.items()}     # group -> (number of frames, layer or "ef") for the model check
        self.dt = torch.float16 if str(device).startswith("cuda") else torch.float32       # CPU (tests): fp32, as temporal_heads3 on CPU
        self.trunks = {}            # (encoder, layer) -> frozen trunk, only those a loaded group uses (VRAM, review 00:5x)
        for key in sorted({v[3] for v in self.heads.values() if v[3] != "ef"}):
            enc, layer = key
            if enc == "dinov3_cnx_t":
                import os as _os, sys as _sys
                _sys.path.insert(0, _os.environ.get("JM_VF_DINOV3_REPO", "/app/jm_sft/dinov3_repo"))
                from dinov3.hub.backbones import dinov3_convnext_tiny
                d = dinov3_convnext_tiny(pretrained=False); d.load_state_dict(torch.load(dino_weights, map_location="cpu"), strict=True)

                class _DinoCnx(torch.nn.Module):          # temporal_heads3.DinoCnx
                    def __init__(self, m, upto):
                        super().__init__(); self.m, self.upto = m, upto

                    def forward(self, x):
                        for i in range(self.upto):
                            x = self.m.stages[i](self.m.downsample_layers[i](x))
                        return x
                self.trunks[key] = _DinoCnx(d, 3 if layer == 3 else 4).eval().to(device)      # fp32 weights, bf16 autocast at run time
                continue
            if enc == "convnext_t":
                c = torchvision.models.convnext_tiny(); c.load_state_dict(torch.load(cnx_weights, map_location="cpu")); net = c.features[:6 if layer == 3 else 8]
            else:
                r = torchvision.models.resnet18(); r.load_state_dict(torch.load(weights, map_location="cpu"))
                net = torch.nn.Sequential(*[r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4][:8 if layer == 4 else 7])
            self.trunks[key] = net.eval().to(device).to(self.dt)
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.pool = ThreadPoolExecutor(8); self.pending: dict = {}
        self.extra: dict = {}       # session -> {group: outputs} of loaded heads outside GROUPS (10-25: front_depart, the speed layer's)

    def _plan(self, sid: str):
        with LOCK:
            buf = {c: dict(v) for c, v in BUF.get(sid, {}).items()}
        newest = max((max(v) for v in buf.values() if v), default=None)
        need = {}
        if newest is None:
            return need, buf
        for g, (_, cams, ages, _) in self.heads.items():
            keys = []
            for c in cams:
                for a in ages:
                    t = newest - int(round(a * 1e6)); ts = buf.get(c, {})
                    hit = t if t in ts else next((x for x in ts if abs(x - t) <= 20_000), None)
                    keys.append((c, hit))
            need[g] = keys
        return need, buf

    def start(self, sid: str) -> None:
        """decode the frames the heads will need, on CPU threads (call when the fresh plan starts)"""
        need, buf = self._plan(sid); jobs = {}
        for keys in need.values():
            for c, t in keys:
                if t is not None and (c, t) not in jobs:
                    jobs[(c, t)] = self.pool.submit(preprocess, buf[c][t])
        self.pending[sid] = (need, jobs)

    def outputs(self, sid: str):
        """-> (32,) float array (7 outputs + missing flag per group), per-group missing flags, encode ms"""
        import time
        torch = self.torch; t0 = time.perf_counter()
        if sid not in self.pending:
            self.start(sid)
        need, jobs = self.pending.pop(sid)
        H = np.zeros(len(GROUPS) * (NH + 1), np.float32); missing = {}
        layers = {g: self.heads[g][3] for g in need}
        imgs = {k: f.result() for k, f in jobs.items()}
        feats = {}
        for L in sorted({v for v in layers.values() if v != "ef"}):      # L = (encoder, layer)
            ks = sorted({k for g, keys in need.items() if layers[g] == L and all(t is not None for _, t in keys) for k in keys})
            net = self.trunks[L]
            dino = L[0].startswith("dinov3")
            for b in range(0, len(ks), 4):              # chunks of 4 (VRAM margin), NCHW contiguous as temporal_heads3.encode
                x = torch.from_numpy(np.stack([imgs[k].transpose(2, 0, 1) for k in ks[b:b + 4]])).float() / 255.0
                x = ((x - self.mean) / self.std).to(self.device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dino and x.device.type == "cuda"), torch.inference_mode():
                    f = net(x if dino else x.to(self.dt)).flatten(2).transpose(1, 2).half()     # (n, cells, channels), fp16 as temporal_heads3.encode
                for i, k in enumerate(ks[b:b + 4]):
                    feats[(L, k)] = f[i]
        for gi, g in enumerate(GROUPS):
            o = gi * (NH + 1)
            if g not in need or any(t is None for _, t in need[g]):
                H[o + NH] = 1.0; missing[g] = True; continue
            m, cams, ages, L = self.heads[g]; T = len(ages)
            if L == "ef":                 # early fusion: the decoded frames themselves, (1, C, K, 3, H, W) uint8
                x = torch.from_numpy(np.stack([imgs[k].transpose(2, 0, 1) for k in need[g]])).reshape(1, len(cams), T, 3, 224, 392).to(self.device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda")), torch.inference_mode():
                    H[o:o + NH] = m(x).float().cpu().numpy()[0, :NH]
                missing[g] = False; continue
            f = torch.stack([feats[(L, k)] for k in need[g]]).reshape(1, len(cams), T, *feats[(L, need[g][0])].shape)
            with torch.autocast(device_type=f.device.type, enabled=False), torch.inference_mode():
                H[o:o + NH] = m(f, torch.tensor(ages, device=self.device)).float().cpu().numpy()[0, :NH]
            missing[g] = False
        ext = {}                      # 10-25 20:4x: extra frozen-feature heads (e.g. front_depart on the front frames: no extra encoding)
        for g, (m, cams, ages, L) in self.heads.items():
            if g in GROUPS or L == "ef" or g not in need or any(t is None for _, t in need[g]):
                continue
            f = torch.stack([feats[(L, k)] for k in need[g]]).reshape(1, len(cams), len(ages), *feats[(L, need[g][0])].shape)
            with torch.autocast(device_type=f.device.type, enabled=False), torch.inference_mode():
                ext[g] = m(f, torch.tensor(ages, device=self.device)).float().cpu().numpy()[0]
        self.extra[sid] = ext
        return H, missing, 1000.0 * (time.perf_counter() - t0)
