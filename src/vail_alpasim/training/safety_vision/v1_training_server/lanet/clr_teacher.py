#!/usr/bin/env python3
"""CLRerNet (Apache-2.0, hirotomusiker/CLRerNet; CULane DLA34 EMA checkpoint, F1 81.43) re-implemented here from its model files
(DLA34 backbone, CLRerNetFPN, CLRerHead with ROIGather and 3 refine stages, LaneATT-style lane NMS); no repo code is imported, the
checkpoint is read with weights_only=True and loaded strictly. Input = the 1640x590 virtual view of ufld_teacher.Rect (CULane-shaped):
rows 270:590 cropped, resized to 800x320, BGR / 255 (the repo's test pipeline). Output lanes as (n, 2) pixel arrays in the 1640x590 view.
    python -I clr_teacher.py --weights clrernet_culane_dla34_ema.pth --out DIR [--n 24 --seed 0]   (sheet like ufld_teacher.py)"""
import argparse, json, math, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

IMG_W, IMG_H, CUT, ORI_W, ORI_H = 800, 320, 270, 1640, 590
N_OFF, N_STRIPS, N_PRIORS, N_SAMPLE, CH = 72, 71, 192, 36, 64
CONF, NMS_THR, NMS_TOPK = 0.43, 50.0, 4      # EMA config: conf_threshold 0.43, nms_thres 50 px, top 4


# ---- DLA34 (levels 1,1,1,2,2,1; channels 16..512; BasicBlock; outputs levels 2-5)
class Basic(nn.Module):
    def __init__(self, i, o, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(i, o, 3, stride, 1, bias=False); self.bn1 = nn.BatchNorm2d(o)
        self.conv2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); self.bn2 = nn.BatchNorm2d(o)

    def forward(self, x, residual=None):
        r = x if residual is None else residual
        return F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x))))) + r)


class Root(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.conv = nn.Conv2d(i, o, 1, 1, 0, bias=False); self.bn = nn.BatchNorm2d(o)

    def forward(self, *x):
        return F.relu(self.bn(self.conv(torch.cat(x, 1))))


class Tree(nn.Module):
    def __init__(self, levels, i, o, stride=1, level_root=False, root_dim=0):
        super().__init__()
        if root_dim == 0:
            root_dim = 2 * o
        if level_root:
            root_dim += i
        if levels == 1:
            self.tree1, self.tree2 = Basic(i, o, stride), Basic(o, o, 1)
            self.root = Root(root_dim, o)
        else:
            self.tree1 = Tree(levels - 1, i, o, stride, root_dim=0)
            self.tree2 = Tree(levels - 1, o, o, root_dim=root_dim + o)
        self.level_root, self.levels = level_root, levels
        self.downsample = nn.MaxPool2d(stride, stride) if stride > 1 else None
        self.project = nn.Sequential(nn.Conv2d(i, o, 1, 1, bias=False), nn.BatchNorm2d(o)) if levels == 1 and i != o else None

    def forward(self, x, residual=None, children=None):
        children = [] if children is None else children
        bottom = self.downsample(x) if self.downsample is not None else x
        residual = self.project(bottom) if self.project is not None else bottom
        if self.level_root:
            children.append(bottom)
        x1 = self.tree1(x, residual)
        if self.levels == 1:
            return self.root(self.tree2(x1), x1, *children)
        children.append(x1)
        return self.tree2(x1, children=children)


class DLA34(nn.Module):
    def __init__(self, ch=(16, 32, 64, 128, 256, 512)):
        super().__init__()
        self.base_layer = nn.Sequential(nn.Conv2d(3, ch[0], 7, 1, 3, bias=False), nn.BatchNorm2d(ch[0]), nn.ReLU(inplace=True))
        self.level0 = nn.Sequential(nn.Conv2d(ch[0], ch[0], 3, 1, 1, bias=False), nn.BatchNorm2d(ch[0]), nn.ReLU(inplace=True))
        self.level1 = nn.Sequential(nn.Conv2d(ch[0], ch[1], 3, 2, 1, bias=False), nn.BatchNorm2d(ch[1]), nn.ReLU(inplace=True))
        self.level2 = Tree(1, ch[1], ch[2], 2, level_root=False)
        self.level3 = Tree(2, ch[2], ch[3], 2, level_root=True)
        self.level4 = Tree(2, ch[3], ch[4], 2, level_root=True)
        self.level5 = Tree(1, ch[4], ch[5], 2, level_root=True)

    def forward(self, x):
        y = []; x = self.base_layer(x)
        for i in range(6):
            x = getattr(self, f"level{i}")(x)
            if i >= 2:
                y.append(x)
        return y


class ConvM(nn.Module):
    """mmcv ConvModule: conv (bias only without norm) -> BN -> ReLU (or a bare conv)"""
    def __init__(self, i, o, k, pad=0, norm=True):
        super().__init__()
        self.conv = nn.Conv2d(i, o, k, 1, pad, bias=not norm); self.norm = norm
        if norm:
            self.bn = nn.BatchNorm2d(o)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x))) if self.norm else self.conv(x)


class FPN(nn.Module):
    def __init__(self, ins=(128, 256, 512), out=CH):
        super().__init__()
        self.lateral_convs = nn.ModuleList([ConvM(c, out, 1, norm=False) for c in ins])
        self.fpn_convs = nn.ModuleList([ConvM(out, out, 3, 1, norm=False) for _ in ins])

    def forward(self, xs):
        xs = xs[-3:]; lat = [l(x) for l, x in zip(self.lateral_convs, xs)]
        for i in range(len(lat) - 1, 0, -1):
            lat[i - 1] = lat[i - 1] + F.interpolate(lat[i], size=lat[i - 1].shape[2:], mode="nearest")
        return [f(l) for f, l in zip(self.fpn_convs, lat)]


class AnchorAttn(nn.Module):
    def __init__(self, nq=N_PRIORS, dim=CH):
        super().__init__()
        self.dim = dim; self.f_key = ConvM(dim, dim, 1)
        self.f_query = nn.Sequential(nn.Conv1d(nq, nq, 1, groups=nq), nn.ReLU())
        self.f_value = nn.Conv2d(dim, dim, 1); self.W = nn.Conv1d(nq, nq, 1, groups=nq)

    def forward(self, roi, fmap):
        q = self.f_query(roi); k = F.interpolate(self.f_key(fmap), (10, 25)).flatten(2)
        v = F.interpolate(self.f_value(fmap), (10, 25)).flatten(2).permute(0, 2, 1)
        return self.W(torch.softmax(q @ k * self.dim ** -0.5, -1) @ v)


class ROIGather(nn.Module):
    def __init__(self, c=CH, mid=48, layers=3):
        super().__init__()
        self.attention = AnchorAttn()
        self.convs = nn.ModuleList([ConvM(c, mid, (9, 1), (4, 0)) for _ in range(layers)])
        self.catconv = nn.ModuleList([ConvM(mid * (i + 1), c, (9, 1), (4, 0)) for i in range(layers)])
        self.fc = nn.Linear(N_SAMPLE * c, CH); self.fc_norm = nn.LayerNorm(CH)

    def forward(self, rois, fmaps, li):
        B = fmaps[li].shape[0]
        r = self.catconv[li](torch.cat([self.convs[i](f) for i, f in enumerate(rois)], 1)).contiguous().view(B * N_PRIORS, -1)
        r = F.relu(self.fc_norm(self.fc(r))).view(B, N_PRIORS, -1)
        return r + self.attention(r, fmaps[li])


class PriorEmb(nn.Module):
    def __init__(self):
        super().__init__()
        self.prior_embeddings = nn.Embedding(N_PRIORS, 3)


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor_generator = PriorEmb()
        si = (torch.linspace(0, 1, N_SAMPLE) * N_STRIPS).long()
        self.register_buffer("sample_x_indices", si); self.register_buffer("prior_feat_ys", torch.flip(si.float() / N_STRIPS, [-1]))
        self.register_buffer("prior_ys", torch.linspace(1, 0, N_OFF))
        self.reg_modules = nn.ModuleList([nn.Linear(CH, CH), nn.ReLU(), nn.Linear(CH, CH), nn.ReLU()])
        self.cls_modules = nn.ModuleList([nn.Linear(CH, CH), nn.ReLU(), nn.Linear(CH, CH), nn.ReLU()])
        self.reg_layers = nn.Linear(CH, N_OFF + 4); self.cls_layers = nn.Linear(CH, 2); self.attention = ROIGather()

    def anchors(self, p):
        x0 = p[:, 1:2] * (IMG_W - 1); y0 = p[:, 0:1]; tan = torch.tan(p[:, 2:3] * math.pi + 1e-5)
        xs = (x0 - (self.prior_ys[None] - y0) * IMG_H / tan) / (IMG_W - 1)
        return xs, xs[:, self.sample_x_indices]

    def pool(self, f, pxs):
        B = f.shape[0]; px = pxs.view(B, N_PRIORS, -1, 1)
        py = self.prior_feat_ys.repeat(B * N_PRIORS).view(B, N_PRIORS, -1, 1)
        g = F.grid_sample(f, torch.cat([px * 2 - 1, py * 2 - 1], -1), align_corners=True).permute(0, 2, 1, 3)
        return g.reshape(B * N_PRIORS, CH, N_SAMPLE, 1)

    def forward(self, feats):
        B = feats[0].shape[0]; pyr = list(feats[-3:])[::-1]
        W = self.anchor_generator.prior_embeddings.weight; _, sx = self.anchors(W)
        ap = W.clone().repeat(B, 1, 1); pri = sx.repeat(B, 1, 1); pooled = []
        for st in range(3):
            pooled.append(self.pool(pyr[st], pri))
            fc = self.attention(pooled, pyr, st).view(N_PRIORS, B, -1).reshape(B * N_PRIORS, CH)   # same (odd) reshape as the repo
            c, r = fc.clone(), fc.clone()
            for m in self.cls_modules:
                c = m(c)
            for m in self.reg_modules:
                r = m(r)
            logits = self.cls_layers(c).reshape(B, -1, 2); reg = self.reg_layers(r).reshape(B, -1, N_OFF + 4)
            ap = ap + reg[:, :, :3]; ux, _ = self.anchors(ap.view(-1, 3)); ux = ux.view(B, N_PRIORS, -1)
            out = dict(cls_logits=logits, anchor_params=ap, lengths=reg[:, :, 3:4], xs=ux + reg[..., 4:])
            if st < 2:
                ap = ap.detach().clone(); pri = ux.detach().clone()[..., self.sample_x_indices]
        return out


class CLRerNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module(); self.backbone.model = DLA34(); self.neck = FPN(); self.bbox_head = Head()

    def forward(self, x):
        return self.bbox_head(self.neck(self.backbone.model(x)))


def load_clr(path):
    sd = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    net = CLRerNet(); net.load_state_dict(sd, strict=True)
    return net.eval()


def lane_nms(boxes, scores, thr=NMS_THR, top_k=NMS_TOPK):
    """LaneATT NMS: boxes (N, 5 + 72) = [2 logits, start (1 - y0), x0, length in strips, xs in px]; suppress j if the mean |dx| over the
    rows both lanes cover is < thr"""
    order = np.argsort(-scores, kind="stable"); removed = np.zeros(len(order), bool); keep = []
    for ii, i in enumerate(order):
        if removed[ii]:
            continue
        keep.append(i)
        if len(keep) == top_k:
            break
        a = boxes[i]; sa = int(a[2] * N_STRIPS + 0.5); ea = int(sa + a[4] - 1 + 0.5 - ((a[4] - 1) < 0))
        for jj in range(ii + 1, len(order)):
            if removed[jj]:
                continue
            b = boxes[order[jj]]; sb = int(b[2] * N_STRIPS + 0.5); eb = int(sb + b[4] - 1 + 0.5 - ((b[4] - 1) < 0))
            s, e = max(sa, sb), min(ea, eb, N_OFF - 1)
            if e >= s and np.abs(a[5 + s:6 + e] - b[5 + s:6 + e]).sum() < thr * (e - s + 1):
                removed[jj] = True
    return keep


def decode(o, b=0):
    sc = torch.softmax(o["cls_logits"][b], -1)[:, 1].numpy(); k = sc >= CONF
    if not k.any():
        return [], []
    xs, ln, ap, lg = o["xs"][b][k].numpy(), o["lengths"][b][k].numpy(), o["anchor_params"][b][k].numpy(), o["cls_logits"][b][k].numpy()
    nb = np.concatenate([lg, 1 - ap[:, :1], ap[:, 1:2], ln * N_STRIPS, xs * (IMG_W - 1)], 1)
    keep = lane_nms(nb, sc[k]); prior_ys = np.linspace(1, 0, N_OFF); lanes, scores = [], []
    for i in keep:
        start = min(max(0, int(round((1 - ap[i, 0]) * N_STRIPS))), N_STRIPS)
        L = int(round(float(np.round(ln[i, 0] * N_STRIPS)))); end = min(start + L - 1, N_OFF - 1)
        e = (xs[i, :start] >= 0) & (xs[i, :start] <= 1); start -= int(np.cumprod(e[::-1]).sum())
        lx, ly = xs[i, start:end + 1][::-1], prior_ys[start:end + 1][::-1]
        ly = (ly * (ORI_H - CUT) + CUT) / ORI_H
        if len(lx) <= 1:
            continue
        v = (lx >= 0) & (lx < 1)
        lanes.append(np.stack([lx[v] * ORI_W, ly[v] * ORI_H], 1)); scores.append(float(sc[k][i]))
    return lanes, scores


def prep(img_bgr):
    x = cv2.resize(img_bgr[CUT:ORI_H], (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    return torch.from_numpy(x.transpose(2, 0, 1).copy())[None]


def run_clr(net, img_bgr, with_scores=False):
    assert img_bgr.shape[:2] == (ORI_H, ORI_W), img_bgr.shape
    with torch.no_grad():
        o = net(prep(img_bgr).to(next(net.parameters()).device))
    o = {k: v.float().cpu() for k, v in o.items()}; lanes, sc = decode(o)
    return (lanes, sc) if with_scores else lanes


def main():
    import pandas as pd
    from ufld_teacher import Rect
    ap = argparse.ArgumentParser(); ap.add_argument("--weights", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=24); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    root = "<SFT_ROOT>/vf_frames/dg6"; fr = pd.read_parquet(f"{root}/frames.parquet")
    fr = fr[fr.cam == "camera_front_wide_120fov"]; rng = np.random.default_rng(a.seed)
    ses = rng.choice(fr.session.unique(), a.n, replace=False); net = load_clr(a.weights); torch.set_num_threads(12)
    tiles, dts = [], []; pal = [(255, 0, 255), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
    for s in ses:
        g = fr[fr.session == s]; r = g.iloc[rng.integers(len(g))]
        cam = [c for c in json.load(open(f"{root}/calib/{s}.json"))["available_cameras"] if c["logical_id"] == r.cam][0]
        img = cv2.imread(f"{root}/{r.file}"); v = Rect(cam, img.shape[1], img.shape[0]).warp(img)
        t0 = time.perf_counter(); lanes, sc = run_clr(net, v, True); dts.append(time.perf_counter() - t0)
        vis = v.copy()
        for i, p in enumerate(lanes):
            for x, y in p:
                cv2.circle(vis, (int(x), int(y)), 4, pal[i % 4], -1)
        cv2.putText(vis, f"{s[:8]} lanes {len(lanes)} conf {' '.join(f'{c:.2f}' for c in sc)}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        tiles.append(cv2.resize(vis, (820, 295)))
    for k in range(0, len(tiles), 12):
        t = tiles[k:k + 12] + [np.zeros_like(tiles[0])] * (12 - len(tiles[k:k + 12]))
        cv2.imwrite(f"{a.out}/sheet{k // 12}.jpg", np.vstack([np.hstack(t[j:j + 3]) for j in range(0, 12, 3)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{len(ses)} frames; CPU time per frame median {np.median(dts[1:]) * 1000:.0f} ms")


if __name__ == "__main__":
    main()


class ClrBatch:
    """lane_pseudo.py interface: (B, 590, 1640, 3) uint8 BGR views on the GPU -> per image (lanes, scores); prep as prep() on the GPU"""
    def __init__(self, weights, dev):
        self.net = load_clr(weights).to(dev); self.dev = dev

    @torch.no_grad()
    def __call__(self, v):
        x = v[:, CUT:ORI_H].permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(IMG_H, IMG_W), mode="bilinear", align_corners=False)
        o = {k: t.float().cpu() for k, t in self.net(x).items()}
        return [decode(o, b) for b in range(len(v))]
