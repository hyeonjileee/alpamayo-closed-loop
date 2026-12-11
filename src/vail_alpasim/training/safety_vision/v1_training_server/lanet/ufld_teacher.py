#!/usr/bin/env python3
"""Lane teacher feasibility (D380 follow-up).
UFLDv2 CULane ResNet18 (MIT, cfzd/Ultra-Fast-Lane-Detection-v2) re-implemented here from its model files (no repo code is imported); the
checkpoint is read with weights_only=True. The f-theta front_wide image is rectified to a level virtual pinhole view shaped like CULane
(1640x590, horizon at HOR * H), the net runs on CPU, and lane points are drawn for a visual check; points are also projected to the flat
ground in rig coordinates (x forward, y left) so later pseudo-labels can be lateral offsets at fixed distances.
    python -I ufld_teacher.py --weights culane_res18.pth --out DIR [--n 40] [--src stored|raw]"""
import argparse, json, os, sys
import numpy as np, torch, torchvision, cv2, pandas as pd

W, H, HOR = 1640, 590, 0.38            # virtual view; CULane row anchors start at 0.42 H
ROW_ANCHOR = np.linspace(0.42, 1, 72); COL_ANCHOR = np.linspace(0, 1, 81)


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        r = torchvision.models.resnet18(weights=None)
        self.model = torch.nn.Module()
        for k in ["conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4"]:
            setattr(self.model, k, getattr(r, k))
        self.dims = (200 * 72 * 4, 100 * 81 * 4, 2 * 72 * 4, 2 * 81 * 4); n_in = 320 // 32 * 1600 // 32 * 8
        self.cls = torch.nn.Sequential(torch.nn.LayerNorm(n_in), torch.nn.Linear(n_in, 2048), torch.nn.ReLU(), torch.nn.Linear(2048, sum(self.dims)))
        self.pool = torch.nn.Conv2d(512, 8, 1)

    def forward(self, x):
        m = self.model
        x = m.maxpool(m.relu(m.bn1(m.conv1(x)))); x = m.layer4(m.layer3(m.layer2(m.layer1(x))))
        o = self.cls(self.pool(x).flatten(1)); a, b, c, _ = self.dims
        return {"loc_row": o[:, :a].view(-1, 200, 72, 4), "loc_col": o[:, a:a + b].view(-1, 100, 81, 4),
                "exist_row": o[:, a + b:a + b + c].view(-1, 2, 72, 4), "exist_col": o[:, a + b + c:].view(-1, 2, 81, 4)}


def load_net(path):
    sd = torch.load(path, map_location="cpu", weights_only=True)["model"]
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    net = Net(); miss = net.load_state_dict(sd, strict=False)
    assert not miss.missing_keys, miss.missing_keys
    return net.eval()


def quat_R(q):
    w, x, y, z = q["w"], q["x"], q["y"], q["z"]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Rect:
    """Level virtual pinhole at the real camera's position: forward = rig x, right = -rig y, down = -rig z."""
    def __init__(self, cam, src_w, src_h, f=800.0):
        ft = cam["intrinsics"]["ftheta_param"]; s = src_w / cam["intrinsics"]["resolution_w"]
        R = quat_R(cam["rig_to_camera"]["quat"])           # camera axes -> rig (checked below: camera z maps to rig +x)
        if R[:, 2] @ np.array([1, 0, 0]) < 0.5:
            R = R.T
        assert R[:, 2] @ np.array([1, 0, 0]) > 0.8, R
        self.R, self.pos, self.f = R, np.array([cam["rig_to_camera"]["vec"][k] for k in "xyz"]), f
        self.cx, self.cy = W / 2, HOR * H
        u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        dv = np.stack([(u - self.cx) / f, (v - self.cy) / f, np.ones_like(u)], -1)       # virtual camera frame
        V2R = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)                        # virtual cam axes -> rig
        dr = dv @ V2R.T; dc = dr @ R                                                       # rig -> real camera (R^T d)
        th = np.arctan2(np.hypot(dc[..., 0], dc[..., 1]), dc[..., 2])
        rp = np.polyval(ft["angle_to_pixeldist_poly"][::-1], th)
        nrm = np.hypot(dc[..., 0], dc[..., 1]) + 1e-9
        ok = (th < ft["max_angle"]) & (dc[..., 2] > 0)
        self.mx = np.where(ok, (ft["principal_point_x"] + rp * dc[..., 0] / nrm) * s - 0.5, -1).astype(np.float32)
        self.my = np.where(ok, (ft["principal_point_y"] + rp * dc[..., 1] / nrm) * s - 0.5, -1).astype(np.float32)

    def warp(self, img):
        return cv2.remap(img, self.mx, self.my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    def ground(self, u, v):
        """Virtual-view pixels -> flat-ground points in rig (x forward, y left); NaN above the horizon."""
        u, v = np.asarray(u, float), np.asarray(v, float); dz = (v - self.cy) / self.f
        d = np.where(dz > 1e-3, self.pos[2] / np.maximum(dz, 1e-3), np.nan)
        return self.pos[0] + d, self.pos[1] - (u - self.cx) / self.f * d


def decode(pred, w=W, h=H):
    """Same rule as the repo's demo pred2coords: row lanes 1, 2 (ego left / right), col lanes 0, 3; soft-argmax over +-1 cell."""
    out = {}
    for kind, idx, anchors, ncls_min in (("row", [1, 2], ROW_ANCHOR, 72 / 2), ("col", [0, 3], COL_ANCHOR, 81 / 4)):
        loc, ex = pred["loc_" + kind][0], pred["exist_" + kind][0].argmax(0)
        G = loc.shape[0]; mi = loc.argmax(0)
        for i in idx:
            pts = []
            if ex[:, i].sum() > ncls_min:
                for k in range(loc.shape[1]):
                    if ex[k, i]:
                        a = torch.arange(max(0, mi[k, i] - 1), min(G - 1, mi[k, i] + 1) + 1)
                        p = (loc[a, k, i].softmax(0) * a.float()).sum() + 0.5
                        pts.append((float(p / (G - 1) * w), float(anchors[k] * h)) if kind == "row" else (float(anchors[k] * w), float(p / (G - 1) * h)))
            out[i] = np.array(pts).reshape(-1, 2)
    return out


def prep(img_bgr):
    x = cv2.resize(img_bgr[..., ::-1], (1600, int(320 / 0.6)), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return torch.from_numpy(x[-320:].transpose(2, 0, 1).copy()).float()[None]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--weights", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=40); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--f", type=float, default=800)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    root = "<SFT_ROOT>/vf_frames/dg6"; fr = pd.read_parquet(f"{root}/frames.parquet")
    fr = fr[fr.cam == "camera_front_wide_120fov"]; rng = np.random.default_rng(a.seed)
    ses = rng.choice(fr.session.unique(), a.n, replace=False); net = load_net(a.weights); torch.set_num_threads(8)
    tiles, rows = [], []; cols = {0: (255, 0, 255), 1: (0, 255, 0), 2: (0, 0, 255), 3: (255, 255, 0)}
    for s in ses:
        g = fr[fr.session == s]; r = g.iloc[rng.integers(len(g))]
        cam = [c for c in json.load(open(f"{root}/calib/{s}.json"))["available_cameras"] if c["logical_id"] == r.cam][0]
        img = cv2.imread(f"{root}/{r.file}"); rc = Rect(cam, img.shape[1], img.shape[0], a.f); v = rc.warp(img)
        with torch.no_grad():
            lanes = decode(net(prep(v)))
        vis = v.copy()
        for i, p in lanes.items():
            for x, y in p:
                cv2.circle(vis, (int(x), int(y)), 4, cols[i], -1)
            if len(p):
                gx, gy = rc.ground(p[:, 0], p[:, 1])
                for d in (5, 10, 20, 30):
                    sel = np.isfinite(gx) & (np.abs(gx - rc.pos[0] - d) < 2.5)
                    rows.append(dict(session=s, t=r.t, lane=i, d=d, n=len(p), y=float(np.median(gy[sel])) if sel.any() else np.nan))
        cv2.putText(vis, f"{s[:8]} lanes {[i for i, p in lanes.items() if len(p)]}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        tiles.append(cv2.resize(vis, (820, 295)))
    for k in range(0, len(tiles), 12):
        t = tiles[k:k + 12] + [np.zeros_like(tiles[0])] * (12 - len(tiles[k:k + 12]))
        cv2.imwrite(f"{a.out}/sheet{k // 12}.jpg", np.vstack([np.hstack(t[j:j + 3]) for j in range(0, 12, 3)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    df = pd.DataFrame(rows); df.to_parquet(f"{a.out}/ground.parquet")
    e = df[df.lane.isin([1, 2])].pivot_table(index=["session", "d"], columns="lane", values="y")
    print(f"{len(ses)} frames; ego-left / ego-right found in {df[df.lane == 1].session.nunique()} / {df[df.lane == 2].session.nunique()}")
    if {1, 2} <= set(e.columns):
        w = (e[1] - e[2]).dropna(); print("lane width from teacher (m) by distance:\n", w.groupby(level=1).describe()[["count", "50%", "25%", "75%"]])


if __name__ == "__main__":
    main()
