#!/usr/bin/env python3
"""Lane pseudo-labels for the vision module. An offline lane teacher (never shipped) runs on the
newest front_wide frame of every vm2 end time; the student (vision module) later learns these numbers on its shared encoder, so the
competition image gains no lane network (VRAM / time unchanged).
Step 1 (this script, GPU): rectify the stored 512x288 f-theta frame to a level 1640x590 pinhole view (ufld_teacher.Rect, per-scene
calibration; dg6r renders borrow it from a dg6 drive of the same scene), run the teacher, project every lane's points to the flat
ground in rig coordinates (x forward, y left) and save per-lane fits (no left/right identity) -> OUT/fits.parquet.
Step 2 (lane_fields.py, CPU): ego-left / right / outer lines and the vision-module targets from those fits.
    python -I lane_pseudo.py --teacher clr,ufld --weights W1,W2 --out DIR [--limit N] [--sets dg6,dg6r] [--bs 32 --workers 16 --shard k/n]"""
import argparse, glob, json, os, sys, time
import numpy as np, pandas as pd, torch, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ufld_teacher import Rect

FR = "<SFT_ROOT>/vf_frames"; CAM = "camera_front_wide_120fov"; MAXL = 6


def frame_table(sets):
    """vm2 end times -> front_wide file + scene calibration file"""
    E = pd.read_parquet(f"{FR}/vm2/ends.parquet"); E = E[E.set.isin(sets)]
    D = pd.read_parquet(f"{FR}/dg6/drives.parquet")[["session", "scene"]]; D["session"] = D.session.astype(str)
    cal = {}
    for s, sc in D.itertuples(index=False):
        if sc not in cal and os.path.exists(f"{FR}/dg6/calib/{s}.json"):
            cal[sc] = f"{FR}/dg6/calib/{s}.json"
    parts = []
    for set_ in sets:
        F = pd.read_parquet(f"{FR}/dg6/frames.parquet") if set_ == "dg6" else pd.concat([pd.read_parquet(f) for f in glob.glob(f"{FR}/{set_}/parts/*.frames.parquet")])
        F = F[F.cam == CAM][["session", "t", "file"]].copy(); F["session"] = F.session.astype(str); F["t"] = F.t.astype(np.int64); F["root"] = f"{FR}/{set_}"
        F["set"] = set_; parts.append(F)
    F = pd.concat(parts, ignore_index=True)
    T = E.merge(F, on=["set", "session", "t"], how="left")
    T["calib"] = T.scene.map(cal)
    miss = T.file.isna() | T.calib.isna()
    print(f"{len(T)} end times; missing frame {int(T.file.isna().sum())}, missing calibration {int(T.calib.isna().sum())}", flush=True)
    return T[~miss].sort_values(["scene", "session", "t"]).reset_index(drop=True)


class DS(torch.utils.data.Dataset):
    def __init__(self, T):
        self.T = T; self.cache = {}

    def __len__(self):
        return len(self.T)

    def rect(self, calib):
        if calib not in self.cache:
            if len(self.cache) > 24:
                self.cache.pop(next(iter(self.cache)))
            cam = [c for c in json.load(open(calib))["available_cameras"] if c["logical_id"] == CAM][0]
            self.cache[calib] = Rect(cam, 512, 288)
        return self.cache[calib]

    def __getitem__(self, i):
        r = self.T.iloc[i]; img = cv2.imread(f"{r.root}/{r.file}")
        if img is None or img.shape[:2] != (288, 512):
            return i, torch.zeros(590, 1640, 3, dtype=torch.uint8), False
        return i, torch.from_numpy(self.rect(r.calib).warp(img)), True


class UFLD:
    """UFLDv2 CULane ResNet18 (ufld_teacher.Net); batched prep on the GPU, decode as the repo's pred2coords (all 4 lane outputs)"""
    def __init__(self, weights, dev):
        from ufld_teacher import load_net, ROW_ANCHOR, COL_ANCHOR
        self.net = load_net(weights).to(dev); self.dev = dev; self.ra, self.ca = ROW_ANCHOR, COL_ANCHOR
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); self.std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, v):                       # v (B, 590, 1640, 3) uint8 BGR on the GPU -> list (B) of lists of (n, 2) pixel arrays
        x = v.flip(-1).permute(0, 3, 1, 2).float() / 255
        x = torch.nn.functional.interpolate(x, size=(533, 1600), mode="bilinear", align_corners=False)[:, :, -320:]
        p = self.net((x - self.mean) / self.std)
        out = [[] for _ in range(len(v))]
        for kind, lanes, anc, need, img_len in (("row", [1, 2], self.ra, 72 / 2, 1640), ("col", [0, 3], self.ca, 81 / 4, 590)):
            loc, ex = p["loc_" + kind].float(), p["exist_" + kind].argmax(1)        # (B, G, K, 4), (B, K, 4)
            G = loc.shape[1]; mi = loc.argmax(1)                                       # (B, K, 4)
            idx = (mi[:, None] + torch.arange(-1, 2, device=loc.device)[None, :, None, None]).clamp(0, G - 1)   # (B, 3, K, 4)
            val = torch.gather(loc, 1, idx).softmax(1); pos = ((val * idx.float()).sum(1) + 0.5) / (G - 1) * img_len
            pos, ex = pos.cpu().numpy(), ex.cpu().numpy()
            for b in range(len(v)):
                for i in lanes:
                    m = ex[b, :, i].astype(bool)
                    if m.sum() > need:
                        if kind == "row":
                            out[b].append(np.stack([pos[b, m, i], anc[m] * 590], 1))
                        else:
                            out[b].append(np.stack([anc[m] * 1640, pos[b, m, i]], 1))
        return out


FIT_COLS = ("a", "b", "q2", "q1", "q0", "xmin", "xmax", "n", "res", "score")


def fit_lanes(rc, lanes, scores):
    """per lane: ground points 6-40 m ahead of the camera -> near linear fit (6-16 m: lateral a + heading b) and a quadratic over all"""
    res = []
    for p, scr in zip(lanes, scores):
        if len(p) < 5:
            continue
        gx, gy = rc.ground(p[:, 0], p[:, 1]); d = gx - rc.pos[0]; s = np.isfinite(gx) & (d > 6) & (d < 40)
        if s.sum() < 5:
            continue
        gx, gy = gx[s], gy[s]; n = (gx - rc.pos[0]) < 16
        b, a = np.polyfit(gx[n], gy[n], 1) if n.sum() >= 4 else np.polyfit(gx, gy, 1)
        q = np.polyfit(gx, gy, 2) if (gx.max() - gx.min() > 12 and len(gx) >= 8) else np.r_[0.0, np.polyfit(gx, gy, 1)]
        r = float(np.median(np.abs(gy - np.polyval(q, gx))))
        res.append((a, b, q[0], q[1], q[2], float(gx.min()), float(gx.max()), int(len(gx)), r, float(scr)))
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--teacher", required=True, help="comma list of ufld, clr (one pass, shared decode + rectification)")
    ap.add_argument("--weights", required=True, help="comma list, same order"); ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default="dg6,dg6r"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=16); ap.add_argument("--shard", default="0/1"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    T = frame_table(a.sets.split(",")); sk, sn = map(int, a.shard.split("/"))
    if sn > 1:                                                        # whole scenes per shard (md5 of the scene name)
        import hashlib
        T = T[T.scene.map(lambda s: int(hashlib.md5(s.encode()).hexdigest()[:8], 16) % sn == sk)].reset_index(drop=True); print(f"shard {sk}/{sn}: {len(T)} frames", flush=True)
    if a.limit:
        T = T.iloc[np.linspace(0, len(T) - 1, a.limit).astype(int)].reset_index(drop=True)
    dev = "cuda"; teach = {}
    for nm, w in zip(a.teacher.split(","), a.weights.split(",")):
        if nm == "ufld":
            teach[nm] = UFLD(w, dev)
        else:
            from clr_teacher import ClrBatch
            teach[nm] = ClrBatch(w, dev)
    ds = DS(T); dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, num_workers=a.workers, shuffle=False, prefetch_factor=4, persistent_workers=False)
    cols = dict(set=T.set.to_numpy(), session=T.session.to_numpy(), t=T.t.to_numpy(), row=T.row.to_numpy(), calib=T.calib.to_numpy())
    rects, rows, t0, nb, done = {}, {nm: [] for nm in teach}, time.time(), 0, 0
    for idx, v, ok in dl:
        vg = v.to(dev, non_blocking=True)
        for nm, te in teach.items():
            out = te(vg)
            for i, res, good in zip(idx.tolist(), out, ok.tolist()):
                L, sc = res if nm == "clr" else (res, [np.nan] * len(res))
                cb = cols["calib"][i]
                if cb not in rects:
                    rects[cb] = ds.rect(cb)
                rc = rects[cb]; fits = fit_lanes(rc, L, sc) if good else []
                o = {"set": cols["set"][i], "session": cols["session"][i], "t": int(cols["t"][i]), "row": int(cols["row"][i]), "img_ok": bool(good),
                     "n_lanes": len(fits), "cam_x": float(rc.pos[0]), "cam_h": float(rc.pos[2])}
                for j, f in enumerate(sorted(fits, key=lambda f: -f[0])[:MAXL]):      # left to right by lateral
                    for fn, x in zip(FIT_COLS, f):
                        o[f"L{j}_{fn}"] = x
                rows[nm].append(o)
        nb += 1; done += len(idx)
        if nb % 200 == 0:
            el = time.time() - t0; print(f"{done}/{len(T)} frames, {done / el:.0f} fps, eta {(len(T) - done) / (done / el) / 60:.1f} min", flush=True)
    tag = "" if sn == 1 else f"_{sk}of{sn}"
    for nm in teach:
        P = pd.DataFrame(rows[nm]); P.to_parquet(f"{a.out}/fits_{nm}{tag}.parquet", index=False)
        print(f"FITS_DONE {nm}: {len(P)} frames in {(time.time() - t0) / 60:.1f} min; lanes per frame {P.n_lanes.mean():.2f}", flush=True)
    json.dump({"teacher": a.teacher, "weights": a.weights, "n": len(T), "sec": time.time() - t0}, open(f"{a.out}/meta{tag}.json", "w"))


if __name__ == "__main__":
    main()
