"""Vision module v1 — runtime (D380). Feed every camera JPEG as it arrives, call predict() when a decision is needed.

    vm = VisionModule("best.pt", dinov3_repo=".../dinov3_repo", dinov3_weights=".../dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth")
    vm.feed(session_id, camera_logical_id, frame_end_us, jpeg_bytes)   # all 6 cameras, every frame (keeps the last 3 s per session)
    out = vm.predict(session_id, ego_speed_mps)                        # ego speed None if unknown; "now" = the newest frame time
    vm.start(session_id)          # optional, e.g. when the VLM starts its CoC: decodes the needed JPEGs on CPU threads in the meantime
    vm.drop(session_id)                                                # when the session ends
    vm.feed_pose(session_id, t_us, x, y, yaw)                          # temporal checkpoints (t1 / state): every ego pose the driver gets
In the AlpaSim driver: call feed() where submit_image_observation() gets request.camera_image (as heads_rt.keep() is called there).

Preprocessing is the deployed heads' (heads_rt.preprocess): PIL draft decode at 1/2, 512x288 bilinear, JPEG q88 round trip, 392x224
bilinear. Frames at ages 0 / 0.4 / 0.8 / 1.6 / 2.4 s before the newest one (+-20 ms); a camera without all five is masked out.
Output (metres, m/s, rad; probabilities 0-1; every regression has `_b`, the Laplace scale: P(|error| <= b * ln 5) = 80 %):
  out["lanes"][slot], slot in F0 R0 F1 R1 F-1 R-1 F2 R2 F-2 R-2 (F = ahead, R = behind; 0 our lane, +1 left next lane, -1 right):
      present, gap (bumper to bumper along the lane, negative = alongside), lat (lateral offset of its centre from our lane centre line,
      left +), speed, closing (+ = the gap shrinks), lat_speed (left +), accel, oncoming (prob), move_1p6 / move_3p2 (its travel along
      the lane in the next 1.6 / 3.2 s, the log's future), big (length > 7 m prob), ttc (gap / closing if closing > 0.3, else inf)
  out["ego"]: on_map_lane, lane_offset (our box centre from the lane centre, left +), heading_err, lane_width, dist_lane_left /
      dist_lane_right (to our lane's edges), dist_road_left / dist_road_right (to the road edge, 15 = none within 15 m),
      lane_left_exists / lane_right_exists (same direction), oncoming_left (an oncoming lane next to us on the left)
  out["stop_line"]: present (a wait line on our lane within 80 m), dist (front bumper to the line)
  out["vru"]: present (pedestrian / cyclist near our path, -5..40 m), gap, lat, speed
  out["missing_cams"], out["ms"] (decode + encode + decode-head time)
predict() returns None until at least one camera has frames at all five ages (the first 2.4 s of a drive).
A missing camera is masked out; the tele camera matters most (without it the lead gap error roughly doubles)."""
import io, math, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import vm_spec as SP
from vm_model import Encoder, Decoder, make_decoder, normalize, flat_outputs

KEEP_US = 3_000_000; TOL_US = 20_000


def preprocess(data: bytes, full: bool = False) -> np.ndarray:
    """(224, 392, 3) uint8, byte for byte the deployed heads' preprocessing; full=True keeps the 512x288 stage (hires cameras)"""
    from PIL import Image
    im = Image.open(io.BytesIO(data)); im.draft("RGB", (im.size[0] // 2, im.size[1] // 2))
    im = im.convert("RGB").resize((512, 288), Image.BILINEAR)
    f = io.BytesIO(); im.save(f, format="JPEG", quality=88); f.seek(0)
    im = Image.open(f).convert("RGB")
    return np.asarray(im if full else im.resize((SP.WD, SP.H), Image.BILINEAR))


class VisionModule:
    def __init__(self, ckpt, dinov3_repo, dinov3_weights, device="cuda", chunk=5):
        ck = torch.load(ckpt, map_location="cpu"); a = ck["args"]; self.dev = torch.device(device); self.chunk = chunk
        self.enc = Encoder(dinov3_repo, dinov3_weights, a.get("ft_blocks", 0)).to(self.dev).eval()
        if ck.get("enc_ft"):
            self.enc.load_state_dict(ck["enc_ft"])
        self.dec = make_decoder(a).to(self.dev).eval(); self.dec.load_state_dict(ck["decoder"]); self.calib = ck.get("calib")
        self.hires = bool(a.get("hires"))
        for p in list(self.enc.parameters()) + list(self.dec.parameters()):
            p.requires_grad = False
        self.bufs = {}; self.caches = {}; self.pending = {}; self.lock = threading.Lock(); self.pool = ThreadPoolExecutor(8)
        self.t1, self.state = bool(a.get("t1")), bool(a.get("state")); self.poses = {}; self.states = {}

    def feed_pose(self, sid, t_us, x, y, yaw):
        """temporal checkpoints (T1 / T2): the ego rig pose (any fixed world / local frame, metres, yaw rad) at t_us, e.g. every pose of
        driver_ego_trajectory; the last 4 s are kept"""
        with self.lock:
            d = self.poses.setdefault(str(sid), {}); d[int(t_us)] = (float(x), float(y), float(yaw))
            for t in [t for t in d if t < int(t_us) - 4_000_000]:
                del d[t]

    def _rel(self, sid, now, offs):
        """ego poses at now - o in the rig frame at now -> (len(offs), 3), NaN where the track does not cover"""
        with self.lock:
            d = dict(self.poses.get(str(sid), {}))
        out = np.full((len(offs), 3), np.nan, np.float32)
        if len(d) < 2:
            return out
        ts = np.array(sorted(d)); P = np.array([d[t] for t in ts]); yw = np.unwrap(P[:, 2])
        if now > ts[-1] + 150_000 or now < ts[0]:
            return out
        x0, y0, h0 = np.interp(now, ts, P[:, 0]), np.interp(now, ts, P[:, 1]), np.interp(now, ts, yw); c, s_ = np.cos(h0), np.sin(h0)
        for j, o in enumerate(offs):
            t = now - int(round(o * 1e6))
            if t < ts[0] - 50_000:
                continue
            dx, dy = np.interp(t, ts, P[:, 0]) - x0, np.interp(t, ts, P[:, 1]) - y0
            out[j] = (c * dx + s_ * dy, -s_ * dx + c * dy, np.interp(t, ts, yw) - h0)
        return out

    def feed(self, sid, cam, t_us, data):
        if cam not in SP.CAMS:
            return
        with self.lock:
            b = self.bufs.setdefault(str(sid), {c: {} for c in SP.CAMS})[cam]; b[int(t_us)] = data; cache = self.caches.setdefault(str(sid), {})
            for t in [t for t in b if t < int(t_us) - KEEP_US]:
                del b[t]; cache.pop((cam, t), None)

    def drop(self, sid):
        with self.lock:
            self.bufs.pop(str(sid), None); self.caches.pop(str(sid), None); self.pending.pop(str(sid), None)
            self.poses.pop(str(sid), None); self.states.pop(str(sid), None)

    def start(self, sid):
        """submit the JPEG decodes predict() will need (call early; predict() waits for them)"""
        newest, buf, keys = self._frames(sid)
        if newest is None:
            return
        with self.lock:
            cache = self.caches.setdefault(str(sid), {}); pend = self.pending.setdefault(str(sid), {})
        for c in SP.CAMS:
            for t in keys[c]:
                if t is not None and (c, t) not in cache and (c, t) not in pend:
                    pend[(c, t)] = self.pool.submit(preprocess, buf[c][t], self.hires and c in SP.HI_CAMS)

    def _frames(self, sid):
        with self.lock:
            buf = {c: dict(v) for c, v in self.bufs.get(str(sid), {c: {} for c in SP.CAMS}).items()}
        newest = max((max(v) for v in buf.values() if v), default=None)
        keys = {}
        for c in SP.CAMS:
            ks = []
            for a in SP.AGES:
                t = newest - int(round(a * 1e6)) if newest is not None else None
                hit = None if t is None else (t if t in buf[c] else next((x for x in buf[c] if abs(x - t) <= TOL_US), None))
                ks.append(hit)
            keys[c] = ks
        return newest, buf, keys

    @torch.no_grad()
    def predict(self, sid, ego_speed=None):
        t0 = time.perf_counter(); newest, buf, keys = self._frames(sid)
        if newest is None:
            return None
        with self.lock:
            cache = self.caches.setdefault(str(sid), {}); pend = self.pending.pop(str(sid), {})
        cam_ok = [all(k is not None for k in keys[c]) for c in SP.CAMS]
        if not any(cam_ok):
            return None                                      # no camera has 2.4 s of history yet (start of a drive)
        todo = {(c, t) for c in SP.CAMS for t in keys[c] if t is not None and (c, t) not in cache}
        futs = {k: pend[k] if k in pend else self.pool.submit(preprocess, buf[k[0]][k[1]], self.hires and k[0] in SP.HI_CAMS) for k in todo}
        for k, f in futs.items():
            cache[k] = f.result()                            # decoded frames are reused by the next predict() when ages overlap
        t1 = time.perf_counter()
        by_cam = {}
        for i, c in enumerate(SP.CAMS):
            h, w = SP.cam_hw(c, self.hires); a = np.zeros((len(SP.AGES), h, w, 3), np.uint8)
            if cam_ok[i]:
                for j, t in enumerate(keys[c]):
                    a[j] = cache[(c, t)]
            by_cam[c] = a
        P, t2 = self._run(by_cam, ego_speed, cam_ok, sid, int(newest))
        out = decode(P); out["t_us"] = int(newest); out["temporal"] = dict(getattr(self, "_tinfo", {})); out["missing_cams"] = [c for c, ok in zip(SP.CAMS, cam_ok) if not ok]
        t3 = time.perf_counter(); out["ms"] = round((t3 - t0) * 1000, 1)
        out["ms_detail"] = {"decode": round((t1 - t0) * 1000, 1), "encode": round((t2 - t1) * 1000, 1), "head": round((t3 - t2) * 1000, 1)}
        return out


def _encode_group(vm, arrs):
    """list of (5, h, w, 3) arrays of one size -> (len, 5, cells, 384)"""
    x = torch.from_numpy(np.stack(arrs)).to(vm.dev); n, T, h, w, _ = x.shape; x = x.reshape(n * T, h, w, 3); feats = []
    for j in range(0, x.shape[0], vm.chunk):
        feats.append(vm.enc(normalize(x[j:j + vm.chunk])))
    return torch.cat(feats).reshape(n, T, -1, 384)


def _run(vm, by_cam, ego_speed, cam_ok, sid=None, now=None):
    """per-camera (5, h, w, 3) uint8 in SP.AGES order -> calibrated raw outputs (n_targets, 2), time after encoding"""
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=vm.dev.type == "cuda"):
        groups = {}
        for c in SP.CAMS:
            groups.setdefault(SP.cam_hw(c, vm.hires), []).append(c)
        feats = {}
        for hw, cams in groups.items():
            g = _encode_group(vm, [by_cam[c] for c in cams])
            for k, c in enumerate(cams):
                feats[c] = g[k]
        f = [feats[c][None] for c in SP.CAMS] if vm.hires else torch.stack([feats[c] for c in SP.CAMS], 1)[None]
        if vm.dev.type == "cuda":
            torch.cuda.synchronize(vm.dev)
        t2 = time.perf_counter()
        ev = torch.tensor([0.0 if ego_speed is None else float(ego_speed)], device=vm.dev)
        known = torch.tensor([0.0 if ego_speed is None else 1.0], device=vm.dev)
        em = prev = None; vm._tinfo = {}
        if vm.t1 or vm.state:
            em = torch.from_numpy(vm._rel(sid, now, SP.EGO_OFFS))[None].to(vm.dev)
        if vm.state:                  # T2: the stored state closest to 0.4 s old (trained on gaps 0.4 / 0.8 / 1.2 s)
            st = [(t, h) for t, h in vm.states.get(str(sid), []) if 300_000 <= now - t <= 1_300_000]
            if st:
                t, h = min(st, key=lambda x: abs(now - x[0] - 400_000)); g = (now - t) / 1e6
                e = vm._rel(sid, now, [g])[0]; ok = bool(np.isfinite(e).all())
                pf = [g] + (list(np.asarray(e) / np.array([10.0, 5.0, 0.3])) if ok else [0.0, 0.0, 0.0]) + [1.0 if ok else 0.0]
                prev = (h, torch.tensor([pf], dtype=torch.float32, device=vm.dev)); vm._tinfo["state_gap_s"] = round(g, 2)
        if em is not None:
            vm._tinfo["ego_track_ages"] = int(torch.isfinite(em[0]).all(-1).sum())
        o = vm.dec(f, ev, known, torch.tensor([cam_ok], device=vm.dev), egomo=em, prev=prev)
        if vm.state:
            lst = vm.states.setdefault(str(sid), []); lst.append((now, o["_h"].detach()))
            vm.states[str(sid)] = [(t, h) for t, h in lst if now - t <= 2_000_000]
    return SP.apply_calib(flat_outputs({k: v.float() for k, v in o.items()})[0].cpu().numpy(), vm.calib), t2


VisionModule._run = _run


def decode(P):
    """(n_targets, 2) raw outputs -> nested dict in physical units"""
    v = {}
    for j, (name, kind, sc) in enumerate(SP.TARGETS[:P.shape[0]]):
        if kind == "bce":
            v[name] = 1 / (1 + math.exp(-float(P[j, 0])))
        else:
            v[name] = float(P[j, 0]) * sc; v[name + "_b"] = math.exp(min(max(float(P[j, 1]), -5), 4)) * sc
    ren = {"pres": "present", "gap": "gap", "l": "lat", "spd": "speed", "vl": "lat_speed", "close": "closing", "acc": "accel", "onc": "oncoming",
           "ds16": "move_1p6", "ds32": "move_3p2", "big": "big"}
    lanes = {}
    for s in SP.SLOTS:
        d = {}
        for f, nf in ren.items():
            d[nf] = v[f"{s}_{f}"]
            if f"{s}_{f}_b" in v:
                d[nf + "_b"] = v[f"{s}_{f}_b"]
        d["ttc"] = d["gap"] / d["closing"] if d["closing"] > 0.3 else float("inf")
        lanes[s] = d
    ego = {"on_map_lane": v["map_ok"], "lane_offset": v["ego_l"], "lane_offset_b": v["ego_l_b"], "heading_err": v["ego_psi"], "heading_err_b": v["ego_psi_b"],
           "lane_width": v["lane_w"], "dist_lane_left": v["lane_w"] / 2 - v["ego_l"], "dist_lane_right": v["lane_w"] / 2 + v["ego_l"],
           "dist_road_left": v["d_road_left"], "dist_road_left_b": v["d_road_left_b"], "dist_road_right": v["d_road_right"], "dist_road_right_b": v["d_road_right_b"],
           "lane_left_exists": v["adj_left"], "lane_right_exists": v["adj_right"], "oncoming_left": v["onc_left"]}
    out = {"lanes": lanes, "ego": ego, "stop_line": {"present": v["stop_pres"], "dist": v["stop_dist"], "dist_b": v["stop_dist_b"]},
           "vru": {"present": v["vru_pres"], "gap": v["vru_gap"], "gap_b": v["vru_gap_b"], "lat": v["vru_l"], "speed": v["vru_spd"]}}
    if "ln_L_ok" in v:                    # lane checkpoints: painted lines as the image shows them (not the map); lat = line offset at the box, left +
        ll = {}
        for s, nm in (("L", "left"), ("R", "right"), ("LL", "left2"), ("RR", "right2")):
            d = {"seen": v[f"ln_{s}_ok"], "lat": v[f"ln_{s}_y0"], "lat_b": v[f"ln_{s}_y0_b"]}
            if s in ("L", "R"):
                d.update(lat_10m=v[f"ln_{s}_y10"], lat_10m_b=v[f"ln_{s}_y10_b"], lat_20m=v[f"ln_{s}_y20"], lat_20m_b=v[f"ln_{s}_y20_b"])
            ll[nm] = d
        ll.update(offset=v["ln_ego_l"], offset_b=v["ln_ego_l_b"], heading_err=v["ln_psi"], heading_err_b=v["ln_psi_b"], width=v["ln_w"], width_b=v["ln_w_b"])
        out["lane_lines"] = ll
    if "pl_F_pres" in v:                  # v1.4: the lead between MY painted lines (image based), and whether the map-lane lead F0 is between them
        out["painted_lead"] = {"present": v["pl_F_pres"], "gap": v["pl_F_gap"], "gap_b": v["pl_F_gap_b"], "lat": v["pl_F_l"], "lat_b": v["pl_F_l_b"],
                               "map_lead_in_lane": v["pl_F0_in"]}
    if "x_road_left" in v:                # v1.5 x query (vm_v15): fixed-label road edges, crossing car ahead, closing / TTC < 2 s for F0 / R0
        out["v15"] = {"dist_road_left": v["x_road_left"], "dist_road_left_b": v["x_road_left_b"], "dist_road_right": v["x_road_right"],
                      "dist_road_right_b": v["x_road_right_b"], "crossing_present": v["x_cross_pres"], "crossing_gap": v["x_cross_gap"],
                      "F0_closing": v["x_F0_close"], "R0_closing": v["x_R0_close"], "F0_ttc_lt2": v["x_F0_ttc2"], "R0_ttc_lt2": v["x_R0_ttc2"]}
    return out
