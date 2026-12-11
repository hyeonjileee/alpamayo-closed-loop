#!/usr/bin/env python3
"""Visual audit of the lane teacher (D382): random held-out front_wide frames, CLRerNet lanes drawn with the labels lane_fields.py would
give them (L green, R red, LL cyan, RR magenta, rejected grey), for counting by eye: correct / missed / false lines.
    python -I lane_audit.py --weights CLR.pth --out DIR [--n 48 --split h3 --seed 7]"""
import argparse, json, os, sys
import numpy as np, pandas as pd, torch, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ufld_teacher import Rect
from clr_teacher import load_clr, run_clr
from lane_pseudo import fit_lanes, FIT_COLS
from lane_fields import fields

ROOT = "<SFT_ROOT>/vf_frames/dg6"; CAM = "camera_front_wide_120fov"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--weights", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=48); ap.add_argument("--split", default="h3"); ap.add_argument("--seed", type=int, default=7); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); torch.set_num_threads(12)
    E = pd.read_parquet("<SFT_ROOT>/vf_frames/vm2/ends.parquet"); E = E[(E.split == a.split) & (E.set == "dg6") & (E.ego_v > 1)]
    rng = np.random.default_rng(a.seed); ses = rng.choice(E.session.unique(), a.n, replace=False)
    S = E[E.session.isin(ses)].groupby("session").sample(1, random_state=a.seed)
    fr = pd.read_parquet(f"{ROOT}/frames.parquet"); fr = fr[fr.cam == CAM].set_index(["session", "t"]).file
    net = load_clr(a.weights); tiles, rows = [], []
    for r in S.itertuples():
        cam = [c for c in json.load(open(f"{ROOT}/calib/{r.session}.json"))["available_cameras"] if c["logical_id"] == CAM][0]
        img = cv2.imread(f"{ROOT}/{fr[(r.session, r.t)]}"); rc = Rect(cam, 512, 288); v = rc.warp(img)
        lanes, sc = run_clr(net, v, with_scores=True); fits = fit_lanes(rc, lanes, sc)
        o = {"set": "dg6", "session": r.session, "t": int(r.t), "row": int(r.row), "img_ok": True, "n_lanes": len(fits), "cam_x": rc.pos[0], "cam_h": rc.pos[2]}
        order = sorted(range(len(fits)), key=lambda j: -fits[j][0])
        for jj, j in enumerate(order):
            for fn, x in zip(FIT_COLS, fits[j]):
                o[f"L{jj}_{fn}"] = x
        F = fields(pd.DataFrame([o])).iloc[0]; rows.append(F)
        # which drawn lane got which label: match by y0
        y0s = [fits[j][0] + fits[j][1] * 1.4 for j in range(len(fits))]
        lab = {}
        for s, col in (("L", (0, 255, 0)), ("R", (0, 0, 255)), ("LL", (255, 255, 0)), ("RR", (255, 0, 255))):
            y = F[f"ln_{s}_y0"]
            if np.isfinite(y):
                lab[int(np.argmin([abs(q - y) for q in y0s]))] = (s, col)
        q = v.copy()                                     # draw: re-fit each detected lane to know its y0, then colour by its label
        for p in lanes:
            f1 = fit_lanes(rc, [p], [0.0]); col, nm = (128, 128, 128), "x"
            if f1:
                y0 = f1[0][0] + f1[0][1] * 1.4; k = int(np.argmin([abs(z - y0) for z in y0s])) if y0s else -1
                if k in lab and abs(y0s[k] - y0) < 1e-6:
                    nm, col = lab[k]
            for x, y in p.astype(int):
                cv2.circle(q, (int(x), int(y)), 3, col, -1)
            if len(p):
                x, y = p[np.argmax(p[:, 1])].astype(int); cv2.putText(q, nm, (int(x), max(int(y) - 10, 30)), cv2.FONT_HERSHEY_SIMPLEX, 1.4, col, 3)
        txt = f"{len(tiles)} {r.session[:8]} " + " ".join(f"{s}{F[f'ln_{s}_y0']:+.1f}" for s in ("L", "R") if np.isfinite(F[f'ln_{s}_y0'])) + (f" off {F.ln_ego_l:+.2f} w {F.ln_w:.1f}" if np.isfinite(F.ln_ego_l) else "")
        cv2.putText(q, txt, (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3); tiles.append(cv2.resize(q, (820, 295)))
    for k in range(0, len(tiles), 12):
        t = tiles[k:k + 12] + [np.zeros_like(tiles[0])] * (12 - len(tiles[k:k + 12]))
        cv2.imwrite(f"{a.out}/audit{k // 12}.jpg", np.vstack([np.hstack(t[j:j + 3]) for j in range(0, 12, 3)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    pd.DataFrame(rows).to_parquet(f"{a.out}/audit.parquet"); print("wrote", len(tiles))


if __name__ == "__main__":
    main()
