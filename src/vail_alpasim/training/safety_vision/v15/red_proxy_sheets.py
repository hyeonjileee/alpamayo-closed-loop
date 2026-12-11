#!/usr/bin/env python3
"""Red-light proxy validation, step 2: a fixed random sample (seed 0) of the events of red_proxy_events.py for visual labelling:
P 60 (40 where the human drives off inside the 20 s window, 20 still standing at its end), N1 10, N2 10, N3 10, one event per scene.
Sheets: two events per PNG; per event top row = tele 30fov | front wide 120fov at the event (mid-standing / min-speed / passing frame),
bottom row = the same 1.2 s after the human drives off (P / N1 with a start) or 1.2 s later. -> scratchpad rlp/sheets/s<NN>.png and
<SFT_ROOT>/vf_frames/vm_runs/vm_v15/red_proxy_sample.parquet (event order = sheet order).
    python -I red_proxy_sheets.py <sheet dir>"""
import os, sys
import pandas as pd
from PIL import Image, ImageDraw
DG = "<SFT_ROOT>/vf_frames/dg6"; VR = "<SFT_ROOT>/vf_frames/vm_runs/vm_v15"


def img(s, cam, t):
    f = f"{DG}/frames/{s}/{cam}_{int(t)}.jpg"
    return (Image.open(f), f) if os.path.exists(f) else (Image.new("RGB", (512, 288)), None)


def main():
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    E = pd.read_parquet(f"{VR}/red_proxy_events.parquet").drop_duplicates("scene")
    P = E[E.kind == "P"]; pick = [P[~P.trunc_end.astype(bool)].sample(40, random_state=0), P[P.trunc_end.astype(bool)].sample(20, random_state=0)]
    for k in ("N1", "N2", "N3"): pick.append(E[E.kind == k].sample(10, random_state=0))
    S = pd.concat(pick).sample(frac=1, random_state=0).reset_index(drop=True)
    times = {s: sorted(g) for s, g in pd.read_parquet(f"{DG}/frames.parquet", columns=["session", "t"]).query("session in @S.session").groupby("session").t.unique().items()}
    rows = []
    for i, r in S.iterrows():
        T = times[r.session]; t0 = r.t_mid
        if r.kind in ("P", "N1") and not r.trunc_end: t1 = r.t_after
        else: t1 = T[min(T.index(t0) + 3, len(T) - 1)] if t0 in T else t0
        ims = [img(r.session, c, t) for t in (t0, t1) for c in ("camera_front_tele_30fov", "camera_front_wide_120fov")]
        rows.append(dict(sample=i, session=r.session, scene=r.scene, kind=r.kind, t0=int(t0), t1=int(t1), tele0=ims[0][1], wide0=ims[1][1], tele1=ims[2][1], wide1=ims[3][1]))
        if i % 2 == 0: W = Image.new("RGB", (1024, 1152)); D = ImageDraw.Draw(W)
        y = (i % 2) * 576
        for j, (im, _) in enumerate(ims): W.paste(im, ((j % 2) * 512, y + (j // 2) * 288))
        D.rectangle([0, y, 150, y + 14], fill=(0, 0, 0)); D.text((3, y + 2), f"#{i} event", fill=(255, 255, 0))
        D.rectangle([0, y + 288, 150, y + 302], fill=(0, 0, 0)); D.text((3, y + 290), f"#{i} +later", fill=(0, 255, 255))
        if i % 2 == 1 or i == len(S) - 1: W.save(f"{out}/s{i // 2:02d}.png")
    pd.DataFrame(rows).to_parquet(f"{VR}/red_proxy_sample.parquet", index=False); print(len(rows), "events,", (len(rows) + 1) // 2, "sheets")


if __name__ == "__main__":
    main()
