#!/usr/bin/env python3
"""Clean evaluation set for the traffic-light head (JEV_LIGHT_LABELS.md), held-out scenes only (h3 + b2hold, never trained on):
a fixed random sample (seed 0, at most 2 frames per scene) of jev_light/labels.parquet: consensus R 60, G 60, N 40, Y up to 40, and 100
frames where the two Jev models disagree or either is below 0.6 confidence. Claude (the agent) then looks at every disagreement frame and
60 consensus frames (15 per class, Y as available) on sheets that show NO Jev answer: 3 frames per PNG, each row = front tele 30fov | front
wide 120fov at the frame. -> jev_light/eval_sample.parquet (sheet order, column review = shown to Claude) + sheets in <sheet dir>.
    python -I jev_light_eval_sample.py <sheet dir>"""
import os, sys
import numpy as np, pandas as pd
from PIL import Image, ImageDraw

D = "<SFT_ROOT>/vf_frames/vm_runs/vm_v15/jev_light"


def pick(X, n, seed):
    X = X.sample(frac=1, random_state=seed); X = X.groupby("scene").head(2)
    return X.head(n)


def main():
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    L = pd.read_parquet(f"{D}/labels.parquet"); H = L[L.split.isin(["h3", "b2hold"]) & L.both]
    parts = []
    for c, n in (("R", 60), ("G", 60), ("N", 40), ("Y", 40)):
        x = pick(H[H.hard == c], n, 0); x = x.assign(group=f"cons_{c}"); parts.append(x)
    dis = pick(H[~H.consensus], 100, 1).assign(group="disagree"); parts.append(dis)
    S = pd.concat(parts).drop_duplicates("frame_id").reset_index(drop=True)
    rv = S.group.eq("disagree").to_numpy().copy()
    for c in "RGNY":
        idx = np.where(S.group.eq(f"cons_{c}"))[0][:15]; rv[idx] = True
    S["review"] = rv
    R = S[S.review].sample(frac=1, random_state=2).reset_index(drop=True); R["sheet_pos"] = np.arange(len(R))
    for i, r in R.iterrows():
        if i % 3 == 0: W = Image.new("RGB", (1024, 864)); Dr = ImageDraw.Draw(W)
        y = (i % 3) * 288
        W.paste(Image.open(r.tele), (0, y)); W.paste(Image.open(r.wide), (512, y))
        Dr.rectangle([0, y, 46, y + 14], fill=(0, 0, 0)); Dr.text((3, y + 2), f"#{i}", fill=(255, 255, 0))
        if i % 3 == 2 or i == len(R) - 1: W.save(f"{out}/s{i // 3:02d}.png")
    S = S.merge(R[["frame_id", "sheet_pos"]], on="frame_id", how="left"); S.to_parquet(f"{D}/eval_sample.parquet", index=False)
    print(f"eval sample {len(S)} frames in {S.scene.nunique()} scenes ({S.groupby('group').size().to_dict()}); shown to Claude {int(S.review.sum())} on "
          f"{(int(S.review.sum()) + 2) // 3} sheets")


if __name__ == "__main__":
    main()
