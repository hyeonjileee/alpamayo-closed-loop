#!/usr/bin/env python3
"""Merge the Jev traffic-light shards (jev_light_run.py, jev-1.13.0 + jev-1.14.0) into one label table per frame of jev_light_frames.py.
Label rule (fixed 10-28 before any result was seen): hard = the class both models chose when both chose the same class with confidence
>= 0.6 (R red, G green, Y yellow, N no light; a U = unclear consensus is kept as U and not trained on); otherwise no hard label (soft: the
two models' probabilities are kept for an optional soft target). Writes jev_light/labels.parquet and prints the counts per class and split.
    python -I jev_light_merge.py [out.parquet]   (written to .part, then renamed: chain_L.sh starts on labels.parquet)"""
import glob, os, sys
import numpy as np, pandas as pd

D = "<SFT_ROOT>/vf_frames/vm_runs/vm_v15/jev_light"; TH = 0.6
M = {"jev-1.13.0": "13", "jev-1.14.0": "14"}


def main():
    F = pd.read_parquet(f"{D}/frames.parquet")
    for m, k in M.items():
        S = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{D}/shards/{m}_*.parquet"))]).drop_duplicates("frame_id", keep="last")
        S = S.rename(columns={"choice": f"c{k}", "conf": f"conf{k}", **{f"p_{c}": f"p{k}_{c}" for c in "RGYNU"}}).drop(columns=["tokens", "model"])
        F = F.merge(S, on="frame_id", how="left")
    both = F.c13.notna() & F.c14.notna(); agree = both & (F.c13 == F.c14)
    cons = agree & (F.conf13 >= TH) & (F.conf14 >= TH)
    F["hard"] = np.where(cons, F.c13, None); F["consensus"] = cons; F["both"] = both
    out = sys.argv[1] if len(sys.argv) > 1 else f"{D}/labels.parquet"; F.to_parquet(out + ".part", index=False); os.replace(out + ".part", out)
    print(f"frames {len(F)}; labelled by both {int(both.sum())} ({both.mean():.1%}); same choice {int(agree.sum())} ({agree.sum() / max(both.sum(), 1):.1%} of both); "
          f"consensus (same + both conf >= {TH}) {int(cons.sum())} ({cons.sum() / max(both.sum(), 1):.1%} of both)")
    print("\nchoice of each model (all labelled frames):"); print(pd.concat([F.c13.value_counts().rename("1.13"), F.c14.value_counts().rename("1.14")], axis=1).to_string())
    print("\nconsensus labels per split (frames):"); print(pd.crosstab(F.split, F.hard.fillna("-"), margins=True).to_string())
    print("\nconsensus labels by frame kind (near a wait line / random negatives):"); print(pd.crosstab(F.near.map({True: "near line", False: "negative"}), F.hard.fillna("-")).to_string())
    st = F.near & (F.ego_v < 0.3); print("\nstanding near a line:"); print(F[st].hard.fillna("-").value_counts().to_string())
    print("\nscenes with >= 1 consensus R / G per split:"); print(F[F.hard.isin(["R", "G"])].groupby(["split", "hard"]).scene.nunique().unstack().to_string())


if __name__ == "__main__":
    main()
