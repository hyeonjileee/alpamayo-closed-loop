#!/usr/bin/env python3
"""Merge labeler shards once all parts exist (D314). Groups: own / pilotval / train (pair sweep, sweep/shards -> sweep/label10_<g>.*)
and w05 (value-function decisions, vf/shards -> vf/label10_w05.*). Does nothing if a part is missing or the merge exists.
    python -I merge_labels.py <group>"""
import os, sys
import numpy as np, pandas as pd
G = "<SFT_ROOT>/analysis/qsel/gate/"
SPEC = {"own": (G + "sweep/shards/label10_own_w{}.parquet", 4, G + "sweep/label10_own"),
        "pilotval": (G + "sweep/shards/label10_pilotval_w{}.parquet", 4, G + "sweep/label10_pilotval"),
        "train": (G + "sweep/shards/label10_train_w{}.parquet", 4, G + "sweep/label10_train"),
        "w05": (G + "vf/shards/label10_w05_s{}.parquet", 8, G + "vf/label10_w05")}
pat, n, out = SPEC[sys.argv[1]]
parts = [pat.format(i) for i in range(n)]
if os.path.exists(out + ".npz") or not all(os.path.exists(p) and os.path.exists(p[:-8] + ".npz") for p in parts):
    sys.exit(0)
dfs = [pd.read_parquet(p) for p in parts]; zs = [np.load(p[:-8] + ".npz") for p in parts]
pd.concat(dfs, ignore_index=True).to_parquet(out + ".parquet", index=False)
np.savez_compressed(out + ".npz", **{k: (zs[0][k] if k == "pairs" else np.concatenate([z[k] for z in zs])) for k in zs[0].files})
print(sys.argv[1], "merged", sum(len(d) for d in dfs), "->", out)
