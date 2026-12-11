#!/usr/bin/env python3
"""Join value-function data sets into one training tag (D318 round 1): labels (parquet + npz), outcomes, rear vectors, rows.
    python -I combine.py --out r1 --tags w05 gcol"""
import argparse
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--tags", nargs="+", required=True); a = ap.parse_args()
pd.concat([pd.read_parquet(V + f"label10_{t}.parquet") for t in a.tags], ignore_index=True).to_parquet(V + f"label10_{a.out}.parquet", index=False)
zs = [np.load(V + f"label10_{t}.npz") for t in a.tags]
assert all(list(z["pairs"]) == list(zs[0]["pairs"]) for z in zs)
np.savez_compressed(V + f"label10_{a.out}.npz", **{k: (zs[0][k] if k == "pairs" else np.concatenate([z[k] for z in zs])) for k in zs[0].files})
pd.concat([pd.read_parquet(V + f"outcomes_{t}.parquet") for t in a.tags], ignore_index=True).to_parquet(V + f"outcomes_{a.out}.parquet", index=False)
rs = [np.load(V + f"rear_{t}.npz", allow_pickle=True) for t in a.tags]
np.savez(V + f"rear_{a.out}.npz", key=np.concatenate([r["key"] for r in rs]), ok=np.concatenate([r["ok"] for r in rs]), glob=np.concatenate([r["glob"] for r in rs]),
         grid=np.concatenate([r["grid"] for r in rs]), cams=rs[0]["cams"])
R = pd.concat([pd.read_parquet(V + f"rows_{t}.parquet") for t in a.tags], ignore_index=True)
for c, d in (("exec_pair", "0.5|0.5"), ("exec_k", 1.0)):
    R[c] = R[c].fillna(d) if c in R else d
R.to_parquet(V + f"rows_{a.out}.parquet", index=False)
print(a.out, "from", a.tags, ":", len(R), "rows")
