#!/usr/bin/env python3
"""vm4 index = vm3 (same ends / clips / egomo, hard links) + the painted-lane lead targets of pl_labels.py appended in vm_spec.PL_FIELDS
order (after the 125 v1 + 15 lane columns).  python -I build_vm4.py --pl FITS/pl_fields.parquet --out <SFT_ROOT>/vf_frames/vm4"""
import argparse, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, "<SFT_ROOT>/analysis/perc/vm_lane")
import vm_spec as SP


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pl", required=True); ap.add_argument("--src", default="<SFT_ROOT>/vf_frames/vm3"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    E = pd.read_parquet(f"{a.src}/ends.parquet"); Y = np.load(f"{a.src}/targets.npy"); assert Y.shape[1] == 140
    F = pd.read_parquet(a.pl); M = E[["set", "session", "t", "row"]].merge(F, on=["set", "session", "t"], how="left", validate="one_to_one").sort_values("row")
    L = np.stack([M[n].to_numpy(np.float32) for n, _, _ in SP.PL_FIELDS], 1); np.save(f"{a.out}/targets.npy", np.concatenate([Y, L], 1))
    for f in ("ends.parquet", "clips.parquet", "egomo.npy"):
        if not os.path.exists(f"{a.out}/{f}"):
            os.link(f"{a.src}/{f}", f"{a.out}/{f}")
    meta = json.load(open(f"{a.src}/meta.json")); meta["targets"] = meta["targets"] + [n for n, _, _ in SP.PL_FIELDS]; meta["pl_fields_from"] = a.pl
    json.dump(meta, open(f"{a.out}/meta.json", "w"), indent=1)
    sp = E.split.to_numpy()
    for s in ("train", "val_in", "h3", "b2hold"):
        m = sp == s; print(f"{s}: " + ", ".join(f"{n} known {np.isfinite(L[m, j]).mean():.0%}" + (f" (mean {np.nanmean(L[m, j]):.1%})" if k == "bce" else "") for j, (n, k, _) in enumerate(SP.PL_FIELDS)))


if __name__ == "__main__":
    main()
