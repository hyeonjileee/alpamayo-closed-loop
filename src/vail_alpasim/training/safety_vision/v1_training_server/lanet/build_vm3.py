#!/usr/bin/env python3
"""vm3 index = vm2 (same ends / clips / row order, hard links) + the lane-line targets of lane_fields.py appended as extra columns of
targets.npy in vm_spec.LANE_FIELDS order (so every v1 column keeps its index and v1 runs on vm3 see the same numbers).
    python -I build_vm3.py --fields <SFT_ROOT>/vf_frames/lanet/full/fields.parquet --out <SFT_ROOT>/vf_frames/vm3"""
import argparse, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, "<SFT_ROOT>/analysis/perc/vm_lane")
import vm_spec as SP


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fields", required=True); ap.add_argument("--src", default="<SFT_ROOT>/vf_frames/vm2")
    ap.add_argument("--out", required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    E = pd.read_parquet(f"{a.src}/ends.parquet"); Y = np.load(f"{a.src}/targets.npy"); assert len(E) == len(Y) and (E.row.to_numpy() == np.arange(len(E))).all()
    F = pd.read_parquet(a.fields); F["t"] = F.t.astype(np.int64)
    M = E[["set", "session", "t", "row"]].merge(F.drop(columns=["row"]), on=["set", "session", "t"], how="left", validate="one_to_one").sort_values("row")
    L = np.stack([M[n].to_numpy(np.float32) for n, _, _ in SP.LANE_FIELDS], 1)
    np.save(f"{a.out}/targets.npy", np.concatenate([Y.astype(np.float32), L], 1))
    for f in ("ends.parquet", "clips.parquet"):
        if not os.path.exists(f"{a.out}/{f}"):
            os.link(f"{a.src}/{f}", f"{a.out}/{f}")
    meta = json.load(open(f"{a.src}/meta.json")); meta["targets"] = meta["targets"] + [n for n, _, _ in SP.LANE_FIELDS]; meta["lane_fields_from"] = a.fields
    json.dump(meta, open(f"{a.out}/meta.json", "w"), indent=1)
    sp = E.split.to_numpy()
    print(f"vm3: {Y.shape[1]} + {L.shape[1]} targets, {len(E)} ends; rows with teacher fields {np.isfinite(L[:, 0]).mean():.1%}")
    for s in ("train", "val_in", "h3", "b2hold"):
        m = sp == s; print(f"  {s}: " + ", ".join(f"{n} {np.isfinite(L[m, j]).mean():.0%}" + (f" (seen {np.nanmean(L[m, j]):.0%})" if k == "bce" else "")
                                             for j, (n, k, _) in enumerate(SP.LANE_FIELDS) if n in ("ln_L_ok", "ln_L_y0", "ln_R_y0", "ln_ego_l", "ln_LL_ok")))


if __name__ == "__main__":
    main()
