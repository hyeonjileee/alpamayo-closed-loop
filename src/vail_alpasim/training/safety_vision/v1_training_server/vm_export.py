#!/usr/bin/env python3
"""Vision module v1 (D380): vm_eval.py predictions -> a readable table for rule development: one row per end time with the module's
outputs in physical units (calibrated; *_b = Laplace scale, 80 % interval = value +- b * ln 5) next to the truth (true_*), plus the
drive / scene / time / ego speed. Rule writers can replay their guard rules on it offline.
    python vm_export.py PRED.npz CKPT_cal.pt OUT.parquet [--index <SFT_ROOT>/vf_frames/vm2]"""
import sys
import numpy as np, pandas as pd, torch
import vm_spec as SP


def main():
    args = sys.argv[1:]; ix = "<SFT_ROOT>/vf_frames/vm"
    if "--index" in args:
        i = args.index("--index"); ix = args[i + 1]; del args[i:i + 2]
    pred, ck, out = args
    z = np.load(pred); calib = torch.load(ck, map_location="cpu").get("calib")
    SP.match(z["P"].shape[1]); P = SP.apply_calib(z["P"].astype(np.float32), calib); rows = z["rows"]
    E = pd.read_parquet(f"{ix}/ends.parquet").set_index("row").loc[rows].reset_index(); Y = np.load(f"{ix}/targets.npy", mmap_mode="r")[rows]
    d = {"set": E["set"].values, "session": E.session.values, "scene": E.scene.values, "split": E.split.values, "t_us": E.t.values, "ego_speed": E.ego_v.values}
    for j, (name, kind, sc) in enumerate(SP.TARGETS[:P.shape[1]]):
        if kind == "bce":
            d[name] = (1 / (1 + np.exp(-P[:, j, 0]))).astype(np.float32)
        else:
            d[name] = (P[:, j, 0] * sc).astype(np.float32); d[name + "_b"] = (np.exp(np.clip(P[:, j, 1], -5, 4)) * sc).astype(np.float32)
        d["true_" + name] = Y[:, j].astype(np.float32) if j < Y.shape[1] else np.full(len(rows), np.nan, np.float32)
    pd.DataFrame(d).sort_values(["session", "t_us"]).to_parquet(out, index=False); print("wrote", out, len(rows), "rows")


if __name__ == "__main__":
    main()
