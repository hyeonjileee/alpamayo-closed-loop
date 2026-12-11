#!/usr/bin/env python3
"""Lane-line outputs, harmonizer on vs off on the same poses (dg6h pairs in the vmh index; D386). Truth for both = the lane teacher on
the harmonizer-OFF render (vf_frames/lanet/dg6h/fields.parquet). Paired student errors, and the teacher's own on / off difference.
    python -I lane_harm.py PRED_vmh.npz CKPT_cal.pt"""
import sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, "<SFT_ROOT>/analysis/perc/vm_lane")
import vm_spec as SP


def main():
    pred, cal = sys.argv[1:3]
    z = np.load(pred); SP.match(z["P"].shape[1])
    P = SP.apply_calib(z["P"].astype(np.float32), torch.load(cal, map_location="cpu")["calib"]); rows = z["rows"]
    E = pd.read_parquet("<SFT_ROOT>/vf_frames/vmh/ends.parquet").set_index("row").loc[rows].reset_index()
    D = E[["session", "t"]].copy()
    for n, k, sc in SP.LANE_FIELDS:
        j = SP.NAMES.index(n); D["p_" + n] = 1 / (1 + np.exp(-P[:, j, 0])) if k == "bce" else P[:, j, 0] * sc
    F = pd.read_parquet("<SFT_ROOT>/vf_frames/lanet/dg6h/fields.parquet")[["session", "t"] + [n for n, _, _ in SP.LANE_FIELDS]]
    D = D.merge(F, on=["session", "t"], how="left"); D["mode"] = D.session.str[-3:].str.strip("_"); D["base"] = D.session.str.replace(r"_(on|off)$", "", regex=True)
    on, off = D[D["mode"] == "on"].set_index(["base", "t"]), D[D["mode"] == "off"].set_index(["base", "t"]); idx = on.index.intersection(off.index); on, off = on.loc[idx], off.loc[idx]
    print(f"# Lane lines, harmonizer on vs off on the same poses ({pred}; dg6h, {len(idx)} paired end times, {idx.get_level_values(0).nunique()} samples)\n")
    print("Truth = the lane teacher on the harmonizer-OFF render for both (the same poses).\n\n| output | n | student MAE off | student MAE on | on - off (paired mean ± SE) | teacher on vs off: |diff| median |\n|---|---|---|---|---|---|")
    for n in ("ln_ego_l", "ln_L_y0", "ln_R_y0", "ln_L_y10", "ln_R_y10", "ln_w"):
        t = off[n]; m = t.notna() & on["p_" + n].notna()
        eo, en = (off.loc[m, "p_" + n] - t[m]).abs(), (on.loc[m, "p_" + n] - t[m]).abs(); d = en - eo; tt = (on[n] - off[n]).abs().dropna()
        print(f"| {n} | {m.sum()} | {eo.mean():.3f} | {en.mean():.3f} | {d.mean():+.3f} ± {d.std() / np.sqrt(max(m.sum(), 1)):.3f} | {tt.median():.3f} (n {len(tt)}) |")
    for n in ("ln_L_ok", "ln_R_ok"):
        t = off[n]; m = t.notna()
        ao, an = ((off.loc[m, "p_" + n] > 0.5) == (t[m] == 1)).mean(), ((on.loc[m, "p_" + n] > 0.5) == (t[m] == 1)).mean()
        print(f"| {n} accuracy | {m.sum()} | {ao:.1%} | {an:.1%} | {an - ao:+.1%} | teacher seen off {off[n].mean():.0%} / on {on[n].mean():.0%} |")


if __name__ == "__main__":
    main()
