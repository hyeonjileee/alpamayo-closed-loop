#!/usr/bin/env python3
"""Vision module v1 (D380): harmonizer on vs off on the SAME H3 poses (dg6h: every sample rendered twice, sid suffix _on / _off).
Paired errors of the main outputs against the same truth.
    python vm_harm.py PRED.npz CKPT_cal.pt [--index <SFT_ROOT>/vf_frames/vmh]"""
import sys
import numpy as np, pandas as pd, torch
import vm_spec as SP


def main():
    args = sys.argv[1:]; ix = "<SFT_ROOT>/vf_frames/vmh"
    if "--index" in args:
        i = args.index("--index"); ix = args[i + 1]; del args[i:i + 2]
    z = np.load(args[0]); cal = torch.load(args[1], map_location="cpu").get("calib")
    SP.match(z["P"].shape[1]); P = SP.apply_calib(z["P"].astype(np.float32), cal); rows = z["rows"]
    E = pd.read_parquet(f"{ix}/ends.parquet").set_index("row").loc[rows].reset_index(); Y = np.load(f"{ix}/targets.npy", mmap_mode="r")[rows]
    E["mode"] = E.session.str[-2:].map({"on": "on", "ff": "off"}); E["base"] = E.session.str.replace(r"_(on|off)$", "", regex=True)
    def col(name):
        j = SP.NAMES.index(name); k = SP.TARGETS[j][1]; sc = SP.TARGETS[j][2]
        return (1 / (1 + np.exp(-P[:, j, 0]))) if k == "bce" else P[:, j, 0] * sc, Y[:, j]
    out = [f"# Harmonizer on vs off, same poses (H3 harmonizer-on scenes, {E.base.nunique()} samples, {len(E)} end times)", "",
           "| output | n pairs | MAE off | MAE on | on - off (paired mean) |", "|---|---|---|---|---|"]
    for name, cond in (("F0_gap", lambda y, t: (t < 40)), ("R0_gap", lambda y, t: (t < 40)), ("F0_close", None), ("R0_close", None),
                       ("F-1_gap", lambda y, t: (t < 40)), ("F1_gap", lambda y, t: (t < 40)), ("ego_l", None), ("d_road_right", lambda y, t: t < 10)):
        p, t = col(name); e = np.abs(p - t); ok = np.isfinite(t)
        if cond is not None:
            ok &= cond(p, t)
        D = pd.DataFrame({"base": E.base, "t": E.t, "mode": E["mode"], "e": e, "ok": ok})
        piv = D[D.ok].pivot_table(index=["base", "t"], columns="mode", values="e").dropna()
        if len(piv) < 10:
            continue
        d = piv["on"] - piv["off"]
        out.append(f"| {name} | {len(piv)} | {piv['off'].mean():.2f} | {piv['on'].mean():.2f} | {d.mean():+.2f} ± {d.std() / np.sqrt(len(d)):.2f} |")
    for name in ("F0_pres", "R0_pres", "F1_pres", "F-1_pres"):
        p, t = col(name); D = pd.DataFrame({"base": E.base, "t": E.t, "mode": E["mode"], "c": ((p > 0.5) == (t == 1)).astype(float)})
        piv = D.pivot_table(index=["base", "t"], columns="mode", values="c").dropna()
        out.append(f"| {name} accuracy | {len(piv)} | {piv['off'].mean():.1%} | {piv['on'].mean():.1%} | {(piv['on'] - piv['off']).mean():+.1%} |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
