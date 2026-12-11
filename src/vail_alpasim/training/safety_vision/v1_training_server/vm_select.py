#!/usr/bin/env python3
"""D380 final pick (rule fixed 10-26 19:4x before E's results): on the FULL inner-validation predictions, v2 truth (vm2), uncalibrated means:
composite = F0 gap MAE (true gap < 40 m) / 4 + R0 closing MAE (true gap < 40 m) / 1 + ego lane offset MAE / 0.4; lower wins.
    python vm_select.py PRED_val_in_A.npz [PRED_val_in_B.npz ...]"""
import sys
import numpy as np
import vm_spec as SP

Y_ALL = np.load("<SFT_ROOT>/vf_frames/vm2/targets.npy", mmap_mode="r")
for f in sys.argv[1:]:
    z = np.load(f); P = z["P"].astype(np.float32); Y = Y_ALL[z["rows"]]
    g = lambda n: (P[:, SP.NAMES.index(n), 0] * SP.TARGETS[SP.NAMES.index(n)][2], Y[:, SP.NAMES.index(n)])
    pg, tg = g("F0_gap"); m = np.isfinite(tg) & (tg < 40); a = np.abs(pg - tg)[m].mean()
    pc, tc = g("R0_close"); _, rg = g("R0_gap"); m = np.isfinite(tc) & (rg < 40); b = np.abs(pc - tc)[m].mean()
    pl, tl = g("ego_l"); m = np.isfinite(tl); c = np.abs(pl - tl)[m].mean(); r = np.corrcoef(pl[m], tl[m])[0, 1]
    print(f"{f}: composite {a / 4 + b + c / 0.4:.4f} | F0 gap MAE {a:.3f} m | R0 closing MAE {b:.3f} m/s | ego lane offset MAE {c:.3f} m (corr {r:.3f}) | n {len(Y)}")
