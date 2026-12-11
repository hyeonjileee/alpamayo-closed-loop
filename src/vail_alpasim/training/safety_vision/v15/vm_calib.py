#!/usr/bin/env python3
"""Vision module v1 (D380): calibrate a checkpoint on its inner-validation predictions (val_in scenes only, never H3 / b2hold).
  regressions: b_factor = 80th percentile of |y - mean| / b, divided by ln 5, so that P(|error| <= b * ln 5) = 80 % after scaling b
  probabilities: temperature T (logit / T) minimising the log loss
Writes CKPT_cal.pt = the checkpoint + {"calib": {"b_factor": {target: f}, "temp": {target: T}}} (vm_spec.apply_calib uses it).
    python vm_calib.py --ckpt RUN/epN.pt --pred RUN/pred_val_in_epN.npz [--index <SFT_ROOT>/vf_frames/vm2]"""
import argparse, json
import numpy as np, torch
import vm_spec as SP


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--pred", required=True)
    ap.add_argument("--index", default="<SFT_ROOT>/vf_frames/vm"); a = ap.parse_args()
    z = np.load(a.pred); P = z["P"].astype(np.float64); Y = np.load(f"{a.index}/targets.npy", mmap_mode="r")[z["rows"]]; SP.match(P.shape[1])
    bf, temp, rep = {}, {}, []
    for j, (name, kind, sc) in enumerate(SP.TARGETS[:min(P.shape[1], Y.shape[1])]):
        y = Y[:, j]; m = np.isfinite(y)
        if m.sum() < 50:
            continue
        if kind == "lap":
            b = np.exp(np.clip(P[m, j, 1], -5, 3)); r = np.abs(y[m] / sc - P[m, j, 0]) / b
            f = float(np.quantile(r, 0.8) / np.log(5)); bf[name] = f; rep.append((name, "b x", round(f, 3), round(float(np.mean(r <= np.log(5))), 3)))
        else:
            lg = P[m, j, 0]; t = y[m]
            def nll(T):
                p = 1 / (1 + np.exp(-lg / T)); p = np.clip(p, 1e-6, 1 - 1e-6); return -np.mean(t * np.log(p) + (1 - t) * np.log(1 - p))
            Ts = np.exp(np.linspace(np.log(0.5), np.log(3.0), 41)); T = float(Ts[np.argmin([nll(x) for x in Ts])]); temp[name] = T
            rep.append((name, "T", round(T, 3), round(float(nll(1.0) - nll(T)), 4)))
    ck = torch.load(a.ckpt, map_location="cpu"); ck["calib"] = {"b_factor": bf, "temp": temp, "from": a.pred}
    out = a.ckpt.replace(".pt", "_cal.pt"); torch.save(ck, out)
    print(json.dumps({"written": out, "n_b": len(bf), "n_T": len(temp)}))
    for r in rep:
        print(*r, sep="\t")


if __name__ == "__main__":
    main()
