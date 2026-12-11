#!/usr/bin/env python3
"""Vision module v1 (D380): operating points for guard rules on an exported table (vm_export.py), H3 holdout.
Each rule is scored against the truth columns (true_*), per end time. k = how many 80 %-interval half-widths (b * ln 5) the rule
moves toward 'danger' (k > 0 = more sensitive, k < 0 = more conservative).
    python vm_ops.py EXPORT.parquet > OPS.md"""
import sys
import numpy as np, pandas as pd

L5 = np.log(5)


def pr(pred, true):
    tp = (pred & true).sum(); return (tp / max(pred.sum(), 1), tp / max(true.sum(), 1), pred.mean())


def main():
    X = pd.read_parquet(sys.argv[1]); out = [f"# Guard operating points (H3 holdout, {len(X)} end times)", ""]
    mv = X.ego_speed.to_numpy() >= 2; st = ~mv
    # rear threat
    tg, tc, tp = X.true_R0_gap.to_numpy(), X.true_R0_close.to_numpy(), X.true_R0_pres.to_numpy() == 1
    true_ttc = tp & (tc > 0.5) & (tg / np.maximum(tc, 0.1) < 4) & mv
    out += ["## Rear: follower in our lane, TTC < 4 s, ego moving (true rate %.1f %% of moving time)" % (100 * true_ttc.sum() / max(mv.sum(), 1)), "",
            "| rule | precision | recall | fires (share of moving time) |", "|---|---|---|---|"]
    for pthr in (0.5, 0.3):
        for k in (-0.5, 0.0, 0.5, 1.0):
            g = X.R0_gap - k * L5 * X.R0_gap_b; c = X.R0_close + k * L5 * X.R0_close_b
            pred = (X.R0_pres > pthr).to_numpy() & (c > 0.5).to_numpy() & ((g / np.maximum(c, 0.1)) < 4).to_numpy() & mv
            p, r, f = pr(pred, true_ttc); out.append(f"| present > {pthr}, gap - {k:+.1f}x80%, closing + {k:+.1f}x80% | {p:.0%} | {r:.0%} | {f / max(mv.mean(), 1e-9):.1%} |")
    # lead departure
    lp = X.true_F0_pres.to_numpy() == 1; lg = X.true_F0_gap.to_numpy(); ls = X.true_F0_spd.to_numpy()
    pos = st & lp & (lg < 40) & (ls > 1.0); neg = st & lp & (lg < 40) & (ls < 0.5)
    out += ["", f"## Lead departure, ego stopped: our lead within 40 m starts (> 1 m/s): {pos.sum()} positives, {neg.sum()} standing-lead negatives", "",
            "| rule | recall | false fires on standing leads |", "|---|---|---|"]
    for pthr in (0.5, 0.7, 0.9):
        for sthr in (0.7, 1.0, 1.5, 2.0):
            pred = (X.F0_pres > pthr).to_numpy() & (X.F0_spd > sthr).to_numpy() & (X.F0_gap < 40).to_numpy()
            out.append(f"| present > {pthr}, speed > {sthr} m/s | {pred[pos].mean():.0%} | {pred[neg].mean():.1%} |")
    # front gap keeping: lead closer than 5 m in a queue
    q = st & lp & (lg < 15); out += ["", f"## Queue: stopped, our lead < 15 m ({q.sum()} end times) — gap quantiles of the error (predicted - true)", ""]
    e = (X.F0_gap.to_numpy() - lg)[q]; out.append("| q10 | q25 | median | q75 | q90 |"); out.append("|---|---|---|---|---|")
    out.append("| " + " | ".join(f"{v:+.2f} m" for v in np.quantile(e, [.1, .25, .5, .75, .9])) + " |")
    lo = (X.F0_gap - L5 * X.F0_gap_b).to_numpy()[q]; out.append(f"\nlower 80 % bound (gap - b ln5) is below the true gap in {np.mean(lo <= lg[q]):.0%} of these (target ~90 %)")
    # lane drift
    if "true_ego_l" in X:
        el = X.true_ego_l.to_numpy(); m = np.isfinite(el); pe = X.ego_l.to_numpy()
        out += ["", f"## Lane drift: |true lane offset| > 1.0 m ({np.mean(np.abs(el[m]) > 1.0):.1%} of {m.sum()} end times with a lane label)", "",
                "| rule | precision | recall |", "|---|---|---|"]
        for thr in (0.6, 0.8, 1.0):
            pred = np.abs(pe[m]) > thr; p, r, _ = pr(pred, np.abs(el[m]) > 1.0); out.append(f"| abs(lane_offset) > {thr} m | {p:.0%} | {r:.0%} |")
        e = pe[m] - el[m]; out.append(f"\nlane offset error: median abs {np.median(np.abs(e)):.2f} m, within 0.3 m {np.mean(np.abs(e) < 0.3):.0%}, within 0.5 m {np.mean(np.abs(e) < 0.5):.0%}")
    # adjacent lanes free for a lane change
    for side, k in (("left", "1"), ("right", "-1")):
        tf = (X[f"true_F{k}_pres"] == 1) & (X[f"true_F{k}_gap"] < 10); tr = (X[f"true_R{k}_pres"] == 1) & (X[f"true_R{k}_gap"] < 10)
        occ = (tf | tr).to_numpy() & mv
        pf = (X[f"F{k}_pres"] > 0.5) & (X[f"F{k}_gap"] < 10); pr_ = (X[f"R{k}_pres"] > 0.5) & (X[f"R{k}_gap"] < 10)
        pred = (pf | pr_).to_numpy() & mv; p, r, f = pr(pred, occ)
        out.append(f"\n{side} next lane occupied within 10 m (front or rear), ego moving: true {occ.sum() / max(mv.sum(), 1):.1%}; predicted precision {p:.0%}, recall {r:.0%}")
    print("\n".join(out))


if __name__ == "__main__":
    main()
