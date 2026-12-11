#!/usr/bin/env python3
"""Sanity checks of the 'lead departing' head:
1. how many independent departure events there are (runs of consecutive departing samples per session), per pool;
2. threshold-free comparison at the real decision times (ego < 2 m/s): ROC AUC and average precision of the new head's p vs the deployed
   front head's lead-moving logit [3] and its lead-speed estimate (ego - 3 x [6]);
3. what the new head's false alarms are (truth lead speed / gap at those decisions: near misses of the 2 m/s / 8-40 m label or not).
    python -I depart_check.py"""
import sys
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; sys.path.insert(0, V)
import trigger_cadence as TC  # noqa: E402
sig = lambda x: 1 / (1 + np.exp(-x))


def auc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float); o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)


def ap(y, s):
    o = np.argsort(-np.asarray(s, float)); y = np.asarray(y, bool)[o]; tp = np.cumsum(y); prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(y.sum(), 1))


def main():
    print("1. departure events (truth: ego < 2 m/s, lead 8-40 m ahead moving > 2 m/s), all truth samples")
    for pool in ("gcol", "b1", "b2"):
        T = pd.read_parquet(f"<SFT_ROOT>/vf_frames/{pool}/truth.parquet").drop_duplicates(["session", "t"]).sort_values(["session", "t"])
        T["dep"] = (T.ego_speed < 2) & (T.front_gap > 8) & (T.front_gap < 40) & (T.front_speed > 2)
        ev = 0; dur = []
        for s, g in T.groupby("session"):
            d = g.dep.to_numpy(); t = g.t.to_numpy() / 1e6; i = 0
            while i < len(d):
                if not d[i]: i += 1; continue
                j = i
                while j + 1 < len(d) and d[j + 1] and t[j + 1] - t[j] < 0.5: j += 1
                ev += 1; dur.append(t[j] - t[i] + (t[1] - t[0] if len(t) > 1 else 0.2)); i = j + 1
        stop = T[(T.ego_speed < 2) & (T.front_gap < 40)]
        print(f"   {pool}: {T.session.nunique()} scenes; stopped with a lead in {stop.session.nunique()} scenes; departure events {ev} in {T[T.dep].session.nunique()} scenes, "
              f"median length {np.median(dur):.1f} s; departing samples {int(T.dep.sum())}")
    print("\n2. threshold-free, at decision times with the ego below 2 m/s (truth departing vs not)")
    for pool in ("b2", "gcol", "b1"):
        R = pd.read_parquet(V + f"rows_{pool}.parquet")[["session_uuid", "t0_us"]].rename(columns={"session_uuid": "session", "t0_us": "t"}); R = R.assign(session=R.session.astype(str), t=R.t.astype(np.int64)).drop_duplicates()
        H = TC.heads(pool, "rear").merge(TC.heads(pool, "front"), on=["session", "t"])
        T = pd.read_parquet(f"<SFT_ROOT>/vf_frames/{pool}/truth.parquet").drop_duplicates(["session", "t"]); T = T.assign(session=T.session.astype(str), t=T.t.astype(np.int64))
        P = pd.read_parquet(f"<SFT_ROOT>/vf_frames/depart_head/preds_{pool}.parquet")[["session", "t", "p_dep", "speed_hat", "gap_hat"]]; P = P.assign(session=P.session.astype(str), t=P.t.astype(np.int64))
        D = TC.asof(TC.asof(TC.asof(R, H), T, tol=200_000), P, tol=200_000)
        D = D[np.isfinite(D.front0) & np.isfinite(D.ego_speed)]; S = D[(D.ego_speed < 2.0)].reset_index(drop=True)
        y = ((S.front_gap > 8) & (S.front_gap < 40) & (S.front_speed > 2)).to_numpy(); has = np.isfinite(S.p_dep.to_numpy())
        new = S.p_dep.fillna(0).to_numpy(); old3 = S.front3.to_numpy(); oldv = (S.ego_speed - 3 * S.front6).to_numpy(); newv = S.speed_hat.fillna(0).to_numpy()
        print(f"   {pool} ({'final model, new data' if pool == 'b2' else 'out of fold'}): {len(S)} decisions, {int(y.sum())} departing (base rate {y.mean():.1%}); new-head sample present {has.mean():.0%}")
        for nm, sc in (("new head p", new), ("new head lead speed", newv), ("old lead-moving logit [3]", old3), ("old lead speed (ego - closing)", oldv)):
            print(f"      {nm:32s} AUC {auc(y, sc):.3f}  average precision {ap(y, sc):.3f}")
        if pool == "b2":
            fp = S[(new > 0.9) & ~y]
            nm_speed = ((fp.front_speed > 0.5) & (fp.front_speed <= 2) & (fp.front_gap < 40)).sum(); nm_gap = ((fp.front_gap >= 40) & (fp.front_gap < 60) & (fp.front_speed > 2)).sum()
            near = (fp.front_gap <= 8).sum(); still = ((fp.front_speed <= 0.5) & (fp.front_gap < 40)).sum()
            print(f"\n3. b2 new head p > 0.9 false alarms: {len(fp)} - lead moving 0.5-2 m/s (below the label's 2 m/s) {int(nm_speed)}, lead moving but 40-60 m {int(nm_gap)}, "
                  f"lead within 8 m {int(near)}, lead standing (< 0.5 m/s, < 40 m) {int(still)}, other {len(fp) - int(nm_speed + nm_gap + near + still)}")
            print(f"   truth lead speed at those false alarms: median {fp.front_speed.median():.2f} m/s, quantiles {fp.front_speed.quantile([0.25, 0.75]).round(2).tolist()}")


if __name__ == "__main__":
    main()
