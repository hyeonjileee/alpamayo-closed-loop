#!/usr/bin/env python3
"""The new 'lead departing' head (depart_head.py) vs the deployed front head's triggers, at the real decision times as trigger_cadence.py
(~1.6 s apart, a firing holds 1.6 s): lead gone while the ego is below 2 m/s (truth: lead 8-40 m ahead moving > 2 m/s). b2 = the final
model on new data; gcol / b1 = out-of-fold. Decisions without a departure-head sample (no lead within 60 m) count as not firing.
    python -I depart_eval.py      -> appended to RESULT_depart_head.md"""
import sys
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; sys.path.insert(0, V)
import trigger_cadence as TC  # noqa: E402
OUTD = "<SFT_ROOT>/vf_frames/depart_head/"
sig = lambda x: 1 / (1 + np.exp(-x))
lines = []


def main():
    for pool in ("b2", "gcol", "b1"):
        R = pd.read_parquet(V + f"rows_{pool}.parquet")[["session_uuid", "t0_us"]].rename(columns={"session_uuid": "session", "t0_us": "t"})
        R = R.assign(session=R.session.astype(str), t=R.t.astype(np.int64)).drop_duplicates()
        H = TC.heads(pool, "rear").merge(TC.heads(pool, "front"), on=["session", "t"])
        T = pd.read_parquet(f"<SFT_ROOT>/vf_frames/{pool}/truth.parquet").drop_duplicates(["session", "t"]); T = T.assign(session=T.session.astype(str), t=T.t.astype(np.int64))
        P = pd.read_parquet(OUTD + f"preds_{pool}.parquet")[["session", "t", "p_dep", "speed_hat", "gap_hat"]]; P = P.assign(session=P.session.astype(str), t=P.t.astype(np.int64))
        D = TC.asof(TC.asof(TC.asof(R, H), T, tol=200_000), P, tol=200_000).sort_values(["session", "t"])
        D = D[np.isfinite(D.rear0) & np.isfinite(D.front0) & np.isfinite(D.ego_speed)].reset_index(drop=True)
        s = (D.ego_speed < 2.0).to_numpy(); Ds = D[s].reset_index(drop=True); ss = Ds.session.to_numpy(); n = len(D)
        tl = ((Ds.front_gap > 8) & (Ds.front_gap < 40) & (Ds.front_speed > 2)).to_numpy()
        gf = 10 * Ds.front5; lv = Ds.ego_speed - 3 * Ds.front6; pd_ = Ds.p_dep.fillna(0.0).to_numpy()
        trig = {"old A gap + speed": ((gf > 8) & (gf < 40) & (lv > 2)).to_numpy(), "old B gap + lead-moving head": ((gf > 8) & (gf < 30) & (sig(Ds.front3) > 0.5)).to_numpy(),
                "new depart head p > 0.5": pd_ > 0.5, "new depart head p > 0.7": pd_ > 0.7, "new depart head p > 0.9": pd_ > 0.9,
                "new speed estimate > 2 m/s and gap 8-40 m": ((Ds.speed_hat.fillna(0) > 2) & (Ds.gap_hat.fillna(99) > 8) & (Ds.gap_hat.fillna(99) < 40)).to_numpy()}
        lines.append(f"\n## {pool}: {len(Ds)} decisions with the ego below 2 m/s ({int(tl.sum())} with the lead pulling away) in {len(np.unique(ss))} scenes\n")
        lines.append("| trigger | precision | recall | false firings (share of all decisions) | stopped scenes with >= 1 false firing | forced-wrong seconds per scene | episodes caught on time / late / missed |")
        lines.append("|---|---|---|---|---|---|---|")
        for k, f in trig.items():
            lines.append(TC.report(k, tl, f, ss, n)); lines.append(TC.report(k + ", 2 in a row", tl, TC.confirm2(f, ss), ss, n))
        m = (Ds.front_gap < 40).to_numpy() & np.isfinite(Ds.speed_hat.to_numpy())
        lines.append(f"\nlead within 40 m while stopped: {int(m.sum())} decisions; lead speed error median: old {np.nanmedian(np.abs(lv[m] - Ds.front_speed[m])):.2f} m/s, new {np.nanmedian(np.abs(Ds.speed_hat[m] - Ds.front_speed[m])):.2f} m/s (truth median {np.nanmedian(Ds.front_speed[m]):.2f})")
    open(V + "RESULT_depart_head.md", "a").write("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    main()
