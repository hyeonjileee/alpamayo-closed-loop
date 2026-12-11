#!/usr/bin/env python3
"""Departure head v2 (label: lead within 40 m moving > 1 m/s) vs v1 and the deployed head's triggers, at the real
decision times as trigger_cadence.py (~1.6 s, a firing holds 1.6 s), against both truths: v2 'the lead has started' and v1 'lead gone'
(8-40 m, > 2 m/s). Also threshold-free AUC / average precision. b2 = final models on new data; gcol / b1 = out of fold.
    python -I depart_eval2.py      -> RESULT_depart_head_v2.md (appended)"""
import sys
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; sys.path.insert(0, V)
import trigger_cadence as TC  # noqa: E402
import depart_check as DC  # noqa: E402
sig = lambda x: 1 / (1 + np.exp(-x))


def preds(d, pool, tag):
    P = pd.read_parquet(f"<SFT_ROOT>/vf_frames/{d}/preds_{pool}.parquet")[["session", "t", "p_dep"]].rename(columns={"p_dep": f"p_{tag}"})
    return P.assign(session=P.session.astype(str), t=P.t.astype(np.int64))


def main():
    lines = ["\n# v2 departure head at the real decision times (closed-loop-like)\n"]
    for pool in ("b2", "gcol", "b1"):
        R = pd.read_parquet(V + f"rows_{pool}.parquet")[["session_uuid", "t0_us"]].rename(columns={"session_uuid": "session", "t0_us": "t"}); R = R.assign(session=R.session.astype(str), t=R.t.astype(np.int64)).drop_duplicates()
        H = TC.heads(pool, "rear").merge(TC.heads(pool, "front"), on=["session", "t"])
        T = pd.read_parquet(f"<SFT_ROOT>/vf_frames/{pool}/truth.parquet").drop_duplicates(["session", "t"]); T = T.assign(session=T.session.astype(str), t=T.t.astype(np.int64))
        D = TC.asof(TC.asof(TC.asof(TC.asof(R, H), T, tol=200_000), preds("depart_head", pool, "v1"), tol=200_000), preds("depart_head_v2", pool, "v2"), tol=200_000)
        D = D[np.isfinite(D.front0) & np.isfinite(D.ego_speed)].sort_values(["session", "t"]); S = D[D.ego_speed < 2.0].reset_index(drop=True); ss = S.session.to_numpy(); n = len(D)
        t2 = ((S.front_gap < 40) & (S.front_speed > 1.0)).to_numpy(); t1 = ((S.front_gap > 8) & (S.front_gap < 40) & (S.front_speed > 2)).to_numpy()
        gf = 10 * S.front5; p1 = S.p_v1.fillna(0).to_numpy(); p2 = S.p_v2.fillna(0).to_numpy()
        trig = {"old A gap + speed": ((gf > 8) & (gf < 40) & ((S.ego_speed - 3 * S.front6) > 2)).to_numpy(), "old B gap + lead-moving head": ((gf > 8) & (gf < 30) & (sig(S.front3) > 0.5)).to_numpy(),
                "v1 head p > 0.9": p1 > 0.9, "v2 head p > 0.5": p2 > 0.5, "v2 head p > 0.7": p2 > 0.7, "v2 head p > 0.9": p2 > 0.9}
        lines.append(f"## {pool}: {len(S)} decisions with the ego below 2 m/s in {len(np.unique(ss))} scenes; lead has started (v2 truth) {int(t2.sum())}, lead gone (v1 truth) {int(t1.sum())}\n")
        lines.append("threshold-free vs the v2 truth: " + "; ".join(f"{k} AUC {DC.auc(t2, s_):.3f} / AP {DC.ap(t2, s_):.3f}" for k, s_ in
                     (("v2 head", p2), ("v1 head", p1), ("old lead-moving logit", S.front3.to_numpy()), ("old lead speed", (S.ego_speed - 3 * S.front6).to_numpy()))) + "\n")
        for truth, nm in ((t2, "v2 truth: lead has started"), (t1, "v1 truth: lead gone")):
            lines.append(f"| trigger ({nm}) | precision | recall | false firings (share of all decisions) | stopped scenes with >= 1 false firing | forced-wrong seconds per scene | episodes caught on time / late / missed |")
            lines.append("|---|---|---|---|---|---|---|")
            for k, f in trig.items():
                lines.append(TC.report(k, truth, f, ss, n))
            lines.append("")
    open(V + "RESULT_depart_head_v2.md", "a").write("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    main()
