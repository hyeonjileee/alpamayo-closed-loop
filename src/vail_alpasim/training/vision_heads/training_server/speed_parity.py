#!/usr/bin/env python3
"""Parity of the driver's speed layer decision (ctx_h/speed_layer.decide) with <SRV>-75's offline rule (cf_exact.run fixmode + cf_heads6.head_fn,
re-stated below line by line) at every decision of b2 / gcol / b1, on the same inputs: head outputs at the decision (b2 final heads, gcol / b1
out of fold), departure head v2 predictions, logged ego speed now and 1 s before, the CoC. Prints mode / target mismatches (want 0) and how
often each mode and block reason occurs.      python -I speed_parity.py"""
import glob, sys
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; sys.path.insert(0, V); sys.path.insert(0, V + "ctx_h")
import speed_layer as SPL  # noqa: E402
import trigger_cadence as TC  # noqa: E402
sig = lambda x: 1 / (1 + np.exp(-x))
GROUPS = ("rear", "front", "side_left", "side_right")
GATE = ("pedestrian", "crosswalk", "yield", "stop sign", "stop-controlled", "nudge", "cyclist", "bicycle"); STOPW = ("red", "yellow", "stop sign", "stop-controlled")       # 21:1x fv2c: traffic light out (52 % of them are green), yellow in
import re  # noqa: E402
# 10-25 20:5x (fix the gate matching): word boundaries + an optional plural, the same regex as the fixed offline code
GRX = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in GATE + STOPW) + r")(?:s|es)?\b", re.I)
HF = {"b2": "<SFT_ROOT>/vf_frames/b2_holdout_heads/h_b2_{g}_oof.npz", "gcol": "<SFT_ROOT>/vf_frames/dcnx_heads/h_gcol_{g}_oof.npz", "b1": "<SFT_ROOT>/vf_frames/dcnx_heads/h_b1_{g}_oof.npz"}


def hv_table(pool, keys):
    H = np.zeros((len(keys), 32)); pos = {k: i for i, k in enumerate(keys)}
    for gi, g in enumerate(GROUPS):
        o = gi * 8; H[:, o + 7] = 1.0
        try: z = np.load(HF[pool].format(g=g), allow_pickle=True)
        except FileNotFoundError: continue
        for s, t, p in zip(z["session"].astype(str), z["t"].astype(np.int64), z["P7"]):
            i = pos.get((s, int(t)))
            if i is not None: H[i, o:o + 7] = p[:7]; H[i, o + 7] = 0.0
    return H


def main():
    for pool in ("b2", "gcol", "b1"):
        R = pd.read_parquet(V + f"rows_{pool}.parquet")[["session_uuid", "t0_us", "coc"]].rename(columns={"session_uuid": "session", "t0_us": "t"})
        R = R.assign(session=R.session.astype(str), t=R.t.astype(np.int64)).drop_duplicates(["session", "t"]).reset_index(drop=True)
        T = pd.read_parquet(f"<SFT_ROOT>/vf_frames/{pool}/truth.parquet").drop_duplicates(["session", "t"]); T = T.assign(session=T.session.astype(str), t=T.t.astype(np.int64))[["session", "t", "ego_speed"]]
        D = TC.asof(R, T, tol=200_000)
        L = R.assign(t=R.t - 1_000_000)[["session", "t"]]; L1 = TC.asof(L, T, tol=200_000).rename(columns={"ego_speed": "v_1s"}); L1 = L1.assign(t=L1.t + 1_000_000)
        D = D.merge(L1, on=["session", "t"], how="left").sort_values(["session", "t"]).reset_index(drop=True)
        P = pd.read_parquet(f"<SFT_ROOT>/vf_frames/depart_head_v2/preds_{pool}.parquet"); PD = {(str(s), int(t)): (p, sh) for s, t, p, sh in zip(P.session, P.t, P.p_dep, P.speed_hat)}
        keys = list(zip(D.session, D.t.astype(np.int64))); H = hv_table(pool, keys)
        n = len(D); mism = 0; tmis = 0; modes = {}; whys = {}
        for i in range(n):
            ev = float(D.ego_speed.iloc[i]) if np.isfinite(D.ego_speed.iloc[i]) else 0.0; v1 = float(D.v_1s.iloc[i]) if np.isfinite(D.v_1s.iloc[i]) else ev
            coc = str(D.coc.iloc[i] or "").lower(); q = PD.get(keys[i])
            dep = None if q is None else np.array([np.log(max(q[0], 1e-9) / max(1 - q[0], 1e-9)), q[1] / 3.0, 0.0])
            d = SPL.decide(H[i], GROUPS, dep, ev, v1, coc)
            # offline rule, as cf_exact.run(fixmode) at a decision tick (v = logged speed) with cf_heads6.head_fn
            h = H[i]; ok = h[7] == 0 and h[15] == 0 and np.isfinite(h[0]) and np.isfinite(h[8]); mode = None; tgt = None
            if ok and not GRX.search(coc):
                bs = (h[23] == 0 and sig(h[17]) > 0.5) or (h[31] == 0 and sig(h[25]) > 0.5)
                if not bs:
                    rd = sig(h[1]) > 0.8; rc = 3 * h[6]; fg = 10 * h[13]; ls = ev - 3 * h[14]
                    dp = q is not None and q[0] > 0.9
                    if dp: ls = q[1]
                    decel = ev < v1 - 0.5
                    if ev < 2 and dp: mode, tgt = "START", ls
                    elif ev >= 2 and rd and not decel and not (fg < 40 and ls < ev): mode, tgt = "FLOW", min(ev + max(rc, 0.0), ev + 4.0)
            mism += d["mode"] != mode; tmis += (mode is not None and d["mode"] == mode and abs(d["target"] - round(tgt, 2)) > 0.011)
            modes[d["mode"]] = modes.get(d["mode"], 0) + 1; w = d.get("why", ""); w = w.split(":")[0] if w.startswith("coc") else w; whys[w] = whys.get(w, 0) + 1
        print(f"{pool}: {n} decisions | mode mismatches driver vs offline {mism}, target mismatches {tmis} | modes {modes} | reasons {whys}")


if __name__ == "__main__":
    main()
