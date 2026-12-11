#!/usr/bin/env python3
"""Parity of the driver's v3c rule layer (ctx_h/vf_krule.py + the selection code of entrypoint_vf.py) with <SRV>-75's offline reference
(holdout_k_v3b_fix.py rules(zone, sf_c) + pick; v3d: holdout_k_v3d.py rules(zone, sf_c, True)) on every g3 decision, using the same head outputs (P7), speeds, nav texts, Q3 geometry
and the KHx out-of-fold predictions of both seed sets. Prints mismatches (want 0), the b2 state shares and the b2 cost vs Q3.
    python -I krule_parity_b2.py [v3c|v3d]"""
import re, sys
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; sys.path.insert(0, V); sys.path.insert(0, V + "ctx_h")
import vf_heads_test3 as H3, vf_features as F  # noqa: E402
import vf_krule as VKR  # noqa: E402
MICRO = "<SCRATCH>/micro/"
GROUPS = ("rear", "front", "side_left", "side_right")
sig = lambda x: 1 / (1 + np.exp(-x))


def main():
    d, keys, cols, jd, D, GD = H3.data("g3", [V + "geo_g3.parquet"]); n = len(D); r = np.arange(n); avail = d["avail"]; L = d["L"]; sc = np.asarray(d["scene"])
    B2 = set(pd.read_parquet(V + "rows_b2.parquet").session_uuid.astype(str)); b2 = np.array([str(s) in B2 for s in d["sess"]])
    heads = sorted(__import__("glob").glob("<SFT_ROOT>/vf_frames/dcnx_heads/h_*_oof.npz")) + sorted(__import__("glob").glob("<SFT_ROOT>/vf_frames/b2_holdout_heads/h_b2_*_oof.npz"))
    Hm, _ = H3.heads_matrix(keys, heads, "P7"); rear, front = Hm[:, 0:8], Hm[:, 8:16]
    qk = {k: next(i for i, c in enumerate(cols) if c[0] == H3.T.DEFAULT[0] and c[1] == k) for k in (0.95, 1.0, 1.05)}
    v = L.f_speed.to_numpy(float); nav = L.nav_text.fillna("").to_numpy(); G = d["G"][:, jd]; i2, i3 = F.GEO.index(20), F.GEO.index(32)
    absent = np.stack([Hm[:, gi * 8 + 7] == 1 for gi in range(4)], 1); nanr = ~np.isfinite(Hm).all(1)
    print(f"{n} decisions (b2 {b2.sum()}); rows with NaN head outputs: all {nanr.mean():.1%}, b2 {nanr[b2].mean():.1%}; rows with an absent group "
          f"(flag 1): all {absent.any(1).mean():.2%}, b2 {absent.any(1)[b2].mean():.2%} (per group {absent.mean(0).round(4).tolist()})")
    # offline reference (holdout_k_v3b_fix.py)
    hf, hr = (front[:, 7] == 0) & np.isfinite(front[:, 0]), (rear[:, 7] == 0) & np.isfinite(rear[:, 0])
    f_danger = hf & (sig(front[:, 1]) > 0.5); f_appr = f_danger | (hf & (10 * front[:, 5] < 30) & (sig(front[:, 4]) > 0.5))
    f_near = hf & (sig(front[:, 0]) > 0.5); r_danger = hr & (sig(rear[:, 1]) > 0.5); r_near = hr & (sig(rear[:, 0]) > 0.5)
    SET = sys.argv[1] if len(sys.argv) > 1 else "v3c"; assert SET in ("v3c", "v3d")
    m_ = [re.match(r"Turn (left|right) in (\d+)m", s) for s in nav]; dist = np.array([float(x.group(2)) if x else np.nan for x in m_])
    head = np.abs(np.arctan2(G[:, i3, 1] - G[:, i2, 1], G[:, i3, 0] - G[:, i2, 0])); zone = (v >= 10) & ((np.isfinite(dist) & (dist <= 40)) | (head > 0.2))
    free = hf & ~(10 * front[:, 5] < 55); sf_c = (head < 0.05) & free & (v < 10)
    rd = r_danger; zn = ~rd & zone; fa = ~rd & ~zone & f_appr; fn = ~rd & ~zone & ~f_appr & f_near; safe = ~rd & ~zone & ~f_appr & ~f_near
    blk = np.zeros_like(avail); blk[:, qk[0.95]] = rd | fn | safe | ((fa & r_near) if SET == "v3d" else False); blk[:, qk[1.05]] = (rd & (f_danger | zone)) | zn | fa | fn
    fast = (rd & ~f_danger & ~zone) | (safe & sf_c); slow = zn
    ref_rule = np.select([rd, zn, fa, fn, safe], [1, 2, 3, 4, 5])
    # driver rule layer, row by row
    fn_ = VKR.v3d if SET == "v3d" else VKR.v3c; print(f"rule set {SET}")
    KR = [fn_(Hm[i], GROUPS, float(v[i]), nav[i], G[i], F.GEO) for i in range(n)]
    bl95 = np.array([0.95 in k["blocked"] for k in KR]); print(f"0.95-block mismatches: {(bl95 != blk[:, qk[0.95]]).sum()}, 1.05-block mismatches: "
          f"{(np.array([1.05 in k['blocked'] for k in KR]) != blk[:, qk[1.05]]).sum()}; rule 3 with a near follower on b2: {np.mean((fa & r_near)[b2]):.1%}")
    drv_rule = np.array([k["rule"] for k in KR]); print(f"rule mismatches driver vs offline: {(drv_rule != ref_rule).sum()} of {n}")
    learn = np.array([k["learn"] for k in KR]); forced = np.array([np.nan if k["forced"] is None else k["forced"] for k in KR])
    print(f"forced 1.05 mismatches: {((forced == 1.05) != fast).sum()}, forced 0.95 mismatches: {((forced == 0.95) != slow).sum()}")
    say = []
    for tag in ("", "_s2"):
        z = np.load(MICRO + f"oof3_g3_hk_KHx{tag}.npz", allow_pickle=True); O = z["oof"]; S = list(z["S"]); assert len(O) == n
        pc, pg = O[..., 0] - O[:, [jd], 0], O[..., 1] - O[:, [jd], 1]
        p = np.where((pc < 0) & (pg <= 0), pc, np.inf); q = np.full_like(p, np.inf); q[:, S] = p[:, S]; q[~avail] = np.inf; q[blk] = np.inf
        q[:, jd] = 0.0; jr = q.argmin(1); jr[q.min(1) > -0.005] = jd
        f = fast & avail[:, qk[1.05]]; jr[f] = qk[1.05]; f = slow & avail[:, qk[0.95]]; jr[f] = qk[0.95]
        jdv = np.empty(n, int)                    # the driver's selection (entrypoint_vf.py sample_vf) on the same predictions
        for i in range(n):
            ccols = [qk[0.95], qk[1.0], qk[1.05]]; kk = [0.95, 1.0, 1.05]; i0 = 1
            pci, pgi = O[i, ccols, 0] - O[i, jd, 0], O[i, ccols, 1] - O[i, jd, 1]
            pp = np.where((pci < 0) & (pgi <= 0), pci, np.inf); pp[i0] = 0.0
            bl = np.array([any(abs(k_ - b) < 1e-6 for b in KR[i]["blocked"]) for k_ in kk]) | (not KR[i]["learn"])
            pp = np.where(bl, np.inf, pp); pp[i0] = 0.0; c = int(np.argmin(pp))
            if pp[c] > -0.005: c = i0
            if KR[i]["forced"] is not None: c = next(c_ for c_, k_ in enumerate(kk) if abs(k_ - KR[i]["forced"]) < 1e-6)
            jdv[i] = ccols[c]
        mis = jdv != jr; x = D[r, jdv]
        s = pd.Series(x[b2]).groupby(sc[b2]).agg(["sum", "count"]); mu = s["sum"].sum() / s["count"].sum(); k_ = len(s)
        se = np.sqrt(k_ / (k_ - 1) * ((s["sum"] - mu * s["count"]) ** 2).sum()) / s["count"].sum(); ch = (jdv != jd) & b2
        kk_ = np.array([cols[j][1] for j in jdv])
        say.append(f"KHx{tag or ' (seeds 0-2)'}: pick mismatches driver vs offline {mis.sum()} (b2 {mis[b2].sum()}); b2 cost vs Q3 {1000 * mu:+.2f} +- {1000 * se:.2f} x1e-3, "
                   f"changed {ch.sum() / b2.sum():.1%} (speed-up {np.mean(kk_[ch] > 1):.0%}), learned picks while heads missing: {((jdv != jd) & ~learn & np.isnan(forced)).sum()}")
    print("\n".join(say))
    print("b2 states: " + ", ".join(f"{nm} {np.mean(drv_rule[b2] == k):.1%}" for k, nm in ((1, "rear danger"), (2, "zone"), (3, "front approaching"), (4, "front near only"), (5, "safe"))))
    print(f"b2 forced 1.05 in the safe state: {np.mean(((drv_rule == 5) & (forced == 1.05))[b2]):.1%} of decisions; no learned pick (heads missing): {np.mean(~learn[b2]):.1%}")


if __name__ == "__main__":
    main()
