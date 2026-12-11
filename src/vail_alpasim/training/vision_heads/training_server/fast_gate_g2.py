#!/usr/bin/env python3
"""'Faster only when a follower is coming' gate (D360 proposal), open loop on g2 with vfg2b's B_R3
out-of-fold picks and the out-of-fold DINOv3 rear / front heads (P7 logits), thresholds fixed at 0.5 (not tuned):
  G1  a candidate ending > 0.5 m AHEAD of Q3 at 3.2 s may win only if the rear head says a follower is approaching (closing > 0.5 m/s, 30 m)
  G2  G1, or no lead within 20 m by the front head (open road ahead)
also on the lk + ts candidate set. Paired vs no gate, per set; front / rear overlaps; partial-progress and rear-risk components.
    python -I fast_gate_g2.py      -> RESULT_fast_gate_g2.md"""
import glob, sys
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; sys.path.insert(0, V)
import vf_heads_test3 as H3, vf_features as F  # noqa: E402
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + "RESULT_fast_gate_g2.md", "w").write("\n".join(OUT) + "\n")


def main():
    d, keys, cols, jd, D, GD = H3.data("g2", ["geo_gcol.parquet", "geo_b1.parquet"]); n = len(D); r = np.arange(n); avail = d["avail"]
    z = np.load(V + "oof3_g2_B_R3.npz", allow_pickle=True); oof, S = z["oof"], list(z["S"])
    Hm, cov = H3.heads_matrix(keys, sorted(glob.glob("<SFT_ROOT>/vf_frames/dcnx_heads/h_*_oof.npz")), "P7")
    sig = lambda x: 1 / (1 + np.exp(-x)); orr, ofr = 0, H3.NH + 1
    have_r, have_f = Hm[:, orr + H3.NH] == 0, Hm[:, ofr + H3.NH] == 0
    r_appr = have_r & (sig(Hm[:, orr + 4]) > 0.5); f_none = have_f & (sig(Hm[:, ofr + 0]) < 0.5)
    G = d["G"]; gi = F.GEO.index(32); dgx = G[:, :, gi, 0] - G[:, [jd], gi, 0]; ahead = dgx > 0.5
    comp = d["comp"]; pc, pg = oof[..., 0] - oof[:, [jd], 0], oof[..., 1] - oof[:, [jd], 1]
    O = pd.concat([pd.read_parquet(V + "outcomes_g2.parquet"), pd.read_parquet(V + "geo_g2.parquet")], ignore_index=True)
    O["k"] = O.k.astype(float); O = O.drop_duplicates(["key", "pair", "k"]).set_index(["key", "pair", "k"]); kl = list(d["L"].key)
    ck = lambda jj: O["coll_kind"].reindex(pd.MultiIndex.from_tuples([(kl[i], cols[jj[i]][0], float(cols[jj[i]][1])) for i in range(n)])).fillna("").to_numpy(object)
    TR = pd.concat([pd.read_parquet(f"<SFT_ROOT>/vf_frames/{s}/truth.parquet").assign(set=s) for s in ("gcol", "b1")]).drop_duplicates(["session", "t"]).set_index(["session", "t"]).reindex(keys)
    setn = TR["set"].to_numpy(object); k0 = ck(np.full(n, jd))
    def picks(allowed, veto):
        p = np.where((pc < 0) & (pg <= 0), pc, np.inf); q = np.full_like(p, np.inf); keep = [c for c in S if allowed(cols[c])]
        q[:, keep] = p[:, keep]; q[~avail] = np.inf; q[veto] = np.inf; q[:, jd] = 0.0
        j = q.argmin(1); j[q.min(1) > -0.01] = jd; return j
    say("# 'Faster only when a follower is coming' gate (g2 out-of-fold picks, out-of-fold DINOv3 heads, thresholds 0.5)")
    say(f"\nrear head says a follower is approaching in {r_appr.mean():.1%} of decisions; front head says no lead within 20 m in {f_none.mean():.1%}")
    for cs, allowed in (("all candidates (vfg2b)", lambda c: True), ("lk + ts only", lambda c: c[0] in ("lk", "ts") or c == cols[jd])):
        base = picks(allowed, np.zeros_like(avail)); c0 = D[r, base]
        say(f"\n## {cs}\n")
        say("| gate | changed | faster picks | realized vs Q3 ± SE | paired vs no gate ± SE | gcol | b1 | p_partial | p_rear | p_front | new overlaps front / rear |")
        say("|---|---|---|---|---|---|---|---|---|---|---|")
        for nm, ok in (("none", None), ("G1 rear approaching", r_appr), ("G2 rear approaching or open road", r_appr | f_none)):
            veto = np.zeros_like(avail) if ok is None else (ahead & ~ok[:, None])
            j = picks(allowed, veto); c = D[r, j]; dd = c - c0; sw = j != jd; kp = ck(j)
            f = lambda m: f"{dd[m].mean():+.5f} ± {dd[m].std() / np.sqrt(m.sum()):.5f}"
            dcomp = lambda nm_: np.nanmean(comp[nm_][r, j] - comp[nm_][r, jd])
            say(f"| {nm} | {sw.mean():.1%} | {np.sum(sw & ahead[r, j])} | {c.mean():+.5f} ± {c.std() / np.sqrt(n):.5f} | {f(np.ones(n, bool))} | {f(setn == 'gcol')} | {f(setn == 'b1')} | "
                f"{dcomp('p_partial'):+.4f} | {dcomp('p_rear'):+.4f} | {dcomp('p_front'):+.4f} | {np.sum(sw & (kp == 'front') & (k0 != 'front'))} / {np.sum(sw & (kp == 'rear') & (k0 != 'rear'))} |")


if __name__ == "__main__":
    main()
