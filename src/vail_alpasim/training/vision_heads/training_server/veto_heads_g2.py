#!/usr/bin/env python3
"""Head vetoes on vfg2b's value function (B_R3 out-of-fold picks, Pareto m0.01, no cooldown), open loop on g2. The DINOv3 ConvNeXt-T heads' OUT-OF-FOLD outputs (D356 protocol,
vf_frames/dcnx_heads/h_<set>_<group>_oof.npz, P7 = 0.4 s x 7 frames; logits), fixed thresholds 0.5 (not tuned here):
  SV side:  a candidate > 0.3 m sideways at 3.2 s (vs Q3) toward a side whose head says occupied (|dx| < 10 m)    (= vfg2bs, JM_VF_SIDE_VETO)
  FV front: a candidate > 0.5 m AHEAD of Q3 at 3.2 s while the front head says closing (gap / closing speed < 4 s)
  RV rear:  a candidate > 0.5 m BEHIND Q3 at 3.2 s while the rear head says closing (follower time-to-contact < 6 s)
A vetoed candidate cannot be picked (the next best by the same Pareto rule may win, else Q3). Candidate sets: all (vfg2b) and lk + ts.
    python -I veto_heads_g2.py      -> RESULT_veto_heads_g2.md"""
import glob, re, sys
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; sys.path.insert(0, V)
import vf_heads_test3 as H3, vf_features as F  # noqa: E402
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + "RESULT_veto_heads_g2.md", "w").write("\n".join(OUT) + "\n")


def main():
    d, keys, cols, jd, D, GD = H3.data("g2", ["geo_gcol.parquet", "geo_b1.parquet"]); n = len(D); r = np.arange(n); avail = d["avail"]
    z = np.load(V + "oof3_g2_B_R3.npz", allow_pickle=True); oof, S = z["oof"], list(z["S"])
    Hm, cov = H3.heads_matrix(keys, sorted(glob.glob("<SFT_ROOT>/vf_frames/dcnx_heads/h_*_oof.npz")), "P7")
    sig = lambda x: 1 / (1 + np.exp(-x)); o = {g: gi * (H3.NH + 1) for gi, g in enumerate(H3.GROUPS)}
    have = {g: Hm[:, o[g] + H3.NH] == 0 for g in H3.GROUPS}
    side_l = have["side_left"] & (sig(Hm[:, o["side_left"]]) > 0.5); side_r = have["side_right"] & (sig(Hm[:, o["side_right"]]) > 0.5)
    f_close = have["front"] & (sig(Hm[:, o["front"] + 1]) > 0.5); r_close = have["rear"] & (sig(Hm[:, o["rear"] + 1]) > 0.5)
    G = d["G"]; gi32 = F.GEO.index(32); dgx = G[:, :, gi32, 0] - G[:, [jd], gi32, 0]; dgy = G[:, :, gi32, 1] - G[:, [jd], gi32, 1]
    vet = {"SV": (side_l[:, None] & (dgy > 0.3)) | (side_r[:, None] & (dgy < -0.3)), "FV": f_close[:, None] & (dgx > 0.5), "RV": r_close[:, None] & (dgx < -0.5)}
    O = pd.concat([pd.read_parquet(V + "outcomes_g2.parquet"), pd.read_parquet(V + "geo_g2.parquet")], ignore_index=True)
    O["k"] = O.k.astype(float); O = O.drop_duplicates(["key", "pair", "k"]).set_index(["key", "pair", "k"]); kl = list(d["L"].key)
    ck = lambda jj: O["coll_kind"].reindex(pd.MultiIndex.from_tuples([(kl[i], cols[jj[i]][0], float(cols[jj[i]][1])) for i in range(n)])).fillna("").to_numpy(object)
    TR = pd.concat([pd.read_parquet(f"<SFT_ROOT>/vf_frames/{s}/truth.parquet").assign(set=s) for s in ("gcol", "b1")]).drop_duplicates(["session", "t"]).set_index(["session", "t"]).reindex(keys)
    setn = TR["set"].to_numpy(object); tn = lambda c: TR[c].to_numpy(float) if c in TR else np.full(n, np.nan)
    t_front = (tn("front_gap") < 99) & (tn("front_close") > 0.1) & (tn("front_gap") / np.maximum(tn("front_close"), 0.1) < 4)
    t_rear = (tn("rear_gap") < 99) & (tn("rear_close") > 0.1) & (tn("rear_gap") / np.maximum(tn("rear_close"), 0.1) < 6)
    t_left, t_right = np.abs(tn("left_dx")) < 10, np.abs(tn("right_dx")) < 10
    pc, pg = oof[..., 0] - oof[:, [jd], 0], oof[..., 1] - oof[:, [jd], 1]
    def picks(allowed, veto):
        p = np.where((pc < 0) & (pg <= 0), pc, np.inf); q = np.full_like(p, np.inf); keep = [c for c in S if allowed(cols[c])]
        q[:, keep] = p[:, keep]; q[~avail] = np.inf; q[veto] = np.inf; q[:, jd] = 0.0
        j = q.argmin(1); j[q.min(1) > -0.01] = jd; return j
    k0 = ck(np.full(n, jd))
    say("# Head vetoes on the vfg2b value function (g2 out-of-fold picks, out-of-fold DINOv3 heads, thresholds 0.5)")
    say(f"\nhead coverage of the decisions: " + ", ".join(f"{g} {cov[g]:.0%}" for g in H3.GROUPS) + " (side heads exist on b1 only)")
    say(f"heads firing: side occupied left {side_l.mean():.1%} / right {side_r.mean():.1%}, front closing {f_close.mean():.1%}, rear closing {r_close.mean():.1%} of decisions")
    for cs_name, allowed in (("all candidates (vfg2b)", lambda c: True), ("lk + ts only", lambda c: c[0] in ("lk", "ts") or c == cols[jd])):
        base = picks(allowed, np.zeros_like(avail)); c0 = D[r, base]
        say(f"\n## {cs_name}\n")
        say("| veto | changed | picks vetoed | realized vs Q3 ± SE | paired vs no veto ± SE | gcol | b1 | new overlaps vs Q3: front / rear / side | vetoed picks truly hazardous |")
        say("|---|---|---|---|---|---|---|---|---|")
        for nm in ("none", "SV", "FV", "RV", "SV+FV+RV"):
            vv = np.zeros_like(avail) if nm == "none" else np.logical_or.reduce([vet[x] for x in nm.split("+")])
            j = picks(allowed, vv); c = D[r, j]; dd = c - c0; kp = ck(j); sw = j != jd
            f = lambda m: f"{dd[m].mean():+.5f} ± {dd[m].std() / np.sqrt(m.sum()):.5f}"
            hit = vv[r, base] & (base != jd)
            tru = (vet["FV"][r, base] & t_front) | (vet["RV"][r, base] & t_rear) | (vet["SV"][r, base] & ((dgy[r, base] > 0.3) & t_left | (dgy[r, base] < -0.3) & t_right))
            newo = lambda kd: int(np.sum(sw & (kp == kd) & (k0 != kd)))
            say(f"| {nm} | {sw.mean():.1%} | {hit.sum()} | {c.mean():+.5f} ± {c.std() / np.sqrt(n):.5f} | {f(np.ones(n, bool))} | {f(setn == 'gcol')} | {f(setn == 'b1')} | "
                f"{newo('front')} / {newo('rear')} / {newo('side')} | {np.sum(hit & tru)} of {hit.sum()} |")


if __name__ == "__main__":
    main()
