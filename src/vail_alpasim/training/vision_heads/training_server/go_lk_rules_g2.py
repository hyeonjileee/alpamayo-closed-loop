#!/usr/bin/env python3
"""Pick-time rules on vfg2b_cd0's B_R3 out-of-fold predictions (no refit), from drive_deep_g2.py (10-25 07:1x): go fired while the CoC named
a red light (75 of 117 go picks) and lk with k 1.05 carried 12 of lk's 16 new front overlaps. Rules: R1 no go when the CoC names a red light /
traffic light / yield / crossing / pedestrian (the only signal that sees the light; the open-loop labels see no lights and only 3.2 s, so
their verdict on go at a red light is optimistic); R2 no k 1.05 on lk; R3 no k 1.05 at all; R4 oracle: no go behind a truly stopped lead
< 8 m (what a front head would have to supply). Paired realized change vs the base picks, per set (gcol / b1) as the cross-set check.
    python -I go_lk_rules_g2.py   -> RESULT_go_lk_rules_g2.md"""
import re, sys
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; sys.path.insert(0, V)
import vf_heads_test3 as H3  # noqa: E402
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + "RESULT_go_lk_rules_g2.md", "w").write("\n".join(OUT) + "\n")


def main():
    d, keys, cols, jd, D, GD = H3.data("g2", ["geo_gcol.parquet", "geo_b1.parquet"]); n = len(D); r = np.arange(n); avail = d["avail"]
    z = np.load(V + "oof3_g2_B_R3.npz", allow_pickle=True); oof, S = z["oof"], list(z["S"])
    kl = list(d["L"].key); coc = pd.read_parquet(V + "rows_g2.parquet").set_index("key").reindex(kl).coc.fillna("").to_numpy(str)
    TR = pd.concat([pd.read_parquet(f"<SFT_ROOT>/vf_frames/{s}/truth.parquet").assign(set=s) for s in ("gcol", "b1")]).drop_duplicates(["session", "t"]).set_index(["session", "t"]).reindex(keys)
    setn = TR["set"].to_numpy(object); fgap, fspd = TR.front_gap.to_numpy(float), TR.front_speed.to_numpy(float)
    light = np.array([bool(re.search(r"red (traffic )?light|traffic light|signal|yield|cross|pedestrian", c, re.I)) for c in coc])
    isgo = np.array([c[0] == "go" for c in cols]); islk = np.array([c[0] == "lk" for c in cols]); k105 = np.array([float(c[1]) == 1.05 for c in cols])
    pc, pg = oof[..., 0] - oof[:, [jd], 0], oof[..., 1] - oof[:, [jd], 1]
    def picks(veto):
        p = np.where((pc < 0) & (pg <= 0), pc, np.inf); q = np.full_like(p, np.inf); q[:, S] = p[:, S]; q[~avail] = np.inf; q[veto] = np.inf; q[:, jd] = 0.0
        j = q.argmin(1); j[q.min(1) > -0.01] = jd; return j
    none = np.zeros_like(avail)
    rules = [("base (vfg2b_cd0)", none), ("R1 no go under red light / yield / crossing CoC", np.outer(light, isgo)),
             ("R2 no k 1.05 on lk", np.outer(np.ones(n, bool), islk & k105)), ("R1 + R2", np.outer(light, isgo) | np.outer(np.ones(n, bool), islk & k105)),
             ("R3 no k 1.05 at all", np.outer(np.ones(n, bool), k105)), ("R1 + R3", np.outer(light, isgo) | np.outer(np.ones(n, bool), k105)),
             ("R4 oracle: no go behind a stopped lead < 8 m", np.outer((fgap < 8) & (fspd < 0.5), isgo)),
             ("R1 + R2 + R4 oracle", np.outer(light, isgo) | np.outer(np.ones(n, bool), islk & k105) | np.outer((fgap < 8) & (fspd < 0.5), isgo))]
    j0 = picks(none); c0 = D[r, j0]
    say("# Pick-time rules on the vfg2b_cd0 value function (g2 out-of-fold, no refit)")
    say("\nRealized = expected scene-score loss vs the Q3 plan per decision (lower is better). Paired = rule minus base on the same decisions.")
    say("\n| rule | changed | go picks (under light CoC) | lk k1.05 picks | realized vs Q3 ± SE | paired vs base ± SE | gcol paired | b1 paired | GT vs Q3 (m) |")
    say("|---|---|---|---|---|---|---|---|---|")
    for nm, veto in rules:
        j = picks(veto); c = D[r, j]; dd = c - c0; g = GD[r, j]; sw = j != jd
        f = lambda m: f"{dd[m].mean():+.5f} ± {dd[m].std() / np.sqrt(m.sum()):.5f}"
        say(f"| {nm} | {sw.mean():.1%} | {np.sum(isgo[j])} ({np.sum(isgo[j] & light)}) | {np.sum(islk[j] & k105[j])} | {c.mean():+.5f} ± {c.std() / np.sqrt(n):.5f} | "
            f"{f(np.ones(n, bool))} | {f(setn == 'gcol')} | {f(setn == 'b1')} | {g.mean():+.4f} |")


if __name__ == "__main__":
    main()
